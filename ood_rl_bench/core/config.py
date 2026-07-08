from __future__ import annotations
import json
import inspect
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class AnomalyConfig:
    """Configuration for one anomaly condition.

    ``onset_fraction`` places the anomaly onset at ``onset_fraction * T``
    for an episode of length ``T``. ``duration_fraction`` is the fraction
    of the REMAINING episode after onset — not of the whole episode: the
    runner corrupts steps ``[onset, onset + (T - onset) * duration_fraction)``,
    so any combination of onset/duration values in [0, 1] is valid and the
    window never overruns the episode.
    """

    name: str
    severity: float = 0.5
    onset_fraction: float = 0.5
    duration_fraction: float = 0.5
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectorConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    threshold: Optional[float] = None


@dataclass
class MetricConfig:
    names: List[str] = field(
        default_factory=lambda: [
            "auroc",
            "auprc",
            "fpr_at_95tpr",
            "detection_delay",
            "temporal_auroc",
            "segment_precision",
            "segment_recall",
        ]
    )
    confidence_level: float = 0.95
    bootstrap_samples: int = 1000


@dataclass
class BenchmarkConfig:
    experiment_name: str = "ood_rl_benchmark"
    anomalies: List[AnomalyConfig] = field(default_factory=list)
    detectors: List[DetectorConfig] = field(default_factory=list)
    metrics: MetricConfig = field(default_factory=MetricConfig)
    n_id_episodes: int = 100
    n_ood_episodes: int = 100
    max_episode_steps: int = 1000
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    output_dir: str = "./results"
    save_trajectories: bool = False
    save_scores: bool = True
    env_id: str = "HalfCheetah-v4"
    env_params: Dict[str, Any] = field(default_factory=dict)
    policy_path: Optional[str] = None
    policy_type: str = "random"

    def validate(self, strict_registry: bool = False) -> List[str]:
        warnings = []
        self._check_duplicate_names()
        if not self.anomalies:
            warnings.append("No anomalies configured; run will only collect ID data.")
        if not self.detectors:
            warnings.append("No detectors configured; run will only collect data.")
        if self.n_id_episodes < 10:
            warnings.append(
                f"n_id_episodes={self.n_id_episodes} is low; "
                "consider at least 50 for reliable calibration."
            )
        for ac in self.anomalies:
            if not 0.0 <= ac.severity <= 1.0:
                warnings.append(
                    f"Anomaly '{ac.name}' severity {ac.severity} outside [0,1]."
                )
            if not 0.0 <= ac.onset_fraction <= 1.0:
                warnings.append(
                    f"Anomaly '{ac.name}' onset_fraction {ac.onset_fraction} "
                    "outside [0,1]."
                )
            # duration_fraction is a fraction of the remaining episode after
            # onset (see AnomalyConfig), so onset + duration can validly
            # exceed 1.0; only the [0,1] range of each field is checked.
            if not 0.0 <= ac.duration_fraction <= 1.0:
                warnings.append(
                    f"Anomaly '{ac.name}' duration_fraction {ac.duration_fraction} "
                    "outside [0,1]."
                )
        if self.policy_type == "random" and self.policy_path:
            warnings.append("policy_path is ignored when policy_type='random'.")
        if self.policy_type != "random" and not self.policy_path:
            warnings.append(
                f"policy_type='{self.policy_type}' requires a policy_path."
            )
        if strict_registry:
            warnings.extend(self._validate_registered_components())
        return warnings

    def _check_duplicate_names(self) -> None:
        """Raise on duplicate component names.

        Components are resolved by first name match and results are pooled
        by name, so duplicate entries would silently merge report rows and
        misapply per-entry settings.
        """
        for category, names in (
            ("anomaly", [ac.name for ac in self.anomalies]),
            ("detector", [dc.name for dc in self.detectors]),
            ("metric", list(self.metrics.names)),
        ):
            duplicates = sorted({n for n in names if names.count(n) > 1})
            if duplicates:
                raise ValueError(
                    f"Duplicate {category} name(s) in config: "
                    f"{', '.join(duplicates)}. Components are resolved and "
                    "aggregated by name; give each entry a unique name."
                )

    def _validate_registered_components(self) -> List[str]:
        warnings = []
        try:
            _ensure_builtin_components_registered()
            from ood_rl_bench.core.registry import Registry, RegistryError
        except Exception as exc:
            return [f"Could not load registry for config validation: {exc}"]

        def _check_name(category: str, name: str) -> Optional[str]:
            try:
                Registry.get(category, name)
            except RegistryError as exc:
                return str(exc)
            return None

        for ac in self.anomalies:
            if msg := _check_name("anomaly", ac.name):
                warnings.append(f"Unknown anomaly '{ac.name}': {msg}")
            else:
                warnings.extend(
                    _check_constructor_params("anomaly", ac.name, ac.params)
                )
                if _anomaly_requires_online_environment(ac):
                    warnings.append(
                        f"Anomaly '{ac.name}' requires online environment "
                        "simulation; BenchmarkRunner cannot simulate it and "
                        "will skip it (recorded as skipped in the report). "
                        "Use an environment-specific online collector to "
                        "evaluate this anomaly."
                    )
        for dc in self.detectors:
            if msg := _check_name("detector", dc.name):
                warnings.append(f"Unknown detector '{dc.name}': {msg}")
            else:
                warnings.extend(
                    _check_constructor_params("detector", dc.name, dc.params)
                )
        for metric_name in self.metrics.names:
            if msg := _check_name("metric", metric_name):
                warnings.append(f"Unknown metric '{metric_name}': {msg}")
        return warnings

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BenchmarkConfig":
        d = deepcopy(d)
        d["anomalies"] = [AnomalyConfig(**a) for a in d.get("anomalies", [])]
        d["detectors"] = [DetectorConfig(**det) for det in d.get("detectors", [])]
        d["metrics"] = MetricConfig(**d.get("metrics", {}))
        return cls(**d)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BenchmarkConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


def _ensure_builtin_components_registered() -> None:
    import importlib

    for module_name in (
        "ood_rl_bench.anomalies",
        "ood_rl_bench.anomalies.injectors",
        "ood_rl_bench.detectors",
        "ood_rl_bench.detectors.methods",
        "ood_rl_bench.metrics",
        "ood_rl_bench.metrics.evaluators",
    ):
        importlib.import_module(module_name)


def _anomaly_requires_online_environment(ac: AnomalyConfig) -> bool:
    """Whether the configured injector needs a live environment to inject."""
    from ood_rl_bench.core.registry import Registry

    try:
        injector = Registry.create(
            "anomaly", ac.name, severity=ac.severity, **ac.params
        )
    except Exception:
        # Construction problems are reported by _check_constructor_params.
        return False
    return bool(getattr(injector, "requires_online_environment", False))


def _check_constructor_params(
    category: str,
    name: str,
    params: Dict[str, Any],
) -> List[str]:
    if not params:
        return []
    from ood_rl_bench.core.registry import Registry

    cls = Registry.get(category, name)
    # Collect the explicitly named parameters of the class's own __init__ and
    # of every __init__ up its MRO. A bare ``**kwargs`` does not count as
    # "accepts everything": the base classes reject unknown keys, so a config
    # param must match a named parameter somewhere in the chain.
    accepted = set()
    for klass in inspect.getmro(cls):
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            continue
        accepted.update(
            p.name
            for p in sig.parameters.values()
            if p.name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
    unknown = sorted(set(params) - accepted)
    if unknown:
        return [
            f"{category} '{name}' has unsupported params: {', '.join(unknown)}"
        ]
    return []
