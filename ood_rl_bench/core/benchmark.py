from __future__ import annotations
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from ood_rl_bench.core.base import (
    BaseAnomalyInjector,
    BaseDetector,
    BaseMetric,
    Trajectory,
)
from ood_rl_bench.core.config import BenchmarkConfig
from ood_rl_bench.core.protocol import (
    AggregatedResult,
    EpisodeEvaluation,
    EvaluationProtocol,
)
from ood_rl_bench.core.registry import Registry

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkReport:
    config: BenchmarkConfig
    aggregated_results: List[AggregatedResult]
    episode_evaluations: List[EpisodeEvaluation]
    significance_tests: List[Dict[str, Any]]
    timing: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary_table(self) -> str:
        lines = []
        lines.append("=" * 90)
        lines.append(f"  OOD-RL-Bench Results: {self.config.experiment_name}")
        lines.append("=" * 90)

        by_anomaly: Dict[str, List[AggregatedResult]] = {}
        for ar in self.aggregated_results:
            by_anomaly.setdefault(ar.anomaly_name, []).append(ar)

        for anom_name, results in sorted(by_anomaly.items()):
            lines.append(f"\n  Anomaly: {anom_name}")
            lines.append("-" * 90)

            metric_names = sorted(results[0].metric_means.keys()) if results else []
            header = f"  {'Detector':<30}"
            for mn in metric_names:
                header += f" {mn:>12}"
            lines.append(header)
            lines.append("  " + "-" * 88)

            for ar in sorted(results, key=lambda x: x.detector_name):
                row = f"  {ar.detector_name:<30}"
                for mn in metric_names:
                    mean = ar.metric_means.get(mn, 0.0)
                    std = ar.metric_stds.get(mn, 0.0)
                    row += f" {mean:>5.3f}±{std:.3f}"
                lines.append(row)

        lines.append("\n" + "=" * 90)

        if self.timing:
            lines.append("\n  Timing:")
            for phase, secs in self.timing.items():
                lines.append(f"    {phase}: {secs:.1f}s")

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.config.experiment_name,
            "results": [
                {
                    "detector": ar.detector_name,
                    "anomaly": ar.anomaly_name,
                    "metrics": {
                        k: {
                            "mean": ar.metric_means[k],
                            "std": ar.metric_stds[k],
                            "ci": list(ar.metric_cis[k]),
                        }
                        for k in ar.metric_means
                    },
                    "n_seeds": ar.n_seeds,
                }
                for ar in self.aggregated_results
            ],
            "significance_tests": self.significance_tests,
            "timing": self.timing,
            "metadata": self.metadata,
        }

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            # NaN sentinels (e.g. single-episode CIs) are not valid JSON;
            # serialize them as null so strict parsers can read the report.
            json.dump(_json_sanitize(self.to_dict()), f, indent=2)


def _json_sanitize(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None."""
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self._detectors: List[Tuple[str, BaseDetector]] = []
        self._anomalies: List[Tuple[str, BaseAnomalyInjector]] = []
        self._metrics: List[BaseMetric] = []
        self._timing: Dict[str, float] = {}

    @staticmethod
    def _ensure_builtin_components_registered() -> None:
        # Importing these modules triggers their Registry.register decorators.
        # If Registry.reset() was called in a long-lived process, reload only
        # the emptied categories so those decorators run again.
        import importlib
        import sys

        modules_by_category = {
            "anomaly": ("ood_rl_bench.anomalies", "ood_rl_bench.anomalies.injectors"),
            "detector": ("ood_rl_bench.detectors", "ood_rl_bench.detectors.methods"),
            "metric": ("ood_rl_bench.metrics", "ood_rl_bench.metrics.evaluators"),
        }
        for package_name, implementation_name in modules_by_category.values():
            importlib.import_module(package_name)
            importlib.import_module(implementation_name)
        for category, (_, implementation_name) in modules_by_category.items():
            if not Registry.list_registered(category):
                importlib.reload(sys.modules[implementation_name])

    def _init_components(self) -> None:
        self._ensure_builtin_components_registered()

        self._detectors = []
        for dc in self.config.detectors:
            det = Registry.create("detector", dc.name, **dc.params)
            self._detectors.append((dc.name, det))

        self._anomalies = []
        for ac in self.config.anomalies:
            inj = Registry.create(
                "anomaly",
                ac.name,
                severity=ac.severity,
                **ac.params,
            )
            self._anomalies.append((ac.name, inj))

        self._metrics = []
        for mn in self.config.metrics.names:
            metric = Registry.create("metric", mn)
            self._metrics.append(metric)

    def _collect_trajectory(
        self,
        env,
        policy,
        max_steps: int,
        seed: int,
    ) -> Trajectory:
        states, actions, rewards, next_states, dones = [], [], [], [], []

        obs, info = env.reset(seed=seed)
        for _ in range(max_steps):
            action = policy(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)

            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_obs)
            dones.append(terminated or truncated)

            obs = next_obs
            if terminated or truncated:
                break

        return Trajectory(
            states=np.array(states),
            actions=np.array(actions),
            rewards=np.array(rewards),
            next_states=np.array(next_states),
            dones=np.array(dones),
        )

    def _make_env_and_policy(self, seed: int):
        try:
            import gymnasium as gym

            env = gym.make(
                self.config.env_id,
                **self.config.env_params,
            )
        except ImportError:
            raise ImportError(
                "gymnasium is required. Install with: pip install gymnasium"
            )

        # Seed the action-space RNG so `random_policy` is reproducible for
        # a given `seed`. Without this, action_space.sample() draws from a
        # fresh RNG each run regardless of the seed argument.
        env.action_space.seed(int(seed))

        if self.config.policy_type != "random" or self.config.policy_path:
            env.close()
            raise NotImplementedError(
                "BenchmarkRunner currently supports only policy_type='random'. "
                "Use an environment-specific benchmark entry point for trained "
                "policies, or add a policy loader before setting policy_path."
            )

        def random_policy(obs):
            return env.action_space.sample()

        return env, random_policy

    def run(self) -> BenchmarkReport:
        logger.info(f"Starting benchmark: {self.config.experiment_name}")
        t_start = time.time()

        warnings = self.config.validate(strict_registry=True)
        for w in warnings:
            logger.warning(w)

        self._init_components()

        # Partition anomalies BEFORE any data collection: injectors that
        # need a live environment cannot be simulated by this runner, and
        # offline injection would create inconsistent transition logs.
        # Skipping them upfront (instead of aborting mid-run) keeps the
        # completed evaluations and still produces a saved report.
        active_anomalies: List[Tuple[str, BaseAnomalyInjector]] = []
        skipped_anomalies: List[str] = []
        for anom_name, injector in self._anomalies:
            if injector.requires_online_environment:
                logger.warning(
                    f"Skipping anomaly '{anom_name}': it requires online "
                    "environment simulation, which BenchmarkRunner does not "
                    "support. It is recorded under 'skipped_anomalies' in "
                    "the report metadata; use an environment-specific "
                    "online collector to evaluate it."
                )
                skipped_anomalies.append(anom_name)
            else:
                active_anomalies.append((anom_name, injector))

        protocol = EvaluationProtocol(
            metrics=self._metrics,
            confidence_level=self.config.metrics.confidence_level,
            bootstrap_samples=self.config.metrics.bootstrap_samples,
        )

        all_evaluations: List[EpisodeEvaluation] = []

        for seed in self.config.seeds:
            logger.info(f"Running seed {seed}...")

            env, policy = self._make_env_and_policy(seed)
            try:
                t_id = time.time()
                id_trajectories = []
                for ep in range(self.config.n_id_episodes):
                    traj = self._collect_trajectory(
                        env,
                        policy,
                        self.config.max_episode_steps,
                        seed=seed * 10000 + ep,
                    )
                    id_trajectories.append(traj)
                self._timing.setdefault("id_collection", 0.0)
                self._timing["id_collection"] += time.time() - t_id

                t_fit = time.time()
                for det_name, detector in self._detectors:
                    logger.info(f"  Fitting detector: {det_name}")
                    detector.fit(id_trajectories, seed=seed)
                self._timing.setdefault("detector_fitting", 0.0)
                self._timing["detector_fitting"] += time.time() - t_fit

                t_eval = time.time()
                for anom_name, injector in active_anomalies:
                    for ep in range(self.config.n_ood_episodes):
                        traj = self._collect_trajectory(
                            env,
                            policy,
                            self.config.max_episode_steps,
                            seed=seed * 10000 + self.config.n_id_episodes + ep,
                        )

                        ac = next(a for a in self.config.anomalies if a.name == anom_name)
                        onset = int(traj.length * ac.onset_fraction)
                        # duration_fraction is relative to the remaining
                        # episode after onset (see AnomalyConfig).
                        duration_steps = int((traj.length - onset) * ac.duration_fraction)
                        offset = onset + duration_steps

                        corrupted, gt_labels = injector.inject(
                            traj,
                            onset_step=onset,
                            offset_step=offset,
                        )

                        for det_name, detector in self._detectors:
                            det_config = next(
                                d for d in self.config.detectors if d.name == det_name
                            )
                            ev = protocol.evaluate_episode(
                                detector=detector,
                                trajectory=corrupted,
                                ground_truth=gt_labels,
                                detector_name=det_name,
                                anomaly_name=anom_name,
                                seed=seed,
                                threshold=det_config.threshold,
                            )
                            all_evaluations.append(ev)

                self._timing.setdefault("ood_evaluation", 0.0)
                self._timing["ood_evaluation"] += time.time() - t_eval
            finally:
                env.close()

        aggregated = protocol.aggregate(all_evaluations)

        sig_tests = []
        if len(self._detectors) >= 2:
            det_results: Dict[str, List[AggregatedResult]] = {}
            for ar in aggregated:
                det_results.setdefault(ar.detector_name, []).append(ar)

            det_names = sorted(det_results.keys())
            for i in range(len(det_names)):
                for j in range(i + 1, len(det_names)):
                    for ar_a in det_results[det_names[i]]:
                        for ar_b in det_results[det_names[j]]:
                            if ar_a.anomaly_name == ar_b.anomaly_name:
                                for mn in ar_a.metric_means:
                                    test = protocol.significance_test(
                                        ar_a,
                                        ar_b,
                                        mn,
                                    )
                                    sig_tests.append(test)

        total_time = time.time() - t_start
        self._timing["total"] = total_time

        report = BenchmarkReport(
            config=self.config,
            aggregated_results=aggregated,
            episode_evaluations=all_evaluations,
            significance_tests=sig_tests,
            timing=self._timing,
            metadata={
                "framework_version": "0.1.0",
                "n_evaluations": len(all_evaluations),
                "skipped_anomalies": skipped_anomalies,
                "torch_fallback_detectors": sorted(
                    name
                    for name, det in self._detectors
                    if getattr(det, "used_torch_fallback", False)
                ),
            },
        )

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report.save(output_dir / f"{self.config.experiment_name}_results.json")
        self.config.save(output_dir / f"{self.config.experiment_name}_config.json")

        logger.info(f"Benchmark complete in {total_time:.1f}s")
        return report
