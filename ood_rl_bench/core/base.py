from __future__ import annotations
import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class Trajectory:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.rewards)

    def window(self, start: int, end: int) -> "Trajectory":
        return Trajectory(
            states=self.states[start:end],
            actions=self.actions[start:end],
            rewards=self.rewards[start:end],
            next_states=self.next_states[start:end],
            dones=self.dones[start:end],
            info={
                k: v[start:end] if isinstance(v, np.ndarray) else v
                for k, v in self.info.items()
            },
        )


@dataclass
class DetectionResult:
    scores: np.ndarray
    labels: np.ndarray
    threshold: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def detection_rate(self) -> float:
        return float(self.labels.mean())


@dataclass
class AnomalySpec:
    name: str
    category: str
    severity: float
    onset_step: int
    offset_step: Optional[int]
    params: Dict[str, Any] = field(default_factory=dict)

    def is_active(self, t: int) -> bool:
        if self.offset_step is None:
            return t >= self.onset_step
        return self.onset_step <= t < self.offset_step


@dataclass
class MetricResult:
    name: str
    value: float
    confidence_interval: Optional[Tuple[float, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        ci = ""
        if self.confidence_interval:
            ci = f" CI=[{self.confidence_interval[0]:.4f}, {self.confidence_interval[1]:.4f}]"
        return f"{self.name}: {self.value:.4f}{ci}"


class BaseAnomalyInjector(abc.ABC):
    def __init__(self, severity: float = 0.5, seed: int = 42, **kwargs):
        if kwargs:
            # Silently swallowing unknown kwargs would let typo'd
            # hyperparameters configure a different experiment than reported.
            raise TypeError(
                f"{type(self).__name__} received unexpected constructor "
                f"parameter(s): {', '.join(sorted(kwargs))}"
            )
        self.severity = np.clip(severity, 0.0, 1.0)
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self._anomaly_log: List[AnomalySpec] = []

    @abc.abstractmethod
    def inject(
        self,
        trajectory: Trajectory,
        onset_step: int,
        offset_step: Optional[int] = None,
    ) -> Tuple[Trajectory, np.ndarray]:
        ...

    @abc.abstractmethod
    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        ...

    @property
    @abc.abstractmethod
    def category(self) -> str:
        ...

    @property
    def requires_online_environment(self) -> bool:
        """Whether offline injection would misrepresent environment dynamics."""
        return False

    def get_log(self) -> List[AnomalySpec]:
        return list(self._anomaly_log)


class BaseDetector(abc.ABC):
    def __init__(self, **kwargs):
        if kwargs:
            # Silently swallowing unknown kwargs would let typo'd
            # hyperparameters configure a different experiment than reported.
            raise TypeError(
                f"{type(self).__name__} received unexpected constructor "
                f"parameter(s): {', '.join(sorted(kwargs))}"
            )
        self._is_fitted = False
        self._calibrated_threshold = None
        self.used_torch_fallback = False

    @abc.abstractmethod
    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        ...

    @abc.abstractmethod
    def score(self, trajectory: Trajectory) -> np.ndarray:
        ...

    def detect(
        self,
        trajectory: Trajectory,
        threshold: Optional[float] = None,
    ) -> DetectionResult:
        scores = self.score(trajectory)
        if threshold is None:
            threshold = self._default_threshold(scores)
        labels = (scores >= threshold).astype(int)
        metadata = {}
        if getattr(self, "used_torch_fallback", False):
            metadata["used_torch_fallback"] = True
        return DetectionResult(
            scores=scores,
            labels=labels,
            threshold=threshold,
            metadata=metadata,
        )

    def _split_fit_calibration(
        self,
        trajectories: Sequence[Trajectory],
        seed: int = 42,
        holdout_fraction: float = 0.1,
    ) -> Tuple[List[Trajectory], List[Trajectory]]:
        """Deterministic trajectory-level split for threshold calibration.

        Thresholds calibrated on the fitting data are systematically
        under-set for detectors that overfit their training trajectories.
        Following PEDM's 90/10 protocol, hold out ~``holdout_fraction`` of
        the trajectories for threshold calibration and fit on the rest.
        With fewer than two trajectories (or a non-positive fraction) both
        splits are the full input.
        """
        trajectories = list(trajectories)
        if len(trajectories) < 2 or holdout_fraction <= 0:
            return trajectories, trajectories
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(trajectories))
        n_holdout = int(round(len(trajectories) * holdout_fraction))
        n_holdout = max(1, min(len(trajectories) - 1, n_holdout))
        holdout = [trajectories[i] for i in perm[:n_holdout]]
        fit = [trajectories[i] for i in perm[n_holdout:]]
        return fit, holdout

    def _calibrate_threshold(
        self, trajectories: Sequence[Trajectory], percentile: float = 95
    ) -> None:
        all_scores = np.concatenate([self.score(t) for t in trajectories])
        self._calibrated_threshold = float(np.percentile(all_scores, percentile))

    def _default_threshold(self, scores: np.ndarray) -> float:
        if self._calibrated_threshold is not None:
            return self._calibrated_threshold
        return float(np.percentile(scores, 95))

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted


class BaseMetric(abc.ABC):
    @abc.abstractmethod
    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        ...

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    @property
    def requires_trajectory(self) -> bool:
        return False

    @property
    def higher_is_better(self) -> bool:
        return True
