from __future__ import annotations
import math
from typing import Any, Optional, Tuple
import numpy as np
from ood_rl_bench.core.base import (
    AnomalySpec,
    BaseAnomalyInjector,
    Trajectory,
)
from ood_rl_bench.core.registry import Registry


def _make_gt(length: int, onset: int, offset: Optional[int]) -> np.ndarray:
    gt = np.zeros(length, dtype=int)
    end = offset if offset is not None else length
    gt[onset:end] = 1
    return gt


def _jsonable_target(target):
    if isinstance(target, np.ndarray):
        return target.tolist()
    if isinstance(target, np.generic):
        return target.item()
    return target


def _corrupt_observations_additive(
    states: np.ndarray,
    next_states: np.ndarray,
    noise: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply additive noise consistently to states and next_states.

    noise: shape (T+1, state_dim) — corruption for observation timepoints 0..T.
    states[t] gets noise[t], next_states[t] gets noise[t+1].
    Zero noise preserves original values exactly.

    Window convention: callers corrupt observation timepoints
    ``[onset, offset)`` so that ``states[t]`` is corrupted exactly when
    ``gt[t] == 1``. ``next_states[t-1]`` is the same observation as
    ``states[t]`` and inherits its corruption via the one-step shift.
    """
    corrupted_states = states + noise[:-1]
    corrupted_next = next_states + noise[1:]
    return corrupted_states, corrupted_next


def _propagate_dynamics(
    trajectory: Trajectory,
    scale_fn,
    onset: int,
    end: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply dynamics scaling with causal propagation.

    scale_fn(t) returns the scale factor for the transition delta at step t.
    After modifying next_states[t], propagates to states[t+1] unless terminal.
    Uses the ORIGINAL delta (from the unmodified trajectory) applied from the
    current (possibly propagated) state.
    """
    T = trajectory.length
    original_delta = trajectory.next_states - trajectory.states
    c_states = trajectory.states.copy()
    c_next = trajectory.next_states.copy()

    for t in range(onset, min(end, T)):
        scale = scale_fn(t)
        c_next[t] = c_states[t] + original_delta[t] * scale
        if t + 1 < T and not trajectory.dones[t]:
            c_states[t + 1] = c_next[t]

    return c_states, c_next


# ── State anomalies ──────────────────────────────────────────────────────


@Registry.register(
    "anomaly",
    "gaussian_state_noise",
    metadata={
        "category": "state",
        "paper": "Sedlmeier2021",
    },
)
class GaussianStateNoise(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "state"

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        state_dim = trajectory.states.shape[1]
        std = self.severity * np.std(trajectory.states, axis=0)

        # Corrupt observation timepoints [onset, offset) so states[t] is
        # corrupted exactly when gt[t] == 1 (open-ended windows corrupt
        # through the final observation T).
        end_obs = offset_step if offset_step is not None else T + 1
        end_obs = min(end_obs, T + 1)

        noise = np.zeros((T + 1, state_dim))
        for t in range(onset_step, end_obs):
            noise[t] = self.rng.normal(0, 1, size=state_dim) * std

        corrupted_states, corrupted_next = _corrupt_observations_additive(
            trajectory.states, trajectory.next_states, noise
        )

        new_traj = Trajectory(
            states=corrupted_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=corrupted_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "gaussian_state_noise"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="gaussian_state_noise",
            category="state",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
        )


@Registry.register(
    "anomaly",
    "state_feature_dropout",
    metadata={
        "category": "state",
    },
)
class StateFeatureDropout(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "state"

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        state_dim = trajectory.states.shape[1]
        drop_prob = self.severity * 0.8

        # Corrupt observation timepoints [onset, offset): states[t] is
        # corrupted exactly when gt[t] == 1.
        end_obs = offset_step if offset_step is not None else T + 1
        end_obs = min(end_obs, T + 1)

        masks = np.ones((T + 1, state_dim))
        for t in range(onset_step, end_obs):
            drop = self.rng.random(state_dim) < drop_prob
            masks[t, drop] = 0.0

        corrupted_states = trajectory.states * masks[:T]
        corrupted_next = trajectory.next_states * masks[1:]

        new_traj = Trajectory(
            states=corrupted_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=corrupted_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "state_feature_dropout"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="state_feature_dropout",
            category="state",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
        )


@Registry.register(
    "anomaly",
    "correlation_break",
    metadata={
        "category": "state",
        "description": "Preserve marginal distributions but break inter-feature correlations.",
    },
)
class CorrelationBreak(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "state"

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        state_dim = trajectory.states.shape[1] if trajectory.states.ndim > 1 else 1

        if self.severity <= 0.0:
            # No corruption at zero severity; return a clean copy.
            new_traj = Trajectory(
                states=trajectory.states.copy(),
                actions=trajectory.actions.copy(),
                rewards=trajectory.rewards.copy(),
                next_states=trajectory.next_states.copy(),
                dones=trajectory.dones.copy(),
                info={**trajectory.info, "anomaly": "correlation_break"},
            )
            self._anomaly_log.append(self.get_spec(onset_step, offset_step))
            return new_traj, gt

        # Shuffle observation timepoints [onset, offset): states[t] is
        # corrupted exactly when gt[t] == 1, and next_states[t-1] (the same
        # observation) inherits the corruption via the one-step shift.
        end_obs = offset_step if offset_step is not None else T + 1
        end_obs = min(end_obs, T + 1)
        end_next = min(end_obs - 1, T)

        n_shuffle = max(1, int(self.severity * state_dim))
        dims = self.rng.choice(state_dim, size=n_shuffle, replace=False)

        # Build full observation timeline (T+1 timepoints)
        all_obs = np.zeros((T + 1, state_dim))
        all_obs[:T] = trajectory.states
        all_obs[T] = trajectory.next_states[T - 1]

        ood_indices = np.arange(onset_step, end_obs)
        if len(ood_indices) > 1:
            for d in dims:
                perm = self.rng.permutation(len(ood_indices))
                all_obs[ood_indices, d] = all_obs[ood_indices[perm], d]

        corrupted_states = trajectory.states.copy()
        corrupted_next = trajectory.next_states.copy()
        for t in range(onset_step, min(end_obs, T)):
            corrupted_states[t] = all_obs[t]
        for t in range(max(onset_step - 1, 0), end_next):
            corrupted_next[t] = all_obs[t + 1]

        new_traj = Trajectory(
            states=corrupted_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=corrupted_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "correlation_break"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="correlation_break",
            category="state",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
        )


# ── Action anomalies ─────────────────────────────────────────────────────


@Registry.register("anomaly", "stuck_actuator", metadata={"category": "action"})
class StuckActuator(BaseAnomalyInjector):
    def __init__(
        self,
        severity: float = 0.5,
        seed: int = 42,
        stuck_dims: Optional[list] = None,
        **kwargs,
    ):
        super().__init__(severity=severity, seed=seed, **kwargs)
        self.stuck_dims = stuck_dims

    @property
    def category(self) -> str:
        return "action"

    @property
    def requires_online_environment(self) -> bool:
        return True

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        corrupted_actions = trajectory.actions.copy()
        action_dim = corrupted_actions.shape[1] if corrupted_actions.ndim > 1 else 1

        if self.severity <= 0.0:
            new_traj = Trajectory(
                states=trajectory.states.copy(),
                actions=corrupted_actions,
                rewards=trajectory.rewards.copy(),
                next_states=trajectory.next_states.copy(),
                dones=trajectory.dones.copy(),
                info={**trajectory.info, "anomaly": "stuck_actuator"},
            )
            self._anomaly_log.append(self.get_spec(onset_step, offset_step))
            return new_traj, gt

        if self.stuck_dims is None and action_dim == 1:
            freeze_value = (
                corrupted_actions[onset_step].copy()
                if onset_step < T
                else np.zeros(1)
            )
            held_value = freeze_value.copy()
            for t in range(T):
                if not gt[t]:
                    continue
                if self.rng.rand() < float(self.severity):
                    corrupted_actions[t] = held_value
                else:
                    held_value = corrupted_actions[t].copy()
            new_traj = Trajectory(
                states=trajectory.states.copy(),
                actions=corrupted_actions,
                rewards=trajectory.rewards.copy(),
                next_states=trajectory.next_states.copy(),
                dones=trajectory.dones.copy(),
                info={
                    **trajectory.info,
                    "anomaly": "stuck_actuator",
                    "stuck_probability": float(self.severity),
                },
            )
            self._anomaly_log.append(self.get_spec(onset_step, offset_step))
            return new_traj, gt

        if self.stuck_dims is None:
            n_stuck = max(1, int(self.severity * action_dim))
            dims = self.rng.choice(action_dim, size=n_stuck, replace=False)
        else:
            dims = np.array(self.stuck_dims)

        freeze_values = (
            corrupted_actions[onset_step] if onset_step < T else np.zeros(action_dim)
        )

        for t in range(T):
            if gt[t]:
                if corrupted_actions.ndim > 1:
                    corrupted_actions[t, dims] = freeze_values[dims]
                else:
                    corrupted_actions[t] = freeze_values

        new_traj = Trajectory(
            states=trajectory.states.copy(),
            actions=corrupted_actions,
            rewards=trajectory.rewards.copy(),
            next_states=trajectory.next_states.copy(),
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "stuck_actuator"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="stuck_actuator",
            category="action",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
            params={"stuck_dims": self.stuck_dims},
        )


# ── Reward anomalies ─────────────────────────────────────────────────────


@Registry.register(
    "anomaly",
    "dynamics_scaling",
    metadata={
        "category": "dynamics",
        "description": "Scale transition dynamics (e.g., gravity, friction changes).",
    },
)
class DynamicsScaling(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "dynamics"

    @property
    def requires_online_environment(self) -> bool:
        return True

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        end = offset_step if offset_step is not None else T
        scale = 1.0 + self.severity * 1.5

        c_states, c_next = _propagate_dynamics(
            trajectory, lambda t: scale, onset_step, end
        )

        new_traj = Trajectory(
            states=c_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=c_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "dynamics_scaling"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="dynamics_scaling",
            category="dynamics",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
        )


@Registry.register(
    "anomaly",
    "action_conditioned_dynamics",
    metadata={
        "category": "dynamics",
        "description": "Shift dynamics only for transitions under a specific action.",
    },
)
class ActionConditionedDynamics(BaseAnomalyInjector):
    def __init__(
        self,
        severity: float = 0.5,
        seed: int = 42,
        target_action: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(severity=severity, seed=seed, **kwargs)
        self.target_action = target_action

    @property
    def category(self) -> str:
        return "dynamics"

    @property
    def requires_online_environment(self) -> bool:
        return True

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        end = offset_step if offset_step is not None else T

        actions = np.asarray(trajectory.actions)
        is_multidim = actions.ndim > 1 and actions.shape[1] > 1
        actions_flat = actions[:, 0] if actions.ndim > 1 else actions

        target = self.target_action
        if target is None:
            # Detect discrete (integer-valued) vs continuous action space.
            is_discrete = (
                not is_multidim
                and np.allclose(actions_flat, np.round(actions_flat), atol=1e-6)
            )
            if is_discrete:
                unique_actions = np.unique(actions_flat.astype(int))
                target = int(self.rng.choice(unique_actions))
            else:
                # Continuous actions: sample a target vector from observed actions.
                target = np.asarray(actions[self.rng.randint(len(actions))], dtype=float)
        self._resolved_target = target

        ood_scale = 1.0 - self.severity * 0.8

        if isinstance(target, (int, np.integer)):
            def scale_fn(t):
                if int(actions_flat[t]) == int(target):
                    return ood_scale
                return 1.0
        else:
            # Continuous: apply the scale to transitions near the target
            # action vector, using 10% of the observed action norm range.
            action_rows = actions if actions.ndim > 1 else actions[:, None]
            target_vec = np.asarray(target, dtype=float)
            if target_vec.ndim == 0:
                target_vec = np.array([float(target_vec)])
            action_norms = np.linalg.norm(action_rows, axis=1)
            action_range = float(action_norms.max() - action_norms.min())
            match_radius = max(0.1 * action_range, 1e-6)

            def scale_fn(t):
                if np.linalg.norm(action_rows[t] - target_vec) < match_radius:
                    return ood_scale
                return 1.0

        c_states, c_next = _propagate_dynamics(
            trajectory, scale_fn, onset_step, end
        )

        new_traj = Trajectory(
            states=c_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=c_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "action_conditioned_dynamics"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="action_conditioned_dynamics",
            category="dynamics",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
            params={
                "target_action": _jsonable_target(
                    getattr(self, "_resolved_target", self.target_action)
                )
            },
        )


@Registry.register(
    "anomaly",
    "gradual_drift",
    metadata={
        "category": "dynamics",
        "description": "Linearly interpolate from ID dynamics to OOD dynamics over a ramp period.",
    },
)
class GradualDrift(BaseAnomalyInjector):
    def __init__(
        self,
        severity: float = 0.5,
        seed: int = 42,
        ramp_steps: int = 200,
        **kwargs,
    ):
        super().__init__(severity=severity, seed=seed, **kwargs)
        self.ramp_steps = ramp_steps

    @property
    def category(self) -> str:
        return "dynamics"

    @property
    def requires_online_environment(self) -> bool:
        return True

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        end = offset_step if offset_step is not None else T
        max_scale = 1.0 + self.severity * 1.5
        ramp = self.ramp_steps

        def scale_fn(t):
            progress = min(1.0, (t - onset_step) / max(ramp, 1))
            return 1.0 + (max_scale - 1.0) * progress

        c_states, c_next = _propagate_dynamics(
            trajectory, scale_fn, onset_step, end
        )

        new_traj = Trajectory(
            states=c_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=c_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "gradual_drift"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="gradual_drift",
            category="dynamics",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
            params={"ramp_steps": self.ramp_steps},
        )


# ── Temporal anomalies ───────────────────────────────────────────────────


@Registry.register(
    "anomaly",
    "regime_switch",
    metadata={
        "category": "temporal",
        "description": "Abrupt regime change in state dynamics.",
    },
)
class RegimeSwitch(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "temporal"

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        gt = _make_gt(T, onset_step, offset_step)
        end = offset_step if offset_step is not None else T

        pre_mean = (
            trajectory.states[:onset_step].mean(axis=0)
            if onset_step > 0
            else np.zeros(trajectory.states.shape[1])
        )
        pre_std = (
            trajectory.states[:onset_step].std(axis=0)
            if onset_step > 0
            else np.ones(trajectory.states.shape[1])
        )

        mean_shift = self.severity * 2.0 * pre_std
        var_scale = 1.0 + self.severity * 2.0

        corrupted_states = trajectory.states.copy()
        corrupted_next = trajectory.next_states.copy()

        for t in range(onset_step, end):
            corrupted_states[t] = (
                pre_mean + (trajectory.states[t] - pre_mean) * var_scale + mean_shift
            )
        for t in range(onset_step, end):
            corrupted_next[t] = (
                pre_mean
                + (trajectory.next_states[t] - pre_mean) * var_scale
                + mean_shift
            )

        new_traj = Trajectory(
            states=corrupted_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=corrupted_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "regime_switch"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="regime_switch",
            category="temporal",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
        )


@Registry.register(
    "anomaly",
    "observation_delay",
    metadata={
        "category": "temporal",
        "description": "Replace current state with a stale observation from k steps ago.",
    },
)
class ObservationDelay(BaseAnomalyInjector):
    def __init__(
        self,
        severity: float = 0.5,
        seed: int = 42,
        max_delay: int = 10,
        **kwargs,
    ):
        super().__init__(severity=severity, seed=seed, **kwargs)
        self.max_delay = max_delay

    @property
    def category(self) -> str:
        return "temporal"

    def inject(
        self, trajectory: Trajectory, onset_step: int, offset_step: Optional[int] = None
    ) -> Tuple[Trajectory, np.ndarray]:
        T = trajectory.length
        state_dim = trajectory.states.shape[1]

        if self.severity <= 0.0:
            # No corruption at zero severity; return a clean copy with an
            # empty ground-truth mask.
            gt = _make_gt(T, onset_step, offset_step)
            gt[:] = 0
            new_traj = Trajectory(
                states=trajectory.states.copy(),
                actions=trajectory.actions.copy(),
                rewards=trajectory.rewards.copy(),
                next_states=trajectory.next_states.copy(),
                dones=trajectory.dones.copy(),
                info={**trajectory.info, "anomaly": "observation_delay"},
            )
            self._anomaly_log.append(self.get_spec(onset_step, offset_step))
            return new_traj, gt

        delay = max(1, int(math.ceil(self.severity * self.max_delay)))

        # Ground truth: the first `delay` steps after onset receive pre-onset
        # (clean) observations, so they are indistinguishable from ID data for
        # state-distribution detectors.  Start the GT anomaly window at
        # onset + delay so detectors are not penalised for those steps.
        gt_onset = min(onset_step + delay, offset_step if offset_step is not None else T)
        gt = _make_gt(T, gt_onset, offset_step)

        # Delay observation timepoints [onset, offset) so states[offset]
        # (whose step is labelled gt == 0) stays clean.
        end_obs = offset_step if offset_step is not None else T + 1
        end_obs = min(end_obs, T + 1)
        end_next = offset_step if offset_step is not None else T

        # Build observation timeline
        all_obs = np.zeros((T + 1, state_dim))
        all_obs[:T] = trajectory.states
        all_obs[T] = trajectory.next_states[T - 1]

        delayed = all_obs.copy()
        for t in range(onset_step, end_obs):
            delayed[t] = all_obs[max(0, t - delay)]

        corrupted_states = trajectory.states.copy()
        corrupted_next = trajectory.next_states.copy()
        for t in range(onset_step, T):
            corrupted_states[t] = delayed[t]
        for t in range(max(0, onset_step - 1), end_next):
            corrupted_next[t] = delayed[t + 1]

        new_traj = Trajectory(
            states=corrupted_states,
            actions=trajectory.actions.copy(),
            rewards=trajectory.rewards.copy(),
            next_states=corrupted_next,
            dones=trajectory.dones.copy(),
            info={**trajectory.info, "anomaly": "observation_delay"},
        )
        self._anomaly_log.append(self.get_spec(onset_step, offset_step))
        return new_traj, gt

    def get_spec(self, onset_step: int = 0, offset_step: Optional[int] = None) -> AnomalySpec:
        return AnomalySpec(
            name="observation_delay",
            category="temporal",
            severity=self.severity,
            onset_step=onset_step,
            offset_step=offset_step,
            params={"max_delay": self.max_delay},
        )
