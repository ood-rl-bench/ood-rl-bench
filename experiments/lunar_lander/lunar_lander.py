#!/usr/bin/env python3
"""OOD-RL-Bench — LunarLander-v3 benchmark.

Hybrid protocol: offline observation/log anomalies + online dynamics anomalies.
The runner keeps one detector suite and one ID calibration set:

1. Fit the OOD-RL-Bench detectors on clean LunarLander trajectories.
2. Run anomalies that do not require a live environment through post-hoc
   trajectory injection.
3. Run anomalies that require a live environment through live LunarLander
   collection, then score the resulting trajectories with the same detectors.

The online dynamics are LunarLander-specific proxy interventions:
- ``stuck_actuator`` sends a frozen action to the environment after onset
  with severity interpreted as the post-onset probability of executing the
  held action instead of the policy command.
- ``dynamics_scaling`` scales post-onset state increments and writes the
  modified state back into the Box2D lander before the next step.
- ``action_conditioned_dynamics`` scales increments only when the commanded
  action matches the configured target action.
- ``gradual_drift`` ramps the increment scale after onset.

Usage:
    python lunar_lander.py            # full severity sweep (the paper protocol)
    python lunar_lander.py --quick    # single severity per anomaly (fast)
"""

from __future__ import annotations
import argparse
import hashlib
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium.envs.box2d import lunar_lander as gym_lunar

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ood_rl_bench.core.base import DetectionResult, Trajectory
from ood_rl_bench import __version__ as FRAMEWORK_VERSION
from ood_rl_bench.core.protocol import (
    EpisodeEvaluation,
    EvaluationProtocol,
    ScoreTrendProfile,
)
from ood_rl_bench.core.registry import Registry
import ood_rl_bench.anomalies
import ood_rl_bench.detectors
import ood_rl_bench.metrics  # noqa: F401
from ood_rl_bench.utils.imports import load_attr_from_file
from training_utils import (
    anomaly_configs_to_tuples,
    anomaly_requires_online_environment,
    load_env_config,
)


OUTPUT_ROOT = Path(__file__).parent / "output"
CONFIG_PATH = Path(__file__).with_name("lunar_lander.yaml")
REPO_ROOT = Path(__file__).resolve().parents[2]
ONLINE_REQUIRED = {
    "stuck_actuator",
    "dynamics_scaling",
    "action_conditioned_dynamics",
    "gradual_drift",
}
MODE_OFFLINE = "offline_posthoc"
MODE_ONLINE = "online_live"
OFFLINE_PROTOCOL = {
    "kind": MODE_OFFLINE,
    "interpretation": "Post-hoc corruption of recorded LunarLander trajectory fields.",
}
ONLINE_PROTOCOL = {
    "kind": "online_lunar_lander_proxy",
    "interpretation": (
        "Live LunarLander collection with runner-side proxy interventions; "
        "these are not native environment-parameter changes."
    ),
    "interventions": {
        "stuck_actuator": "Freezes the executed action after onset.",
        "dynamics_scaling": "Scales observed state increments and writes the adjusted state back into Box2D.",
        "action_conditioned_dynamics": "Scales state increments only when the commanded action matches target_action.",
        "gradual_drift": "Ramps the state-increment scale after onset.",
    },
}
EXECUTION_PROTOCOLS = {
    MODE_OFFLINE: OFFLINE_PROTOCOL,
    MODE_ONLINE: ONLINE_PROTOCOL,
}
PRIMARY_TREND_VARIANT = "demean"
PRIMARY_TREND_ALIGNMENT = "absolute"
TREND_ABLATIONS = {
    "raw": None,
    "demean_absolute": ("demean", "absolute"),
    "zscore_absolute": ("zscore", "absolute"),
    "robust_zscore_absolute": ("robust_zscore", "absolute"),
    "demean_fractional": ("demean", "fractional"),
}
BLOCK_CI_METRICS = {"auroc", "auprc", "fpr_at_95tpr"}
MATCHED_TIME_METRICS = {"auroc", "auprc", "fpr_at_95tpr"}


# ── Policy, configuration, and shared benchmark machinery ──────────────
# The detector suite, metrics, anomaly set, and episode counts all come from
# lunar_lander.yaml, so the hybrid run evaluates exactly the configured suite.

CHECKPOINT_PATH = Path(__file__).parent / "checkpoints" / "dqn_flat_best.pt"
MLPQNetwork = load_attr_from_file(
    "_ood_rl_bench_lunar_lander_network",
    Path(__file__).with_name("network.py"),
    "MLPQNetwork",
)

_CFG = load_env_config("lunar_lander")
_ENV = _CFG["environment"]
_B = _CFG["benchmark"]

ENV_ID = str(_ENV["id"])
STATE_DIM = int(_ENV["state_dim"])
N_ACTIONS = int(_ENV["n_actions"])

N_ID = int(_B["n_id"])
N_OOD = int(_B["n_ood"])
N_STEPS = int(_B["n_steps"])

DETECTOR_NAMES = list(_B["detectors"])
METRIC_NAMES = list(_B["metrics"])
ANOMALY_CONFIGS_SINGLE = anomaly_configs_to_tuples(_B["anomaly_configs_single"])
ANOMALY_SEVERITY_SWEEP = dict(_B["anomaly_severity_sweep"])


def _get_git_hash() -> str:
    return "unknown"


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_policy(device: torch.device) -> MLPQNetwork:
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    q_net = MLPQNetwork(state_dim=STATE_DIM, n_actions=N_ACTIONS).to(device)
    q_net.load_state_dict(ckpt["q_net_state_dict"])
    q_net.eval()
    return q_net


def collect_lunar_trajectory(
    q_net: MLPQNetwork,
    device: torch.device,
    n_steps: int = 500,
    seed: int = 42,
    policy: str = "dqn",
    noise: float = 0.05,
) -> Trajectory:
    env = gym.make(ENV_ID)
    rng = np.random.RandomState(seed)

    reset_count = 0
    state, _ = env.reset(seed=int(seed))

    states_list = []
    actions_list = []
    rewards_list = []
    next_states_list = []
    dones_list = []

    for t in range(n_steps):
        if policy == "dqn":
            state_t = torch.from_numpy(state).unsqueeze(0).to(device)
            with torch.no_grad():
                action = int(q_net(state_t).argmax(dim=-1).item())
        elif policy == "noisy_dqn":
            if rng.rand() < noise:
                action = rng.randint(4)
            else:
                state_t = torch.from_numpy(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    action = int(q_net(state_t).argmax(dim=-1).item())
        else:  # random
            action = rng.randint(4)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        states_list.append(state)
        actions_list.append([float(action)])
        rewards_list.append(reward)
        next_states_list.append(next_state)
        dones_list.append(done)

        state = next_state
        if done:
            reset_count += 1
            state, _ = env.reset(seed=int(seed + reset_count * 7919))

    env.close()

    return Trajectory(
        states=np.array(states_list),
        actions=np.array(actions_list),
        rewards=np.array(rewards_list),
        next_states=np.array(next_states_list),
        dones=np.array(dones_list, dtype=bool),
        info={
            "action_space_type": "discrete",
            "n_actions": N_ACTIONS,
            "actions_are": "executed",
        },
    )


def _collect_id_data(q_net, device):
    """Collect in-distribution trajectories."""
    print("\n[1] COLLECTING ID TRAJECTORIES (LunarLander-v3)")
    print("-" * 72)

    id_trajectories = [
        collect_lunar_trajectory(q_net, device, n_steps=N_STEPS, seed=i, policy="noisy_dqn")
        for i in range(N_ID)
    ]

    sample = id_trajectories[0]
    print(f"  Collected {N_ID} ID trajectories ({N_STEPS} steps each)")
    print(
        f"  State dim: {sample.states.shape[1]} "
        f"(x, y, vx, vy, angle, ang_vel, left_leg, right_leg)"
    )
    print(f"  Action dim: {sample.actions.shape[1]} (discrete: 0=noop, 1=left, 2=main, 3=right)")
    return id_trajectories


def _fit_detectors(id_trajectories):
    """Fit all detectors on ID data."""
    print(f"\n[2] FITTING {len(DETECTOR_NAMES)} DETECTORS ON ID DATA")
    print("-" * 72)

    detectors = {}
    for dname in DETECTOR_NAMES:
        det = Registry.create("detector", dname)
        det.fit(id_trajectories, seed=42)
        detectors[dname] = det
        print(f"  ✓ {dname}")
    return detectors


def _create_protocol():
    """Create evaluation protocol with standard metrics."""
    metrics = [Registry.create("metric", mn) for mn in METRIC_NAMES]
    return EvaluationProtocol(metrics=metrics, bootstrap_samples=200)


def _print_results(aggregated, baseline_fprs, anom_name):
    key_metrics = ["auroc", "fpr_at_95tpr", "detection_delay", "temporal_auroc"]

    anom_results = [a for a in aggregated if a.anomaly_name == anom_name]
    anom_results.sort(key=lambda x: x.metric_means.get("auroc", 0), reverse=True)

    header = f"  {'Detector':<28}  {'clean_fpr':>9}"
    for mn in key_metrics:
        header += f" {mn:>16}"
    print(header)
    print("  " + "─" * (38 + 16 * len(key_metrics)))

    for ar in anom_results:
        clean_fpr = baseline_fprs.get(ar.detector_name, 0.0)
        row = f"  {ar.detector_name:<28}  {clean_fpr:>8.3f} "
        for mn in key_metrics:
            mean = ar.metric_means.get(mn, 0.0)
            std = ar.metric_stds.get(mn, 0.0)
            row += f" {mean:>7.3f}±{std:<6.3f}"
        print(row)


def _print_sweep_tables(anom_name, severity_aggs, baseline_fprs):
    """Print AUROC and detection delay tables for one anomaly across severities.

    severity_aggs: list of (severity, [AggregatedResult, ...]) pairs, one per severity level.
    """
    severities = [s for s, _ in severity_aggs]
    # Collect detector names from first severity (all have the same set)
    det_names = sorted(
        {ar.detector_name for _, aggs in severity_aggs for ar in aggs}
    )

    # Sort detectors by mean AUROC across all severities (descending)
    def _det_mean_auroc(dname):
        vals = []
        for _, aggs in severity_aggs:
            for ar in aggs:
                if ar.detector_name == dname:
                    vals.append(ar.metric_means.get("auroc", 0.0))
        return np.mean(vals) if vals else 0.0

    det_names.sort(key=_det_mean_auroc, reverse=True)

    # Build lookup: (detector, severity_idx) -> AggregatedResult
    lookup = {}
    for si, (sev, aggs) in enumerate(severity_aggs):
        for ar in aggs:
            lookup[(ar.detector_name, si)] = ar

    # ── AUROC table ──
    sev_headers = "".join(f" {'s=' + str(s):>9}" for s in severities)
    print("\n  AUROC")
    print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
    print("  " + "─" * (28 + 10 * len(severities) + 8))

    for dname in det_names:
        row = f"  {dname:<28}"
        vals = []
        for si in range(len(severities)):
            ar = lookup.get((dname, si))
            v = ar.metric_means["auroc"] if ar else 0.0
            vals.append(v)
            row += f" {v:>9.3f}"
        row += f"  {np.mean(vals):>6.3f}"
        print(row)

    # ── Detection Delay table ──
    print("\n  Detection Delay (steps)")
    print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
    print("  " + "─" * (28 + 10 * len(severities) + 8))

    for dname in det_names:
        row = f"  {dname:<28}"
        vals = []
        for si in range(len(severities)):
            ar = lookup.get((dname, si))
            v = ar.metric_means["detection_delay"] if ar else 0.0
            vals.append(v)
            row += f" {v:>9.1f}"
        row += f"  {np.mean(vals):>6.1f}"
        print(row)

    # ── FPR@95TPR table ──
    print("\n  FPR @ 95% TPR")
    print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
    print("  " + "─" * (28 + 10 * len(severities) + 8))

    for dname in det_names:
        row = f"  {dname:<28}"
        vals = []
        for si in range(len(severities)):
            ar = lookup.get((dname, si))
            v = ar.metric_means["fpr_at_95tpr"] if ar else 0.0
            vals.append(v)
            row += f" {v:>9.3f}"
        row += f"  {np.mean(vals):>6.3f}"
        print(row)


def _make_run_dir(mode: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"{ts}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_yaml(data: dict[str, Any], path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _symlink_latest_hybrid(run_dir: Path) -> None:
    latest = OUTPUT_ROOT / "latest_hybrid"
    if latest.is_symlink():
        latest.unlink()
    elif latest.exists():
        raise FileExistsError(f"Refusing to replace non-symlink path: {latest}")
    latest.symlink_to(run_dir.name)


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_path(path: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return path.name


def _run_provenance() -> dict[str, Any]:
    checkpoint_path = Path(CHECKPOINT_PATH)
    return {
        "git_hash": _get_git_hash(),
        "config_path": _artifact_path(CONFIG_PATH),
        "config_sha256": _sha256_file(CONFIG_PATH),
        "policy_checkpoint_path": _artifact_path(checkpoint_path),
        "policy_checkpoint_sha256": _sha256_file(checkpoint_path),
    }


def _policy_action(q_net, device, state: np.ndarray, rng: np.random.RandomState) -> int:
    if rng.rand() < 0.05:
        return int(rng.randint(N_ACTIONS))
    state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        return int(q_net(state_t).argmax(dim=-1).item())


def _lunar_state_shaping(state: np.ndarray) -> float:
    return float(
        -100 * np.sqrt(state[0] * state[0] + state[1] * state[1])
        - 100 * np.sqrt(state[2] * state[2] + state[3] * state[3])
        - 100 * abs(state[4])
        + 10 * state[6]
        + 10 * state[7]
    )


def _discrete_fuel_cost(action: int) -> float:
    if int(action) == 2:
        return 0.30
    if int(action) in {1, 3}:
        return 0.03
    return 0.0


def _set_lander_state_from_obs(env, obs: np.ndarray) -> None:
    """Write an 8-D LunarLander observation back into the Box2D body."""
    unwrapped = env.unwrapped
    lander = unwrapped.lander
    if lander is None:
        return

    x_half = gym_lunar.VIEWPORT_W / gym_lunar.SCALE / 2
    y_half = gym_lunar.VIEWPORT_H / gym_lunar.SCALE / 2
    x = float(obs[0] * x_half + x_half)
    y = float(obs[1] * y_half + (unwrapped.helipad_y + gym_lunar.LEG_DOWN / gym_lunar.SCALE))
    vx = float(obs[2] * gym_lunar.FPS / x_half)
    vy = float(obs[3] * gym_lunar.FPS / y_half)
    angle = float(obs[4])
    angular_velocity = float(obs[5] * gym_lunar.FPS / 20.0)

    lander.position = (x, y)
    lander.linearVelocity = (vx, vy)
    lander.angle = angle
    lander.angularVelocity = angular_velocity
    lander.awake = True


def _scale_for_online_anomaly(
    anom_name: str,
    params: dict[str, Any],
    severity: float,
    t: int,
    onset: int,
    command_action: int,
) -> float:
    if t < onset:
        return 1.0
    if anom_name == "dynamics_scaling":
        return 1.0 + severity * 1.5
    if anom_name == "gradual_drift":
        ramp_steps = int(params.get("ramp_steps", 200))
        max_scale = 1.0 + severity * 1.5
        progress = min(1.0, (t - onset) / max(ramp_steps, 1))
        return 1.0 + (max_scale - 1.0) * progress
    if anom_name == "action_conditioned_dynamics":
        target_action = int(params.get("target_action", 2))
        if int(command_action) == target_action:
            return 1.0 - severity * 0.8
    return 1.0


def _apply_online_dynamics(
    env,
    state: np.ndarray,
    next_state: np.ndarray,
    reward: float,
    terminated: bool,
    scale: float,
    action: int,
    prev_shaping_before_step: float | None,
) -> tuple[np.ndarray, float, bool]:
    if abs(scale - 1.0) < 1e-9:
        return next_state, float(reward), bool(terminated)

    adjusted = state + (next_state - state) * scale
    adjusted = np.asarray(adjusted, dtype=np.float32)
    adjusted[6:8] = next_state[6:8]

    # Box2D puts the body to sleep once it has come to rest; capture that
    # before _set_lander_state_from_obs forces ``awake = True`` so the
    # landed-at-rest (+100) termination path stays reachable.
    landed_at_rest = env.unwrapped.lander is not None and not env.unwrapped.lander.awake
    _set_lander_state_from_obs(env, adjusted)

    shaping = _lunar_state_shaping(adjusted)
    adjusted_reward = 0.0
    if prev_shaping_before_step is not None:
        adjusted_reward = shaping - float(prev_shaping_before_step)
    adjusted_reward -= _discrete_fuel_cost(action)
    env.unwrapped.prev_shaping = shaping

    adjusted_terminated = bool(terminated)
    if env.unwrapped.game_over or abs(float(adjusted[0])) >= 1.0:
        adjusted_terminated = True
        adjusted_reward = -100.0
    if landed_at_rest:
        adjusted_terminated = True
        adjusted_reward = 100.0

    return adjusted, float(adjusted_reward), adjusted_terminated


def _collect_online_trajectory(
    q_net,
    device,
    anom_name: str | None,
    params: dict[str, Any] | None,
    severity: float,
    n_steps: int,
    seed: int,
) -> tuple[Trajectory, np.ndarray]:
    is_clean = anom_name is None
    params = params or {}
    if not is_clean and anom_name not in ONLINE_REQUIRED:
        raise ValueError(f"{anom_name} is not implemented as an online-required anomaly")

    env = gym.make(ENV_ID)
    rng = np.random.RandomState(seed)
    reset_count = 0
    state, _ = env.reset(seed=int(seed))
    state = np.asarray(state, dtype=np.float32)
    onset = n_steps // 3
    gt = np.zeros(n_steps, dtype=int)
    if not is_clean:
        gt[onset:] = 1

    states_list = []
    actions_list = []
    rewards_list = []
    next_states_list = []
    dones_list = []
    commanded_actions = []
    executed_actions = []
    dynamics_scales = []
    frozen_action: int | None = None

    for t in range(n_steps):
        command_action = _policy_action(q_net, device, state, rng)
        executed_action = command_action

        if not is_clean and anom_name == "stuck_actuator" and t >= onset and severity > 0:
            if frozen_action is None:
                frozen_action = command_action
            if rng.rand() < min(1.0, float(severity)):
                executed_action = frozen_action
            else:
                frozen_action = command_action
                executed_action = command_action

        prev_shaping = env.unwrapped.prev_shaping
        next_state, reward, terminated, truncated, _ = env.step(int(executed_action))
        next_state = np.asarray(next_state, dtype=np.float32)

        scale = 1.0
        if not is_clean:
            scale = _scale_for_online_anomaly(
                anom_name, params, severity, t, onset, command_action
            )
        if (
            not is_clean
            and anom_name in {"dynamics_scaling", "action_conditioned_dynamics", "gradual_drift"}
        ):
            next_state, reward, terminated = _apply_online_dynamics(
                env,
                state,
                next_state,
                reward,
                terminated,
                scale,
                executed_action,
                prev_shaping,
            )

        done = bool(terminated or truncated)
        states_list.append(state.copy())
        actions_list.append([float(command_action)])
        rewards_list.append(float(reward))
        next_states_list.append(next_state.copy())
        dones_list.append(done)
        commanded_actions.append([float(command_action)])
        executed_actions.append([float(executed_action)])
        dynamics_scales.append(float(scale))

        state = next_state
        if done:
            reset_count += 1
            state, _ = env.reset(seed=int(seed + reset_count * 7919))
            state = np.asarray(state, dtype=np.float32)
            frozen_action = None

    env.close()

    trajectory = Trajectory(
        states=np.asarray(states_list, dtype=np.float32),
        actions=np.asarray(actions_list, dtype=np.float32),
        rewards=np.asarray(rewards_list, dtype=np.float32),
        next_states=np.asarray(next_states_list, dtype=np.float32),
        dones=np.asarray(dones_list, dtype=bool),
        info={
            "anomaly": anom_name if anom_name is not None else "clean",
            "execution_mode": MODE_ONLINE if not is_clean else "online_clean",
            "severity": float(severity),
            "action_space_type": "discrete",
            "n_actions": N_ACTIONS,
            "actions_are": "commanded",
            "commanded_actions": np.asarray(commanded_actions, dtype=np.float32),
            "executed_actions": np.asarray(executed_actions, dtype=np.float32),
            "dynamics_scales": np.asarray(dynamics_scales, dtype=np.float32),
        },
    )
    return trajectory, gt


def collect_online_clean_trajectory(q_net, device, n_steps: int, seed: int) -> Trajectory:
    trajectory, _ = _collect_online_trajectory(
        q_net=q_net,
        device=device,
        anom_name=None,
        params={},
        severity=0.0,
        n_steps=n_steps,
        seed=seed,
    )
    return trajectory


def collect_online_required_trajectory(
    q_net,
    device,
    anom_name: str,
    params: dict[str, Any],
    severity: float,
    n_steps: int,
    seed: int,
) -> tuple[Trajectory, np.ndarray]:
    return _collect_online_trajectory(
        q_net=q_net,
        device=device,
        anom_name=anom_name,
        params=params,
        severity=severity,
        n_steps=n_steps,
        seed=seed,
    )


def _split_single_configs() -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    offline = []
    online = []
    for name, params in ANOMALY_CONFIGS_SINGLE:
        injector_params = {k: v for k, v in params.items() if k != "severity"}
        severity = float(params["severity"])
        if anomaly_requires_online_environment(name, injector_params, severity):
            online.append((name, dict(params)))
        else:
            offline.append((name, dict(params)))
    return offline, online


def _split_sweep_configs() -> tuple[dict[str, dict], dict[str, dict]]:
    offline = {}
    online = {}
    for name, cfg in ANOMALY_SEVERITY_SWEEP.items():
        severities = list(cfg["severities"])
        params = dict(cfg["extra_params"])
        requires_online = anomaly_requires_online_environment(
            name, params, float(severities[0])
        )
        target = online if requires_online else offline
        target[name] = {"severities": severities, "extra_params": params}
    return offline, online


def _aggregate_by_detector(aggregated) -> dict[str, Any]:
    return {ar.detector_name: ar for ar in aggregated}


def _aggregate_by_detector_anomaly(aggregated) -> dict[tuple[str, str], Any]:
    return {(ar.detector_name, ar.anomaly_name): ar for ar in aggregated}


def _evaluate_matched_time_result(
    protocol,
    anomaly_result: DetectionResult,
    clean_result: DetectionResult,
    ground_truth: np.ndarray,
    detector_name: str,
    anomaly_name: str,
    seed: int,
) -> EpisodeEvaluation:
    """Evaluate raw OOD post-onset scores against clean scores at the same timesteps."""
    anomaly_scores = np.asarray(anomaly_result.scores, dtype=float)
    clean_scores = np.asarray(clean_result.scores, dtype=float)
    gt = np.asarray(ground_truth, dtype=int)
    n = min(len(gt), len(anomaly_scores), len(clean_scores))
    positive_idx = np.flatnonzero(gt[:n] == 1)

    if positive_idx.size == 0:
        matched_scores = np.array([], dtype=float)
        matched_gt = np.array([], dtype=int)
    else:
        pos_scores = anomaly_scores[positive_idx]
        neg_scores = clean_scores[positive_idx]
        matched_scores = np.concatenate([pos_scores, neg_scores]).astype(float)
        matched_gt = np.concatenate(
            [
                np.ones(len(pos_scores), dtype=int),
                np.zeros(len(neg_scores), dtype=int),
            ]
        )

    threshold = float(anomaly_result.threshold)
    matched_result = DetectionResult(
        scores=matched_scores,
        labels=(matched_scores >= threshold).astype(int),
        threshold=threshold,
        metadata={
            "score_comparison": "matched_time_clean_vs_anomaly",
            "negative_class": "clean trajectory scores at timesteps where the anomaly ground truth is positive",
            "positive_class": "anomalous trajectory scores at timesteps where the anomaly ground truth is positive",
            "n_positive": int(positive_idx.size),
            "n_negative": int(positive_idx.size),
        },
    )
    metric_results = {}
    for metric in protocol.metrics:
        if metric.name in MATCHED_TIME_METRICS:
            metric_results[metric.name] = metric.compute(matched_gt, matched_result)

    return EpisodeEvaluation(
        detector_name=detector_name,
        anomaly_name=anomaly_name,
        seed=seed,
        metrics=metric_results,
        ground_truth=matched_gt.copy(),
        scores=matched_scores.copy(),
        labels=np.asarray(matched_result.labels, dtype=int).copy(),
    )


def _evaluate_trajectory_set(
    detectors,
    protocol,
    trajectories,
    labels,
    anomaly_name: str,
    score_profiles: dict[str, ScoreTrendProfile] | None = None,
    matched_clean_trajectories: list[Trajectory] | None = None,
    ci_method: str = "episode",
    include_ablations: bool = False,
):
    evaluations = []
    detrended_evaluations = []
    matched_time_evaluations = []
    ablation_evaluations = {
        name: []
        for name, spec in TREND_ABLATIONS.items()
        if include_ablations and spec is not None
    }
    for ep, (trajectory, gt) in enumerate(zip(trajectories, labels)):
        clean_trajectory = (
            matched_clean_trajectories[ep]
            if matched_clean_trajectories is not None and ep < len(matched_clean_trajectories)
            else None
        )
        for detector_name, detector in detectors.items():
            raw_result = detector.detect(trajectory)
            evaluations.append(
                protocol.evaluate_detection_result(
                    result=raw_result,
                    trajectory=trajectory,
                    ground_truth=gt,
                    detector_name=detector_name,
                    anomaly_name=anomaly_name,
                    seed=ep,
                )
            )
            if score_profiles is not None:
                detrended_evaluations.append(
                    protocol.evaluate_detection_result(
                        result=raw_result,
                        trajectory=trajectory,
                        ground_truth=gt,
                        detector_name=detector_name,
                        anomaly_name=anomaly_name,
                        seed=ep,
                        result_transform=score_profiles[
                            detector_name
                        ].transform_demean,
                    )
                )
            if clean_trajectory is not None:
                clean_result = detector.detect(clean_trajectory)
                matched_time_evaluations.append(
                    _evaluate_matched_time_result(
                        protocol,
                        raw_result,
                        clean_result,
                        gt,
                        detector_name,
                        anomaly_name,
                        ep,
                    )
                )
            if score_profiles is not None:
                for ablation_name, spec in TREND_ABLATIONS.items():
                    if not include_ablations or spec is None:
                        continue
                    variant, alignment = spec
                    ablation_evaluations[ablation_name].append(
                        protocol.evaluate_detection_result(
                            result=raw_result,
                            trajectory=trajectory,
                            ground_truth=gt,
                            detector_name=detector_name,
                            anomaly_name=anomaly_name,
                            seed=ep,
                            result_transform=lambda result, v=variant, a=alignment, p=score_profiles[
                                detector_name
                            ]: p.transform(result, variant=v, alignment=a),
                        )
                    )
    aggregated = protocol.aggregate(evaluations)
    detrended = (
        protocol.aggregate(detrended_evaluations, ci_method=ci_method)
        if detrended_evaluations
        else []
    )
    matched_time = (
        protocol.aggregate(matched_time_evaluations, ci_method="episode")
        if matched_time_evaluations
        else []
    )
    ablations = {}
    if include_ablations:
        ablations["raw"] = _aggregate_by_detector(aggregated)
        for ablation_name, evals in ablation_evaluations.items():
            ablations[ablation_name] = _aggregate_by_detector(
                protocol.aggregate(evals, ci_method="episode")
            )
    return (
        aggregated,
        _aggregate_by_detector(detrended),
        _aggregate_by_detector(matched_time),
        ablations,
    )


def _counterfactual_post_onset_labels(length: int) -> np.ndarray:
    """Counterfactual labels for clean trajectories: no anomaly, same onset split."""
    labels = np.zeros(int(length), dtype=int)
    labels[int(length) // 3 :] = 1
    return labels


def _format_metrics(ar) -> dict[str, dict[str, Any]]:
    formatted = {}
    for k, v in ar.metric_means.items():
        ci = ar.metric_cis.get(k, (float("nan"), float("nan")))
        formatted[k] = {
            "mean": round(float(v), 4),
            "std": round(float(ar.metric_stds[k]), 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "ci_method": ar.metric_ci_methods.get(k, "episode_bootstrap"),
        }
    return formatted


def _format_ci(ci: tuple[float, float]) -> list[float]:
    return [round(float(ci[0]), 4), round(float(ci[1]), 4)]


def _collect_offline_clean_trajectories(
    q_net,
    device,
    seed_base: int = 2000,
) -> list[Trajectory]:
    return [
        collect_lunar_trajectory(
            q_net,
            device,
            n_steps=N_STEPS,
            seed=seed_base + ep,
            policy="noisy_dqn",
        )
        for ep in range(N_OOD)
    ]


def _collect_online_clean_trajectories(
    q_net,
    device,
    seed_base: int = 2000,
) -> list[Trajectory]:
    return [
        collect_online_clean_trajectory(
            q_net,
            device,
            n_steps=N_STEPS,
            seed=seed_base + ep,
        )
        for ep in range(N_OOD)
    ]


def _evaluate_null_baseline(
    detectors,
    protocol,
    clean_trajectories: list[Trajectory],
    mode: str,
    score_profiles: dict[str, ScoreTrendProfile],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate clean trajectories under real and counterfactual labels.

    clean_detection_rate is the thresholded alarm rate on truly clean data.
    null_metrics score the same clean data against a fake post-onset anomaly
    label. High null AUROC means a detector separates early-vs-late timesteps
    even when no anomaly was injected.
    """
    evaluations = []
    detrended_evaluations = []
    clean_detection_rates = {dname: [] for dname in detectors}
    detrended_detection_rates = {dname: [] for dname in detectors}
    ablation_detection_rates = {
        ablation_name: {dname: [] for dname in detectors}
        for ablation_name, spec in TREND_ABLATIONS.items()
        if spec is not None
    }

    for ep, trajectory in enumerate(clean_trajectories):
        gt = _counterfactual_post_onset_labels(trajectory.length)
        for dname, detector in detectors.items():
            raw_result = detector.detect(trajectory)
            clean_detection_rates[dname].append(raw_result.detection_rate)
            evaluations.append(
                protocol.evaluate_detection_result(
                    result=raw_result,
                    trajectory=trajectory,
                    ground_truth=gt,
                    detector_name=dname,
                    anomaly_name=f"__null_{mode}__",
                    seed=ep,
                )
            )
            detrended_result = score_profiles[dname].transform_demean(raw_result)
            detrended_detection_rates[dname].append(
                float(np.mean(detrended_result.labels))
            )
            detrended_evaluations.append(
                protocol.evaluate_detection_result(
                    result=detrended_result,
                    trajectory=trajectory,
                    ground_truth=gt,
                    detector_name=dname,
                    anomaly_name=f"__null_{mode}__",
                    seed=ep,
                )
            )
            for ablation_name, spec in TREND_ABLATIONS.items():
                if spec is None:
                    continue
                variant, alignment = spec
                transformed = score_profiles[dname].transform(
                    raw_result, variant=variant, alignment=alignment
                )
                ablation_detection_rates[ablation_name][dname].append(
                    float(np.mean(transformed.labels))
                )

    null_by_detector = {
        ar.detector_name: ar for ar in protocol.aggregate(evaluations)
    }
    detrended_null_by_detector = {
        ar.detector_name: ar
        for ar in protocol.aggregate(detrended_evaluations, ci_method="block")
    }
    baselines: dict[str, dict[str, Any]] = {}
    for dname, rates in clean_detection_rates.items():
        ar = null_by_detector[dname]
        detrended_ar = detrended_null_by_detector[dname]
        all_zero = {
            "label_protocol": "all timesteps labelled clean; reports thresholded alarm rate only",
            "raw_detection_rate": round(float(np.mean(rates)), 4),
            "detrended_detection_rate": round(
                float(np.mean(detrended_detection_rates[dname])), 4
            ),
            "ablation_detection_rates": {
                ablation_name: round(float(np.mean(rate_map[dname])), 4)
                for ablation_name, rate_map in ablation_detection_rates.items()
            },
        }
        baselines[dname] = {
            "mode": mode,
            "clean_detection_rate": round(float(np.mean(rates)), 4),
            "detrended_clean_detection_rate": round(
                float(np.mean(detrended_detection_rates[dname])), 4
            ),
            "all_zero_clean_baseline": all_zero,
            "null_label_protocol": "counterfactual post-onset labels on clean trajectories",
            "null_metrics": _format_metrics(ar),
            "detrended_null_metrics": _format_metrics(detrended_ar),
            "score_trend_profile": score_profiles[dname].summary(),
        }
    null_aggregates = {
        "raw": null_by_detector,
        "detrended": detrended_null_by_detector,
    }
    return baselines, null_aggregates


def _fit_score_trend_profiles(
    detectors,
    clean_trajectories: list[Trajectory],
    threshold_trajectories: list[Trajectory],
) -> dict[str, ScoreTrendProfile]:
    return {
        dname: ScoreTrendProfile.fit(
            detector,
            clean_trajectories,
            threshold_trajectories=threshold_trajectories,
        )
        for dname, detector in detectors.items()
    }


def _build_null_baselines(
    q_net,
    device,
    detectors,
    protocol,
) -> tuple[
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, ScoreTrendProfile]],
    dict[str, dict[str, dict[str, Any]]],
]:
    print("\n[3] NULL BASELINES")
    print("-" * 72)

    print("  Collecting clean trajectories for score-trend profiles...")
    offline_profile_clean = _collect_offline_clean_trajectories(
        q_net, device, seed_base=1000
    )
    online_profile_clean = _collect_online_clean_trajectories(
        q_net, device, seed_base=1000
    )
    print("  Collecting clean trajectories for independent residual thresholds...")
    offline_threshold_clean = _collect_offline_clean_trajectories(
        q_net, device, seed_base=1500
    )
    online_threshold_clean = _collect_online_clean_trajectories(
        q_net, device, seed_base=1500
    )

    print("  Fitting clean time-profile score corrections...")
    score_profiles = {
        MODE_OFFLINE: _fit_score_trend_profiles(
            detectors, offline_profile_clean, offline_threshold_clean
        ),
        MODE_ONLINE: _fit_score_trend_profiles(
            detectors, online_profile_clean, online_threshold_clean
        ),
    }

    print("  Collecting held-out offline/post-hoc clean trajectories...")
    offline_clean = _collect_offline_clean_trajectories(q_net, device, seed_base=2000)
    print("  Collecting held-out online/live clean trajectories...")
    online_clean = _collect_online_clean_trajectories(q_net, device, seed_base=2000)

    offline_baselines, offline_null_aggregates = _evaluate_null_baseline(
        detectors, protocol, offline_clean, MODE_OFFLINE, score_profiles[MODE_OFFLINE]
    )
    online_baselines, online_null_aggregates = _evaluate_null_baseline(
        detectors, protocol, online_clean, MODE_ONLINE, score_profiles[MODE_ONLINE]
    )
    baselines = {
        MODE_OFFLINE: offline_baselines,
        MODE_ONLINE: online_baselines,
    }
    null_aggregates = {
        MODE_OFFLINE: offline_null_aggregates,
        MODE_ONLINE: online_null_aggregates,
    }

    print("  Detector clean detection rates by execution mode:")
    for dname in detectors:
        offline_rate = baselines[MODE_OFFLINE][dname]["clean_detection_rate"]
        online_rate = baselines[MODE_ONLINE][dname]["clean_detection_rate"]
        print(f"  {dname:<28} offline={offline_rate:.3f} online={online_rate:.3f}")
    return baselines, score_profiles, null_aggregates


def _clean_rates_for_mode(
    null_baselines: dict[str, dict[str, dict[str, Any]]],
    mode: str,
) -> dict[str, float]:
    return {
        dname: float(baseline["clean_detection_rate"])
        for dname, baseline in null_baselines[mode].items()
    }


def _mean_metric(aggregated, metric_name: str) -> float:
    vals = [ar.metric_means.get(metric_name, 0.0) for ar in aggregated]
    return float(np.mean(vals)) if vals else 0.0


def _print_corrected_results(aggregated, anom_name: str) -> None:
    key_metrics = ["auroc", "auprc", "fpr_at_95tpr", "detection_delay"]
    anom_results = [ar for ar in aggregated if ar.anomaly_name == anom_name]
    anom_results.sort(key=lambda x: x.metric_means.get("auroc", 0.0), reverse=True)

    print("  Corrected metrics (clean time-profile residual)")
    header = f"  {'Detector':<28}"
    for metric_name in key_metrics:
        header += f" {metric_name:>16}"
    print(header)
    print("  " + "─" * (28 + 17 * len(key_metrics)))

    for ar in anom_results:
        row = f"  {ar.detector_name:<28}"
        for metric_name in key_metrics:
            mean = ar.metric_means.get(metric_name, 0.0)
            std = ar.metric_stds.get(metric_name, 0.0)
            row += f" {mean:>7.3f}±{std:<6.3f}"
        print(row)


def _detector_order_by_metric(severity_aggs, metric_name: str) -> list[str]:
    detector_names = sorted(
        {ar.detector_name for _, aggregated in severity_aggs for ar in aggregated}
    )

    def detector_mean(detector_name: str) -> float:
        vals = []
        for _, aggregated in severity_aggs:
            for ar in aggregated:
                if ar.detector_name == detector_name:
                    vals.append(ar.metric_means.get(metric_name, 0.0))
        return float(np.mean(vals)) if vals else 0.0

    detector_names.sort(key=detector_mean, reverse=True)
    return detector_names


def _print_metric_sweep_table(
    title: str,
    severity_aggs,
    metric_name: str,
    value_format: str,
    detector_names: list[str],
) -> None:
    severities = [severity for severity, _ in severity_aggs]
    lookup = {
        (ar.detector_name, severity_index): ar
        for severity_index, (_, aggregated) in enumerate(severity_aggs)
        for ar in aggregated
    }
    severity_headers = "".join(
        f" {'s=' + str(severity):>9}" for severity in severities
    )

    print(f"\n  {title}")
    print(f"  {'Detector':<28}{severity_headers}  {'mean':>7}")
    print("  " + "─" * (28 + 10 * len(severities) + 8))

    for detector_name in detector_names:
        row = f"  {detector_name:<28}"
        vals = []
        for severity_index in range(len(severities)):
            ar = lookup.get((detector_name, severity_index))
            value = ar.metric_means.get(metric_name, 0.0) if ar else 0.0
            vals.append(value)
            row += f" {value:{value_format}}"
        if metric_name == "detection_delay":
            row += f"  {np.mean(vals):>6.1f}"
        else:
            row += f"  {np.mean(vals):>6.3f}"
        print(row)


def _print_corrected_sweep_tables(anom_name: str, severity_aggs) -> None:
    if not severity_aggs:
        return
    detector_names = _detector_order_by_metric(severity_aggs, "auroc")
    print(f"\n  Corrected metrics for {anom_name} (clean time-profile residual)")
    _print_metric_sweep_table(
        "Corrected AUROC",
        severity_aggs,
        "auroc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table(
        "Corrected AUPRC",
        severity_aggs,
        "auprc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table(
        "Corrected Detection Delay (steps)",
        severity_aggs,
        "detection_delay",
        ">9.1f",
        detector_names,
    )
    _print_metric_sweep_table(
        "Corrected FPR @ 95% TPR",
        severity_aggs,
        "fpr_at_95tpr",
        ">9.3f",
        detector_names,
    )


def _print_matched_time_sweep_tables(anom_name: str, severity_aggs) -> None:
    if not severity_aggs:
        return
    detector_names = _detector_order_by_metric(severity_aggs, "auroc")
    print(f"\n  Matched-time metrics for {anom_name} (raw OOD vs same-time clean)")
    _print_metric_sweep_table(
        "Matched-time AUROC",
        severity_aggs,
        "auroc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table(
        "Matched-time AUPRC",
        severity_aggs,
        "auprc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table(
        "Matched-time FPR @ 95% TPR",
        severity_aggs,
        "fpr_at_95tpr",
        ">9.3f",
        detector_names,
    )


def _format_ablation_rows(ablations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not ablations:
        return {}
    detector_names = sorted(
        {detector_name for by_detector in ablations.values() for detector_name in by_detector}
    )
    rows: dict[str, Any] = {}
    for detector_name in detector_names:
        rows[detector_name] = {}
        for ablation_name, by_detector in ablations.items():
            ar = by_detector.get(detector_name)
            if ar is not None:
                rows[detector_name][ablation_name] = _format_metrics(ar)
    return rows


def _summarize_ablation_rows(sensitivity_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, dict[str, dict[str, list[float]]]] = {}
    max_alignment_delta = 0.0
    alignment_delta_values = []

    for anomaly_payload in sensitivity_rows.values():
        detector_rows = anomaly_payload.get("detectors", {})
        for detector_name, variant_rows in detector_rows.items():
            aggregate.setdefault(detector_name, {})
            for variant_name, metrics in variant_rows.items():
                aggregate[detector_name].setdefault(
                    variant_name, {"auroc": [], "auprc": []}
                )
                for metric_name in ("auroc", "auprc"):
                    if metric_name in metrics:
                        aggregate[detector_name][variant_name][metric_name].append(
                            float(metrics[metric_name]["mean"])
                        )
            abs_metrics = variant_rows.get("demean_absolute", {})
            frac_metrics = variant_rows.get("demean_fractional", {})
            if "auroc" in abs_metrics and "auroc" in frac_metrics:
                delta = abs(
                    float(abs_metrics["auroc"]["mean"])
                    - float(frac_metrics["auroc"]["mean"])
                )
                max_alignment_delta = max(max_alignment_delta, delta)
                alignment_delta_values.append(delta)

    aggregate_by_detector = {}
    for detector_name, variant_rows in aggregate.items():
        aggregate_by_detector[detector_name] = {}
        for variant_name, metric_values in variant_rows.items():
            aggregate_by_detector[detector_name][variant_name] = {
                metric_name: round(float(np.mean(values)), 4) if values else 0.0
                for metric_name, values in metric_values.items()
            }

    return {
        "protocol": {
            "raw": "uncorrected detector scores",
            "demean_absolute": "primary correction: score[t] - clean_mean_score[t]",
            "zscore_absolute": "(score[t] - clean_mean_score[t]) / clean_std_score[t]",
            "robust_zscore_absolute": "(score[t] - clean_median_score[t]) / clean_MAD_score[t]",
            "demean_fractional": "demean correction with clean profile sampled by fractional episode position",
        },
        "by_anomaly": sensitivity_rows,
        "aggregate_by_detector": aggregate_by_detector,
        "length_alignment": {
            "max_abs_auroc_delta": round(float(max_alignment_delta), 4),
            "mean_abs_auroc_delta": round(float(np.mean(alignment_delta_values)), 4)
            if alignment_delta_values
            else 0.0,
            "interpretation": "absolute and fractional alignment should coincide when all trajectories have the fixed configured horizon",
        },
    }


def _clamp_01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _paired_ci_payload(
    protocol,
    ar,
    null_ar,
    metric_name: str,
    adjusted: bool = False,
) -> dict[str, Any]:
    if protocol is None or null_ar is None:
        return {}
    ci = protocol.paired_difference_ci(ar, null_ar, metric_name, adjusted=adjusted)
    return {"ci95": _format_ci(ci), "ci_method": "paired_episode_bootstrap"}


def _derived_metrics(
    ar,
    null_baseline: dict[str, Any],
    protocol=None,
    null_ar=None,
) -> dict[str, dict[str, Any]]:
    derived: dict[str, dict[str, Any]] = {}
    null_metrics = null_baseline.get("null_metrics", {})

    for metric_name in ("auroc", "temporal_auroc"):
        if metric_name not in ar.metric_means or metric_name not in null_metrics:
            continue
        raw = float(ar.metric_means[metric_name])
        null_mean = float(null_metrics[metric_name]["mean"])
        derived[f"{metric_name}_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": "raw_metric - counterfactual_clean_null_metric",
            **_paired_ci_payload(protocol, ar, null_ar, metric_name),
        }
        derived[f"{metric_name}_null_adjusted"] = {
            "mean": round(_clamp_01(raw - null_mean + 0.5), 4),
            "null_mean": round(null_mean, 4),
            "definition": "clip(raw_metric - null_metric + 0.5, 0, 1)",
            **_paired_ci_payload(protocol, ar, null_ar, metric_name, adjusted=True),
        }

    if "auprc" in ar.metric_means and "auprc" in null_metrics:
        raw = float(ar.metric_means["auprc"])
        null_mean = float(null_metrics["auprc"]["mean"])
        derived["auprc_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": "raw_auprc - counterfactual_clean_null_auprc",
            **_paired_ci_payload(protocol, ar, null_ar, "auprc"),
        }

    return derived


def _derived_metrics_from_result(
    ar,
    null_ar,
    definition_prefix: str,
    protocol=None,
) -> dict[str, dict[str, Any]]:
    derived: dict[str, dict[str, Any]] = {}
    if null_ar is None:
        return derived
    for metric_name in ("auroc", "temporal_auroc"):
        if metric_name not in ar.metric_means or metric_name not in null_ar.metric_means:
            continue
        raw = float(ar.metric_means[metric_name])
        null_mean = float(null_ar.metric_means[metric_name])
        derived[f"{metric_name}_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": f"{definition_prefix} metric - counterfactual clean null metric",
            **_paired_ci_payload(protocol, ar, null_ar, metric_name),
        }
        derived[f"{metric_name}_null_adjusted"] = {
            "mean": round(_clamp_01(raw - null_mean + 0.5), 4),
            "null_mean": round(null_mean, 4),
            "definition": f"clip({definition_prefix} metric - null metric + 0.5, 0, 1)",
            **_paired_ci_payload(protocol, ar, null_ar, metric_name, adjusted=True),
        }

    if "auprc" in ar.metric_means and "auprc" in null_ar.metric_means:
        raw = float(ar.metric_means["auprc"])
        null_mean = float(null_ar.metric_means["auprc"])
        derived["auprc_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": f"{definition_prefix} auprc - counterfactual clean null auprc",
            **_paired_ci_payload(protocol, ar, null_ar, "auprc"),
        }
    return derived


def _derived_metrics_from_blocks(
    metrics: dict[str, dict[str, float]],
    null_metrics: dict[str, dict[str, float]],
    definition_prefix: str,
) -> dict[str, dict[str, Any]]:
    derived: dict[str, dict[str, Any]] = {}
    for metric_name in ("auroc", "temporal_auroc"):
        if metric_name not in metrics or metric_name not in null_metrics:
            continue
        raw = float(metrics[metric_name]["mean"])
        null_mean = float(null_metrics[metric_name]["mean"])
        derived[f"{metric_name}_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": f"{definition_prefix} metric - counterfactual clean null metric",
        }
        derived[f"{metric_name}_null_adjusted"] = {
            "mean": round(_clamp_01(raw - null_mean + 0.5), 4),
            "null_mean": round(null_mean, 4),
            "definition": f"clip({definition_prefix} metric - null metric + 0.5, 0, 1)",
        }

    if "auprc" in metrics and "auprc" in null_metrics:
        raw = float(metrics["auprc"]["mean"])
        null_mean = float(null_metrics["auprc"]["mean"])
        derived["auprc_lift_over_null"] = {
            "mean": round(raw - null_mean, 4),
            "null_mean": round(null_mean, 4),
            "definition": f"{definition_prefix} auprc - counterfactual clean null auprc",
        }
    return derived


def _result_row(
    ar,
    mode: str,
    null_baselines: dict[str, dict[str, dict[str, Any]]],
    detrended_by_key: dict[tuple[str, str], Any],
    matched_time_by_key: dict[tuple[str, str], Any],
    null_aggregates: dict[str, dict[str, dict[str, Any]]],
    protocol,
    sensitivity_rows: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    null_baseline = null_baselines[mode][ar.detector_name]
    null_ar = null_aggregates[mode]["raw"][ar.detector_name]
    row = {
        "detector": ar.detector_name,
        "anomaly": ar.anomaly_name,
        "execution_mode": mode,
        "execution_protocol": EXECUTION_PROTOCOLS[mode]["kind"],
        "metrics": _format_metrics(ar),
        "derived_metrics": _derived_metrics(ar, null_baseline, protocol, null_ar),
        "null_baseline": null_baseline,
    }
    detrended_ar = detrended_by_key.get((ar.detector_name, ar.anomaly_name))
    if detrended_ar is not None:
        detrended_null_ar = null_aggregates[mode]["detrended"][ar.detector_name]
        detrended_metrics = _format_metrics(detrended_ar)
        row["detrended_metrics"] = detrended_metrics
        row["detrended_derived_metrics"] = _derived_metrics_from_result(
            detrended_ar,
            detrended_null_ar,
            "detrended",
            protocol,
        )
    matched_time_ar = matched_time_by_key.get((ar.detector_name, ar.anomaly_name))
    if matched_time_ar is not None:
        row["matched_time_metrics"] = _format_metrics(matched_time_ar)
    if sensitivity_rows is not None:
        row["score_trend_sensitivity"] = sensitivity_rows.get(
            ar.anomaly_name, {}
        ).get("detectors", {}).get(ar.detector_name, {})
    return row


def _evaluate_offline_posthoc(
    q_net,
    device,
    detectors,
    protocol,
    anom_name: str,
    params: dict[str, Any],
    severity: float,
    score_profiles: dict[str, ScoreTrendProfile],
    ci_method: str = "episode",
    include_ablations: bool = False,
):
    injector = Registry.create("anomaly", anom_name, severity=severity, **params)

    clean_trajectories = []
    trajectories = []
    labels = []
    for ep in range(N_OOD):
        clean = collect_lunar_trajectory(
            q_net,
            device,
            n_steps=N_STEPS,
            seed=2000 + ep,
            policy="noisy_dqn",
        )
        corrupted, gt = injector.inject(clean, onset_step=N_STEPS // 3)
        clean_trajectories.append(clean)
        trajectories.append(corrupted)
        labels.append(gt)

    return _evaluate_trajectory_set(
        detectors,
        protocol,
        trajectories,
        labels,
        anom_name,
        score_profiles,
        matched_clean_trajectories=clean_trajectories,
        ci_method=ci_method,
        include_ablations=include_ablations,
    )


def _evaluate_online_required(
    q_net,
    device,
    detectors,
    protocol,
    anom_name: str,
    params: dict[str, Any],
    severity: float,
    score_profiles: dict[str, ScoreTrendProfile],
    ci_method: str = "episode",
    include_ablations: bool = False,
    return_effect_summary: bool = False,
):
    trajectories = []
    clean_trajectories = []
    labels = []
    for ep in range(N_OOD):
        seed = 2000 + ep
        trajectory, gt = collect_online_required_trajectory(
            q_net=q_net,
            device=device,
            anom_name=anom_name,
            params=params,
            severity=severity,
            n_steps=N_STEPS,
            seed=seed,
        )
        clean_trajectory = collect_online_clean_trajectory(
            q_net,
            device,
            n_steps=N_STEPS,
            seed=seed,
        )
        trajectories.append(trajectory)
        clean_trajectories.append(clean_trajectory)
        labels.append(gt)
    evaluated = _evaluate_trajectory_set(
        detectors,
        protocol,
        trajectories,
        labels,
        anom_name,
        score_profiles,
        matched_clean_trajectories=clean_trajectories,
        ci_method=ci_method,
        include_ablations=include_ablations,
    )
    if return_effect_summary:
        return (*evaluated, _execution_effect_summary(trajectories, labels))
    return evaluated


def _execution_effect_summary(
    trajectories: list[Trajectory],
    labels: list[np.ndarray],
) -> dict[str, Any]:
    """Summarise online intervention effects from stored trajectory metadata."""
    mismatch_rates = []
    post_mismatch_rates = []
    pre_mismatch_rates = []
    mean_abs_scale_delta = []
    post_mean_abs_scale_delta = []

    for trajectory, gt in zip(trajectories, labels):
        info = trajectory.info or {}
        commanded = np.asarray(
            info.get("commanded_actions", trajectory.actions), dtype=float
        )
        executed_raw = info.get("executed_actions")
        if executed_raw is not None:
            executed = np.asarray(executed_raw, dtype=float)
            if commanded.ndim == 1:
                commanded = commanded.reshape(-1, 1)
            if executed.ndim == 1:
                executed = executed.reshape(-1, 1)
            mismatch = np.linalg.norm(commanded - executed, axis=1) > 1e-6
            post = np.asarray(gt, dtype=bool)
            pre = ~post
            mismatch_rates.append(float(np.mean(mismatch)))
            if np.any(post):
                post_mismatch_rates.append(float(np.mean(mismatch[post])))
            if np.any(pre):
                pre_mismatch_rates.append(float(np.mean(mismatch[pre])))

        scales_raw = info.get("dynamics_scales")
        if scales_raw is not None:
            scales = np.asarray(scales_raw, dtype=float).reshape(-1)
            scale_delta = np.abs(scales - 1.0)
            post = np.asarray(gt, dtype=bool)
            mean_abs_scale_delta.append(float(np.mean(scale_delta)))
            if np.any(post):
                post_mean_abs_scale_delta.append(float(np.mean(scale_delta[post])))

    return {
        "mean_action_mismatch_rate": round(float(np.mean(mismatch_rates)), 4)
        if mismatch_rates
        else 0.0,
        "mean_pre_onset_action_mismatch_rate": round(
            float(np.mean(pre_mismatch_rates)), 4
        )
        if pre_mismatch_rates
        else 0.0,
        "mean_post_onset_action_mismatch_rate": round(
            float(np.mean(post_mismatch_rates)), 4
        )
        if post_mismatch_rates
        else 0.0,
        "mean_abs_dynamics_scale_delta": round(
            float(np.mean(mean_abs_scale_delta)), 4
        )
        if mean_abs_scale_delta
        else 0.0,
        "mean_post_onset_abs_dynamics_scale_delta": round(
            float(np.mean(post_mean_abs_scale_delta)), 4
        )
        if post_mean_abs_scale_delta
        else 0.0,
    }


def _metric_fingerprint(entry: dict[str, Any]) -> tuple[tuple[str, str, str, float], ...]:
    parts = []
    for section in ("detectors", "detrended_metrics", "matched_time_metrics"):
        for detector_name, metrics in sorted(entry.get(section, {}).items()):
            for metric_name, payload in sorted(metrics.items()):
                if isinstance(payload, dict) and "mean" in payload:
                    parts.append(
                        (
                            section,
                            detector_name,
                            metric_name,
                            round(float(payload["mean"]), 10),
                        )
                    )
    return tuple(parts)


def _expected_degenerate_sweep_reason(
    anomaly_name: str, detector_names: set[str]
) -> str | None:
    """Return a reason when a severity sweep can legitimately be identical."""
    return None


def _validate_metric_block(
    anomaly_name: str,
    severity: float,
    detector_name: str,
    metrics: dict[str, Any],
) -> None:
    bounded = {
        "auroc",
        "auprc",
        "fpr_at_95tpr",
        "f1_score",
        "temporal_auroc",
        "segment_precision",
        "segment_recall",
    }
    for metric_name, payload in metrics.items():
        if not isinstance(payload, dict) or "mean" not in payload:
            continue
        value = float(payload["mean"])
        if not np.isfinite(value):
            raise ValueError(
                f"Non-finite metric for {anomaly_name} severity={severity}: "
                f"{detector_name}.{metric_name}={value}"
            )
        if metric_name in bounded and not (0.0 <= value <= 1.0):
            raise ValueError(
                f"Out-of-range metric for {anomaly_name} severity={severity}: "
                f"{detector_name}.{metric_name}={value}"
            )
        if metric_name == "detection_delay" and not (0.0 <= value <= N_STEPS):
            raise ValueError(
                f"Out-of-range detection delay for {anomaly_name} severity={severity}: "
                f"{detector_name}.{metric_name}={value}"
            )


def _validate_sweep_output(
    sweep_results: dict[str, list[dict[str, Any]]],
    detector_names: list[str],
    total_conditions: int,
) -> None:
    observed_conditions = sum(len(entries) for entries in sweep_results.values())
    if observed_conditions != total_conditions:
        raise ValueError(
            f"Sweep condition count mismatch: expected {total_conditions}, "
            f"observed {observed_conditions}"
        )

    expected_detectors = set(detector_names)
    for anomaly_name, entries in sweep_results.items():
        if not entries:
            raise ValueError(f"No sweep entries were produced for {anomaly_name}")

        fingerprints = []
        for entry in entries:
            severity = float(entry["severity"])
            detectors = set(entry.get("detectors", {}))
            detrended_detectors = set(entry.get("detrended_metrics", {}))
            matched_time_detectors = set(entry.get("matched_time_metrics", {}))
            if detectors != expected_detectors:
                raise ValueError(
                    f"Detector set mismatch for {anomaly_name} severity={severity}: "
                    f"{sorted(detectors)} != {sorted(expected_detectors)}"
                )
            if detrended_detectors != expected_detectors:
                raise ValueError(
                    f"Detrended detector set mismatch for {anomaly_name} "
                    f"severity={severity}: {sorted(detrended_detectors)}"
                )
            if matched_time_detectors != expected_detectors:
                raise ValueError(
                    f"Matched-time detector set mismatch for {anomaly_name} "
                    f"severity={severity}: {sorted(matched_time_detectors)}"
                )

            for section in ("detectors", "detrended_metrics", "matched_time_metrics"):
                for detector_name, metrics in entry[section].items():
                    _validate_metric_block(
                        anomaly_name, severity, detector_name, metrics
                    )

            effect = entry.get("online_intervention_effect", {})
            if anomaly_name == "stuck_actuator" and severity > 0:
                if effect.get("mean_post_onset_action_mismatch_rate", 0.0) <= 0.0:
                    raise ValueError(
                        "stuck_actuator produced no post-onset action mismatch "
                        f"at severity={severity}"
                    )
            fingerprints.append(_metric_fingerprint(entry))

        if len(entries) > 1 and len(set(fingerprints)) == 1:
            reason = _expected_degenerate_sweep_reason(anomaly_name, expected_detectors)
            if reason is None:
                raise ValueError(
                    f"All severity rows are numerically identical for {anomaly_name}; "
                    "the sweep is degenerate."
                )
            print(
                f"  WARNING: all severity rows are numerically identical for "
                f"{anomaly_name}; {reason}."
            )


def _format_results_with_mode(
    mode_by_anomaly: dict[str, str],
    aggregated,
    null_baselines: dict[str, dict[str, dict[str, Any]]],
    detrended_by_key: dict[tuple[str, str], Any],
    matched_time_by_key: dict[tuple[str, str], Any],
    null_aggregates: dict[str, dict[str, dict[str, Any]]],
    protocol,
    sensitivity_rows: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    return [
        _result_row(
            ar,
            mode_by_anomaly[ar.anomaly_name],
            null_baselines,
            detrended_by_key,
            matched_time_by_key,
            null_aggregates,
            protocol,
            sensitivity_rows,
        )
        for ar in aggregated
    ]


def _write_run_meta(
    run_dir: Path,
    mode: str,
    wall_time: float,
    offline_anomalies: list[str],
    online_anomalies: list[str],
    detector_names: list[str],
) -> None:
    provenance = _run_provenance()
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "wall_time_seconds": round(wall_time, 1),
        "environment": "LunarLander-v3",
        "runner": "lunar_lander",
        "git_hash": provenance["git_hash"],
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "device": str(_get_device()),
        "provenance": provenance,
        "execution_protocols": EXECUTION_PROTOCOLS,
        "config": {
            "n_id_trajectories": N_ID,
            "n_ood_episodes": N_OOD,
            "n_steps": N_STEPS,
            "detectors": detector_names,
            "metrics": METRIC_NAMES,
            "offline_anomalies": offline_anomalies,
            "online_anomalies": online_anomalies,
            "anomaly_severity_sweep": ANOMALY_SEVERITY_SWEEP,
            "null_baseline_modes": [MODE_OFFLINE, MODE_ONLINE],
            "null_label_onset_step": N_STEPS // 3,
            "score_trend_correction": {
                "definition": "subtract the same-detector clean mean score at each timestep before metric computation",
                "threshold": "95th percentile of clean residual scores from an independent seed_base=1500 split in the same execution mode",
                "primary_variant": "demean_absolute",
                "sensitivity_variants": list(TREND_ABLATIONS.keys()),
            },
            "matched_time_evaluation": {
                "definition": "compare raw anomalous post-onset detector scores against raw clean detector scores from the same timestep indices",
                "positive_class": "anomalous trajectory timesteps where the anomaly ground truth is positive",
                "negative_class": "matched clean trajectory scores at those same timestep indices",
                "metrics": sorted(MATCHED_TIME_METRICS),
            },
            "derived_metric_definitions": {
                "auroc_lift_over_null": "raw AUROC minus clean counterfactual-null AUROC for the same execution mode and detector",
                "auroc_null_adjusted": "clip(raw AUROC - null AUROC + 0.5, 0, 1)",
                "temporal_auroc_lift_over_null": "raw temporal AUROC minus clean counterfactual-null temporal AUROC",
                "temporal_auroc_null_adjusted": "clip(raw temporal AUROC - null temporal AUROC + 0.5, 0, 1)",
                "auprc_lift_over_null": "raw AUPRC minus clean counterfactual-null AUPRC",
                "detrended_*_lift_over_null": "detrended metric minus clean counterfactual-null detrended metric",
            },
        },
    }
    _write_yaml(meta, run_dir / "run_meta.yaml")


def run_quick():
    started = time.time()
    run_dir = _make_run_dir("lunarlander_hybrid_quick")
    print(f"  Output directory: {run_dir}")

    device = _get_device()
    q_net = _load_policy(device)
    id_trajectories = _collect_id_data(q_net, device)
    detectors = _fit_detectors(id_trajectories)
    protocol = _create_protocol()
    null_baselines, score_profiles, null_aggregates = _build_null_baselines(
        q_net, device, detectors, protocol
    )

    offline_configs, online_configs = _split_single_configs()
    mode_by_anomaly = {
        **{name: MODE_OFFLINE for name, _ in offline_configs},
        **{name: MODE_ONLINE for name, _ in online_configs},
    }

    all_aggregated = []
    all_detrended = {}
    all_matched_time = {}
    sensitivity_rows = {}
    print("\n[4] OFFLINE POST-HOC EVALUATION")
    print("-" * 72)
    for anom_name, params in offline_configs:
        severity = float(params["severity"])
        injector_params = {k: v for k, v in params.items() if k != "severity"}
        agg, detrended, matched_time, ablations = _evaluate_offline_posthoc(
            q_net,
            device,
            detectors,
            protocol,
            anom_name,
            injector_params,
            severity,
            score_profiles[MODE_OFFLINE],
            ci_method="block",
            include_ablations=True,
        )
        all_aggregated.extend(agg)
        all_detrended.update(_aggregate_by_detector_anomaly(detrended.values()))
        all_matched_time.update(
            _aggregate_by_detector_anomaly(matched_time.values())
        )
        sensitivity_rows[anom_name] = {
            "severity": float(severity),
            "execution_mode": MODE_OFFLINE,
            "detectors": _format_ablation_rows(ablations),
        }
        print(f"\n  ── {anom_name} offline (severity={severity}) ──")
        print("  Raw metrics")
        _print_results(
            agg, _clean_rates_for_mode(null_baselines, MODE_OFFLINE), anom_name
        )
        _print_corrected_results(detrended.values(), anom_name)

    print("\n[5] ONLINE LIVE EVALUATION")
    print("-" * 72)
    for anom_name, params in online_configs:
        severity = float(params["severity"])
        injector_params = {k: v for k, v in params.items() if k != "severity"}
        agg, detrended, matched_time, ablations = _evaluate_online_required(
            q_net,
            device,
            detectors,
            protocol,
            anom_name,
            injector_params,
            severity,
            score_profiles[MODE_ONLINE],
            ci_method="block",
            include_ablations=True,
        )
        all_aggregated.extend(agg)
        all_detrended.update(_aggregate_by_detector_anomaly(detrended.values()))
        all_matched_time.update(
            _aggregate_by_detector_anomaly(matched_time.values())
        )
        sensitivity_rows[anom_name] = {
            "severity": float(severity),
            "execution_mode": MODE_ONLINE,
            "detectors": _format_ablation_rows(ablations),
        }
        print(f"\n  ── {anom_name} online (severity={severity}) ──")
        print("  Raw metrics")
        _print_results(
            agg, _clean_rates_for_mode(null_baselines, MODE_ONLINE), anom_name
        )
        _print_corrected_results(detrended.values(), anom_name)

    output = {
        "framework": "ood-rl-bench",
        "version": FRAMEWORK_VERSION,
        "environment": "LunarLander-v3",
        "runner": "lunar_lander",
        "policy": "mlp_noisy_dqn (noise=0.05, flat 8D state)",
        "provenance": _run_provenance(),
        "execution_protocols": EXECUTION_PROTOCOLS,
        "n_id_trajectories": N_ID,
        "n_ood_episodes": N_OOD,
        "n_steps": N_STEPS,
        "n_detectors": len(detectors),
        "offline_anomalies": [name for name, _ in offline_configs],
        "online_anomalies": [name for name, _ in online_configs],
        "null_baseline_protocol": {
            "clean_detection_rate": "thresholded detector alarm rate on clean trajectories from the same execution mode",
            "all_zero_clean_baseline": "all timesteps labelled clean; reports thresholded clean alarm rates as the false-positive baseline",
            "null_metrics": "metrics on clean trajectories using counterfactual labels with onset at n_steps//3",
            "detrended_null_metrics": "same null evaluation after subtracting each detector's same-mode clean time-profile score",
            "derived_metrics": "lift/adjustment fields are for sensitivity analysis; raw metrics remain unchanged",
            "detrended_derived_metrics": "lift/adjustment fields computed from detrended_metrics and detrended_null_metrics",
            "derived_metric_ci": "lift and adjusted fields use paired episode bootstrap over matched null/OOD seeds",
        },
        "score_trend_correction_protocol": {
            "definition": "detrended_metrics subtract each detector's mean clean score at each timestep before metric computation",
            "threshold": "detrended labels use the 95th percentile of clean same-mode residual scores from an independent seed_base=1500 threshold split",
            "primary_variant": "demean_absolute",
            "sensitivity_variants": list(TREND_ABLATIONS.keys()),
        },
        "matched_time_protocol": {
            "definition": "matched_time_metrics compare raw anomalous post-onset scores against raw clean scores from the same timestep indices",
            "positive_class": "anomalous trajectory timesteps where the anomaly ground truth is positive",
            "negative_class": "same-timestep clean trajectory scores from the same execution mode and seed",
            "metrics": sorted(MATCHED_TIME_METRICS),
            "ci_method": "episode bootstrap over matched clean/anomaly episodes",
        },
        "score_trend_sensitivity": _summarize_ablation_rows(sensitivity_rows),
        "null_baselines": null_baselines,
        "results": _format_results_with_mode(
            mode_by_anomaly,
            all_aggregated,
            null_baselines,
            all_detrended,
            all_matched_time,
            null_aggregates,
            protocol,
            sensitivity_rows,
        ),
    }
    _write_yaml(output, run_dir / "results.yaml")
    _write_run_meta(
        run_dir,
        "quick",
        time.time() - started,
        output["offline_anomalies"],
        output["online_anomalies"],
        list(detectors),
    )
    _symlink_latest_hybrid(run_dir)
    return output


def run_sweep():
    started = time.time()
    run_dir = _make_run_dir("lunarlander_hybrid_sweep")
    print(f"  Output directory: {run_dir}")

    device = _get_device()
    q_net = _load_policy(device)
    id_trajectories = _collect_id_data(q_net, device)
    detectors = _fit_detectors(id_trajectories)
    protocol = _create_protocol()
    null_baselines, score_profiles, null_aggregates = _build_null_baselines(
        q_net, device, detectors, protocol
    )

    offline_cfg, online_cfg = _split_sweep_configs()
    mode_by_anomaly = {
        **{name: MODE_OFFLINE for name in offline_cfg},
        **{name: MODE_ONLINE for name in online_cfg},
    }
    all_cfg = {**offline_cfg, **online_cfg}
    original_severities = {
        name: float(params["severity"])
        for name, params in ANOMALY_CONFIGS_SINGLE
    }
    total_conditions = sum(len(cfg["severities"]) for cfg in all_cfg.values())
    completed = 0
    sweep_results: dict[str, list[dict[str, Any]]] = {}
    sensitivity_rows: dict[str, dict[str, Any]] = {}

    print(f"\n[4] HYBRID SEVERITY SWEEP ({total_conditions} conditions)")
    print("-" * 72)
    for anom_name, cfg in all_cfg.items():
        sweep_results[anom_name] = []
        severity_aggs = []
        corrected_severity_aggs = []
        matched_time_severity_aggs = []
        execution_mode = mode_by_anomaly[anom_name]

        target_severity = original_severities.get(
            anom_name, cfg["severities"][len(cfg["severities"]) // 2]
        )
        headline_severity = min(
            cfg["severities"], key=lambda s: abs(float(s) - float(target_severity))
        )

        for severity in cfg["severities"]:
            completed += 1
            params = dict(cfg["extra_params"])
            is_headline_condition = float(severity) == float(headline_severity)
            ci_method = "block" if is_headline_condition else "episode"
            effect_summary = {}
            if execution_mode == MODE_OFFLINE:
                agg, detrended, matched_time, ablations = _evaluate_offline_posthoc(
                    q_net,
                    device,
                    detectors,
                    protocol,
                    anom_name,
                    params,
                    float(severity),
                    score_profiles[MODE_OFFLINE],
                    ci_method=ci_method,
                    include_ablations=is_headline_condition,
                )
            else:
                (
                    agg,
                    detrended,
                    matched_time,
                    ablations,
                    effect_summary,
                ) = _evaluate_online_required(
                    q_net,
                    device,
                    detectors,
                    protocol,
                    anom_name,
                    params,
                    float(severity),
                    score_profiles[MODE_ONLINE],
                    ci_method=ci_method,
                    include_ablations=is_headline_condition,
                    return_effect_summary=True,
                )

            severity_aggs.append((severity, agg))
            corrected_severity_aggs.append((severity, list(detrended.values())))
            matched_time_severity_aggs.append((severity, list(matched_time.values())))
            if is_headline_condition:
                sensitivity_rows[anom_name] = {
                    "severity": float(severity),
                    "execution_mode": execution_mode,
                    "detectors": _format_ablation_rows(ablations),
                }
            sweep_results[anom_name].append(
                {
                    "severity": severity,
                    "execution_mode": execution_mode,
                    "execution_protocol": EXECUTION_PROTOCOLS[execution_mode]["kind"],
                    "online_intervention_effect": effect_summary,
                    "detectors": {
                        ar.detector_name: _format_metrics(ar)
                        for ar in agg
                    },
                    "derived_metrics": {
                        ar.detector_name: _derived_metrics(
                            ar,
                            null_baselines[execution_mode][ar.detector_name],
                            protocol,
                            null_aggregates[execution_mode]["raw"][ar.detector_name],
                        )
                        for ar in agg
                    },
                    "detrended_metrics": {
                        detector_name: _format_metrics(ar)
                        for detector_name, ar in detrended.items()
                    },
                    "detrended_derived_metrics": {
                        detector_name: _derived_metrics_from_result(
                            ar,
                            null_aggregates[execution_mode]["detrended"][
                                detector_name
                            ],
                            "detrended",
                            protocol,
                        )
                        for detector_name, ar in detrended.items()
                    },
                    "matched_time_metrics": {
                        detector_name: _format_metrics(ar)
                        for detector_name, ar in matched_time.items()
                    },
                }
            )
            mean_auroc = _mean_metric(agg, "auroc")
            mean_corrected_auroc = _mean_metric(detrended.values(), "auroc")
            mean_matched_time_auroc = _mean_metric(matched_time.values(), "auroc")
            print(
                f"  [{completed}/{total_conditions}] {anom_name} "
                f"{execution_mode} sev={severity:.2f} "
                f"mean_auroc={mean_auroc:.3f} "
                f"corrected_mean_auroc={mean_corrected_auroc:.3f} "
                f"matched_time_mean_auroc={mean_matched_time_auroc:.3f}"
            )

        print(f"\n  ══ {anom_name} ({execution_mode}) ══")
        print("  Raw metrics")
        _print_sweep_tables(
            anom_name,
            severity_aggs,
            _clean_rates_for_mode(null_baselines, execution_mode),
        )
        _print_corrected_sweep_tables(anom_name, corrected_severity_aggs)
        _print_matched_time_sweep_tables(anom_name, matched_time_severity_aggs)
        print()

    compat_rows = []
    for anom_name, entries in sweep_results.items():
        target = original_severities.get(anom_name, 0.5)
        closest = min(entries, key=lambda e: abs(float(e["severity"]) - target))
        for detector_name, metrics in closest["detectors"].items():
            execution_mode = closest["execution_mode"]
            compat_rows.append(
                {
                    "detector": detector_name,
                    "anomaly": anom_name,
                    "execution_mode": execution_mode,
                    "execution_protocol": EXECUTION_PROTOCOLS[execution_mode]["kind"],
                    "metrics": metrics,
                    "derived_metrics": closest["derived_metrics"][detector_name],
                    "detrended_metrics": closest["detrended_metrics"][detector_name],
                    "detrended_derived_metrics": closest["detrended_derived_metrics"][
                        detector_name
                    ],
                    "matched_time_metrics": closest["matched_time_metrics"][
                        detector_name
                    ],
                    "score_trend_sensitivity": sensitivity_rows.get(
                        anom_name, {}
                    ).get("detectors", {}).get(detector_name, {}),
                    "null_baseline": null_baselines[execution_mode][detector_name],
                }
            )

    _validate_sweep_output(sweep_results, list(detectors), total_conditions)

    output = {
        "framework": "ood-rl-bench",
        "version": FRAMEWORK_VERSION,
        "environment": "LunarLander-v3",
        "runner": "lunar_lander",
        "policy": "mlp_noisy_dqn (noise=0.05, flat 8D state)",
        "provenance": _run_provenance(),
        "execution_protocols": EXECUTION_PROTOCOLS,
        "n_id_trajectories": N_ID,
        "n_ood_episodes": N_OOD,
        "n_steps": N_STEPS,
        "n_detectors": len(detectors),
        "offline_anomalies": list(offline_cfg.keys()),
        "online_anomalies": list(online_cfg.keys()),
        "total_conditions": total_conditions,
        "null_baseline_protocol": {
            "clean_detection_rate": "thresholded detector alarm rate on clean trajectories from the same execution mode",
            "all_zero_clean_baseline": "all timesteps labelled clean; reports thresholded clean alarm rates as the false-positive baseline",
            "null_metrics": "metrics on clean trajectories using counterfactual labels with onset at n_steps//3",
            "detrended_null_metrics": "same null evaluation after subtracting each detector's same-mode clean time-profile score",
            "derived_metrics": "lift/adjustment fields are for sensitivity analysis; raw metrics remain unchanged",
            "detrended_derived_metrics": "lift/adjustment fields computed from detrended_metrics and detrended_null_metrics",
            "derived_metric_ci": "lift and adjusted fields use paired episode bootstrap over matched null/OOD seeds",
        },
        "score_trend_correction_protocol": {
            "definition": "detrended_metrics subtract each detector's mean clean score at each timestep before metric computation",
            "threshold": "detrended labels use the 95th percentile of clean same-mode residual scores from an independent seed_base=1500 threshold split",
            "primary_variant": "demean_absolute",
            "sensitivity_variants": list(TREND_ABLATIONS.keys()),
            "headline_ci_method": "moving-block bootstrap for AUROC/AUPRC/FPR@95 on headline severity rows; episode bootstrap otherwise",
        },
        "matched_time_protocol": {
            "definition": "matched_time_metrics compare raw anomalous post-onset scores against raw clean scores from the same timestep indices",
            "positive_class": "anomalous trajectory timesteps where the anomaly ground truth is positive",
            "negative_class": "same-timestep clean trajectory scores from the same execution mode and seed",
            "metrics": sorted(MATCHED_TIME_METRICS),
            "ci_method": "episode bootstrap over matched clean/anomaly episodes",
        },
        "score_trend_sensitivity": _summarize_ablation_rows(sensitivity_rows),
        "null_baselines": null_baselines,
        "sweep": sweep_results,
    }
    _write_yaml(output, run_dir / "sweep_results.yaml")
    _write_yaml({**output, "results": compat_rows}, run_dir / "results.yaml")
    _write_run_meta(
        run_dir,
        "sweep",
        time.time() - started,
        output["offline_anomalies"],
        output["online_anomalies"],
        list(detectors),
    )
    _symlink_latest_hybrid(run_dir)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run LunarLander with offline observation/log anomalies and online action/dynamics anomalies."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one configured severity per anomaly instead of the full severity sweep.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("  OOD-RL-Bench — LunarLander Hybrid Offline/Online Runner")
    print("=" * 72)
    if args.quick:
        run_quick()
    else:
        run_sweep()
    print("\nHybrid LunarLander benchmark complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
