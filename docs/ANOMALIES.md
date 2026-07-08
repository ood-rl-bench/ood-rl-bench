# Anomaly Types in OOD-RL-Bench

This document describes each anomaly injector used in the benchmark. All anomalies are activated at the **onset step** (step 166, i.e., one-third of the 500-step trajectory). Before onset, the trajectory is clean in-distribution data. After onset, the corruption is active. Ground-truth labels are set to 1 from onset for most injectors; `observation_delay` starts labels at `onset + delay` because the first delayed observations still come from the clean pre-onset window.

Each anomaly has a **severity** parameter in [0, 1] that controls the intensity of the corruption. In sweep mode, each anomaly is tested at 5 severity levels to produce detection curves. The single-severity defaults (used in `--quick` mode) are listed below.

---

## State Anomalies

These corrupt the observed state vector directly. The underlying environment dynamics are unchanged — only what the agent (and detector) *sees* is modified.

### 1. Gaussian State Noise (`gaussian_state_noise`)

**Default severity:** 0.5 | **Sweep:** 0.10, 0.25, 0.50, 0.75, 1.00

Adds i.i.d. Gaussian noise to each state feature at every timestep after onset. The noise standard deviation is proportional to the per-feature standard deviation of the clean trajectory, scaled by the severity parameter.

**What it simulates:** Sensor noise or degradation — e.g., noisy position/velocity readings from the lander's IMU.

**Formula:** `corrupted_state[t] = state[t] + N(0, severity × std_per_feature)`

**Why it matters:** This is the simplest and most common OOD scenario. Detectors that model the state distribution (Mahalanobis, KDE) should detect the inflated variance. Detectors that track temporal dynamics (CUSUM, Lyapunov) may be less sensitive since the noise is i.i.d. and doesn't change the underlying transition structure.

---

### 2. State Feature Dropout (`state_feature_dropout`)

**Default severity:** 0.6 | **Sweep:** 0.10, 0.30, 0.50, 0.70, 0.90

Randomly zeros out individual state features at each timestep after onset. Each feature has an independent probability of being dropped (set to zero), where `drop_prob = severity × 0.8`. At severity 0.6, this means each feature has a 48% chance of being zeroed at each step.

**What it simulates:** Sensor failure or communication dropout — e.g., the lander's velocity sensor intermittently returning zero.

**Formula:** `corrupted_state[t, d] = state[t, d] × mask[t, d]` where `mask[t, d] ~ Bernoulli(1 - drop_prob)`

**Why it matters:** Unlike Gaussian noise, this creates a distinctive pattern: values snap to exactly zero, which is outside the normal range for most state features. Detectors sensitive to distributional shape (rather than just variance) should excel here.

---

### 3. Correlation Break (`correlation_break`)

**Default severity:** 0.5 | **Sweep:** 0.10, 0.25, 0.50, 0.75, 1.00

Preserves the marginal distribution of each state feature but breaks the correlations between features. It does this by independently shuffling (permuting) a subset of feature dimensions across timesteps within the OOD window. The number of shuffled dimensions is `severity × state_dim`.

**What it simulates:** A subtle failure where each sensor reading is individually plausible, but the joint state is physically impossible — e.g., the lander reports a high altitude but also both legs touching the ground.

**Formula:** For selected dimensions `d`, permute `state[onset:end, d]` independently across time.

**Why it matters:** This is one of the hardest anomalies to detect with univariate methods because each feature's marginal distribution is unchanged. Only detectors that model multivariate relationships (Mahalanobis, reconstruction error) can catch this. It tests whether detectors understand the *structure* of the state space, not just its bounds.

---

## Action Anomalies

These alter the action executed by the environment during online rollout. The primary trajectory action field records the policy-commanded action, while the executed action is retained in trajectory metadata. These anomalies therefore represent situations where the executed action differs from what the policy intended.

### 4. Stuck Actuator (`stuck_actuator`)

**Default severity:** 0.8 | **Sweep:** 0.20, 0.40, 0.60, 0.80, 1.00

Makes the actuator stick **probabilistically** for discrete (1-D) action spaces: a *held* action is initialized to the action at onset, and at each step after onset the held action is executed with probability equal to the severity. Otherwise, the policy's intended action executes normally — and becomes the new held value, so the actuator can re-stick in a different position. At severity 0.8, roughly 80% of post-onset steps repeat the currently held action. For multi-dimensional continuous action spaces (or when explicit stuck dimensions are configured), the selected dimensions are instead frozen deterministically at their onset values, with the number of stuck dimensions equal to `severity × action_dim` (at least 1).

**What it simulates:** A mechanical failure where a thruster or control surface jams in one position and occasionally breaks loose — e.g., the main engine stuck firing (action 2) most of the time, regardless of the policy's intended action.

**Formula:** For 1-D actions, at each `t >= onset`: with probability `severity`, `executed_action[t] = held`; otherwise `executed_action[t] = commanded_action[t]` and `held <- commanded_action[t]`.

**Why it matters:** For LunarLander with 4 discrete actions, this is a severe failure. The action sequence becomes highly repetitive — sharply reduced entropy, though not zero, since the actuator occasionally unsticks — which action-conditioned detectors should detect. However, state-based detectors may or may not detect this depending on whether the stuck action produces visibly different state trajectories.

---

## Dynamics Anomalies

These modify the transition dynamics — the relationship between `(state, action)` and `next_state`. The state observations themselves are initially correct, but the physics of the environment has changed.

### 5. Dynamics Scaling (`dynamics_scaling`)

**Default severity:** 0.4 | **Sweep:** 0.10, 0.20, 0.40, 0.60, 0.80

Scales the state transition delta by a constant factor after onset. The scale factor is `1 + severity × 1.5` (at severity 0.4, scale = 1.6). Changes are causally propagated: modifying `next_state[t]` updates `state[t+1]`, and subsequent deltas are applied to the propagated state.

**What it simulates:** A change in the environment's physics — e.g., increased gravity or reduced air friction causing the lander to accelerate 60% faster.

**Formula:** `next_state[t] = state[t] + (original_delta[t]) × scale`

**Why it matters:** Because the original transition deltas are preserved (just scaled), the state distribution shifts gradually as the propagated effects accumulate. Detectors that model transition dynamics (reconstruction error, ensemble disagreement) should detect the changed physics. Detectors that only look at state distributions may need time to detect the drift as the propagated states diverge.

---

### 6. Action-Conditioned Dynamics (`action_conditioned_dynamics`)

**Default severity:** 0.6, target_action=2 | **Sweep:** 0.10, 0.30, 0.50, 0.70, 0.90

Scales the transition delta only when a specific action is taken. The scale factor is `1 - severity × 0.8` (at severity 0.6, scale = 0.52). Only transitions where the agent fires the main engine (action 2) are affected — all other actions produce normal dynamics.

**What it simulates:** Partial actuator degradation — e.g., the main engine producing only 52% of its normal thrust while side thrusters work fine.

**Formula:** `next_state[t] = state[t] + original_delta[t] × 0.52` when `action[t] == 2`, otherwise normal.

**Why it matters:** This is a subtle anomaly because it only manifests when a specific action is taken. Detectors that condition on actions have an advantage. Detectors that only look at state transitions will see intermittent deviations that depend on the policy's action distribution.

---

### 7. Gradual Drift (`gradual_drift`)

**Default severity:** 0.5, ramp_steps=200 | **Sweep:** 0.10, 0.25, 0.50, 0.75, 1.00

Linearly ramps the dynamics scaling factor from 1.0 (normal) to `1 + severity × 1.5` (1.75 at severity 0.5) over a ramp period of 200 steps. After the ramp completes, the scale stays at its maximum. Changes are causally propagated.

**What it simulates:** Gradual environmental change — e.g., fuel slowly leaking, making the lander progressively heavier and less responsive.

**Formula:** `scale(t) = 1 + (max_scale - 1) × min(1, (t - onset) / ramp_steps)`

**Why it matters:** This tests whether detectors can catch a slowly developing anomaly. Detectors with abrupt change-point assumptions (CUSUM) may be slow to react. Detectors that accumulate evidence over time may detect the drift before it reaches full severity. The gradual onset also makes detection delay a particularly informative metric here.

---

## Temporal Anomalies

These exploit the time structure of the trajectory — either by creating abrupt regime changes or by introducing temporal artifacts.

### 8. Regime Switch (`regime_switch`)

**Default severity:** 0.4 | **Sweep:** 0.10, 0.20, 0.40, 0.60, 0.80

Applies an abrupt shift to the state distribution at onset: the mean shifts by `severity × 2 × pre_std` and the variance scales by `1 + severity × 2`. This transforms the entire state distribution — both its center and spread — in a single step.

**What it simulates:** A sudden environmental change — e.g., the lander suddenly entering a different atmospheric region with different wind patterns, or a sensor recalibration error that shifts all readings.

**Formula:** `corrupted_state[t] = pre_mean + (state[t] - pre_mean) × var_scale + mean_shift`

**Why it matters:** This is typically the easiest anomaly to detect because the shift is abrupt and affects all state dimensions simultaneously. The mean shift alone would be detectable by most methods; the variance scaling makes it even more obvious. Low detection delay is expected here — detectors should catch this within a few timesteps of onset.

---

### 9. Observation Delay (`observation_delay`)

**Default severity:** 0.5, max_delay=10 | **Sweep:** 0.10, 0.25, 0.50, 0.75, 1.00

Replaces the current state observation with a stale observation from `k` steps ago, where `k = ceil(severity × max_delay)` (5 steps at severity 0.5, max_delay 10). This means the agent and detector see where the lander *was* 5 steps ago, not where it is now. Note that ground-truth OOD labels start at `onset + k` rather than at onset: the first `k` post-onset steps still show clean pre-onset observations, so detectors are not penalized for steps that are indistinguishable from in-distribution data.

**What it simulates:** Communication latency or buffering — e.g., a telemetry delay between the lander's sensors and the ground station.

**Formula:** `corrupted_state[t] = state[t - delay]`

**Why it matters:** This is a subtle anomaly because each individual state observation is a real, physically valid state — it's just temporally misplaced. Detectors that model temporal dynamics (the relationship between consecutive states) should detect the broken temporal coherence. Purely distributional detectors (KDE, Mahalanobis) will struggle because the marginal state distribution is unchanged.

---

## Summary Table

The benchmark runs exactly 9 anomaly injectors.

| # | Anomaly | Category | Default Severity | Sweep Levels | What Changes | Detection Difficulty |
|---|---------|----------|----------|---------|-------------|---------------------|
| 1 | `gaussian_state_noise` | State | 0.5 | 0.10–1.00 | State values (additive noise) | Easy–Medium |
| 2 | `state_feature_dropout` | State | 0.6 | 0.10–0.90 | State values (zeroed features) | Easy–Medium |
| 3 | `correlation_break` | State | 0.5 | 0.10–1.00 | Feature correlations (marginals preserved) | Hard |
| 4 | `stuck_actuator` | Action | 0.8 | 0.20–1.00 | Action values (probabilistically held) | Medium |
| 5 | `dynamics_scaling` | Dynamics | 0.4 | 0.10–0.80 | Transition magnitudes (scaled) | Medium |
| 6 | `action_conditioned_dynamics` | Dynamics | 0.6 | 0.10–0.90 | Transition for one action only | Hard |
| 7 | `gradual_drift` | Dynamics | 0.5 | 0.10–1.00 | Transition magnitudes (ramped) | Medium–Hard |
| 8 | `regime_switch` | Temporal | 0.4 | 0.10–0.80 | Mean + variance shift (abrupt) | Easy |
| 9 | `observation_delay` | Temporal | 0.5 | 0.10–1.00 | Temporal ordering (stale obs) | Hard |
