# Evaluation Protocol

This document explains exactly how the benchmark collects data, fits detectors, and produces the reported metrics — in particular, how trajectories are shared across detectors and what the reported numbers represent. The shipped benchmark environment is LunarLander-v3.

---

## Overview

The benchmark runs in four sequential phases for each experiment:

1. Collect ID (in-distribution) trajectories
2. Fit all detectors on ID data
3. Collect OOD trajectories, inject anomalies, score with all detectors
4. Aggregate per-episode scores into reported metrics

---

## Phase 1: ID Trajectory Collection

Before any detector is trained, the benchmark collects **30 clean trajectories** (`N_ID = 30`) by rolling out the trained policy in the environment:

```
for i in 0..29:
    trajectory_i = rollout(policy, seed=i, n_steps=500)
```

Each trajectory is 500 steps. The seed is fixed per trajectory index, so trajectory 0 is always the same regardless of which detectors will later consume it. If the environment terminates before 500 steps, it is reset with a seed derived from the trajectory seed and the rollout continues, so every trajectory contains exactly 500 transitions.

Rollouts use the trained DQN policy with a 5% random-action rate. This mild stochasticity prevents detectors from exploiting near-deterministic rollouts to achieve trivially perfect separation on the OOD data.

---

## Phase 2: Detector Fitting

Every detector is fitted on the same 30 ID trajectories:

```
for each detector:
    detector.fit(id_trajectories, seed=42)
```

The benchmark configuration enables **8 detectors** — all of the detectors the package registers. All enabled detectors see identical training data. Any difference in detector performance comes from the detector's own method, not from differences in what it was trained on.

---

## Phase 3: OOD Evaluation

This is the phase that determines the reported metrics. For each anomaly type, the benchmark runs **20 OOD episodes** (`N_OOD = 20`):

```
for ep in 0..19:
    if anomaly is post-hoc:
        clean = rollout(policy, seed=2000 + ep, n_steps=500)
        corrupted, ground_truth = injector.inject(clean, onset_step=166)
        matched_clean = clean
    else:
        corrupted, ground_truth = rollout_with_live_fault(
            policy, anomaly, seed=2000 + ep, n_steps=500)
        matched_clean = rollout(policy, seed=2000 + ep, n_steps=500)

    for each detector:
        score_sequence = detector.score(corrupted)
        metrics = evaluate(score_sequence, ground_truth)
```

The onset step is fixed at one third of the horizon: `500 // 3 = 166`.

Two things are critical here:

**One trajectory per episode per anomaly.** For a fixed anomaly and episode, the same corrupted trajectory is passed to every detector. For post-hoc anomalies, this trajectory is derived from one clean rollout. For online anomalies, the trajectory is collected while the live fault is active, and a same-seed clean rollout is collected for matched-time comparison.

**Fixed seeds.** Episode 0 always uses `seed=2000`, episode 1 uses `seed=2001`, and so on. Post-hoc anomalies share the same underlying clean rollouts. Online anomalies use the same seed schedule, but the live fault can change downstream state visitation after onset.

### What each detector receives

For a given anomaly and episode, every detector receives:
- The same 500-step corrupted trajectory (states, actions, rewards, next_states, dones)
- The same binary ground-truth label vector for that injector. Most labels are 0 for steps 0-165 and 1 for steps 166-499; `observation_delay` starts positives at `onset + delay`.

Each detector returns a 500-element score sequence. That sequence is compared against the ground-truth labels to compute per-episode metrics.

---

## Phase 4: Metric Aggregation

Each detector produces one set of metric values per episode. With 20 episodes, each detector has 20 AUROC values, 20 F1 scores, etc. for each anomaly type.

The reported `mean` and `std` in the results are computed across these 20 values:

```
auroc_mean = mean([auroc_ep0, auroc_ep1, ..., auroc_ep19])
auroc_std  = std([auroc_ep0, auroc_ep1, ..., auroc_ep19])
```

Because all detectors score the same episodes, their per-episode metric values are directly comparable — a detector that scores well on episode 7 and a detector that scores poorly on episode 7 are responding to the exact same trajectory.

---

## Null Baseline

Before OOD evaluation, the runner builds null baselines for its two execution modes (post-hoc log corruption and live collection), each from clean trajectories with seeds 2000–2019 — identical to the OOD rollouts before corruption — scored by each fitted detector with no anomaly injected. For each detector it records the **mean clean detection rate** (the fraction of clean timesteps on which the thresholded alarm fires — a false-alarm proxy that does not modify the AUROC values), and it additionally scores the clean trajectories against **counterfactual post-onset labels** (label 1 from step 166 onward, even though nothing was injected). The resulting "null metrics" quantify how strongly a detector separates early from late timesteps on clean data alone. Reported derived quantities are expressed relative to this null — e.g. the lift of raw AUROC over null AUROC — rather than as a rescaled adjusted AUROC. The runner also fits per-detector clean score-trend profiles (on separate clean trajectory sets) and reports detrended variants of the metrics.

---

## Matched-Time Evaluation

The headline evaluation mode compares anomalous behavior against clean behavior **at the same timesteps**. Every OOD episode has a paired clean trajectory with the same seed: for post-hoc anomalies it is the exact trajectory before corruption; for live anomalies a clean rollout with the same seed is collected alongside. Both are scored by each detector.

At the post-onset timesteps (166–499), the anomalous trajectory's scores form the positive class and the clean trajectory's scores at those same timesteps form the negative class. AUROC, AUPRC, and FPR@95%TPR are then computed on this matched set (with equal numbers of positives and negatives per episode).

Because positives and negatives come from the same phase of the episode, a detector cannot earn credit merely from scores that drift upward over time on clean data — matched-time metrics isolate the effect of the anomaly itself.

---

## Summary

| Quantity | Value |
|----------|-------|
| Environment | LunarLander-v3 |
| ID trajectories (for fitting) | 30 |
| OOD episodes per anomaly | 20 |
| Episode length | 500 steps |
| Anomaly onset | Step 166 (fixed, = 500 // 3) |
| Detectors sharing each trajectory | All 8 configured |
| Metric aggregation | Mean ± std across 20 episodes |
| Seeds (ID) | 0–29 |
| Seeds (OOD) | 2000–2019 |
| Seeds (null baseline) | 2000–2019 (same as OOD) |
