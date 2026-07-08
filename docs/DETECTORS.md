# OOD-RL-Bench Detector Methods

This document explains how each of the 8 registered anomaly detection methods works, including the intuition, the math behind them, and what kinds of anomalies they are best suited for. The shipped example config (`experiments/lunar_lander/lunar_lander.yaml`) enables all 8.

All detectors follow the same interface: **fit** on a set of in-distribution (ID) trajectories, then **score** new trajectories where higher scores indicate greater anomaly likelihood.

**Shared implementation details:**

- During `fit`, each detector holds out a calibration split of the ID trajectories and calibrates a decision threshold on held-out ID scores (PEDM instead uses its own train/validation split; see its section).
- Detectors that consume actions infer the action space from trajectory metadata and one-hot encode discrete actions; action indices never seen during fitting are encoded as all-zero feature rows with a warning rather than raising.
- Windowed statistics and score smoothing are episode-aware: windows never span a `done` boundary, and recursive statistics reset at episode ends.
- The neural detectors (`ensemble_disagreement`, `autoencoder`, and `pedm`) require `torch`. Without it they fall back to random-Fourier-feature ridge or PCA surrogates and emit a `RuntimeWarning` — fallback results are not comparable to the neural implementations.

---

## Standard Detectors

### 1. Mahalanobis Distance (`mahalanobis_distance`)

**Family:** Distance-based
**Reference:** Lee et al. (2018)

Fits a multivariate Gaussian to the pooled ID state distribution and scores each new state by how far it lies from the centre of that distribution, measured in units of covariance.

**Fit:** Compute the mean vector `mu` and covariance matrix `Sigma` from all ID states (regularised by `regularization * I`, default `1e-5`), then invert `Sigma`.

**Score:** For each state `s_t`:

    score(t) = sqrt( (s_t - mu)^T  Sigma^{-1}  (s_t - mu) )

**Strengths:** Simple, fast, effective against any anomaly that shifts the state distribution (noise, regime switch). Works well when ID states are roughly Gaussian.

**Weaknesses:** Purely pointwise — ignores temporal structure. Cannot detect anomalies that preserve marginal state statistics (e.g. stuck actuator, dynamics changes that don't shift the state mean).

---

### 2. Ensemble Disagreement (`ensemble_disagreement`)

**Family:** Ensemble
**Reference:** Lakshminarayanan et al. (2017)

Trains `n_models=5` independent neural dynamics models on bootstrap samples of ID transitions. When models agree on predictions, the data is in-distribution; when they disagree, something unexpected is happening.

**Fit:** For each of the 5 models, sample the ID transitions with replacement and train an MLP (two hidden layers of 64 ReLU units, Adam, 50 epochs) mapping `[state, action features] -> next_state`.

**Score:** Predict `next_state` with each model, then measure the standard deviation across member predictions averaged over state dimensions:

    score(t) = mean_d( std_i( f_i(s_t, a_t) ) )

**Strengths:** Captures epistemic uncertainty — regions of state-action space with little training data naturally produce high disagreement. Uses both states and actions, so it can partially detect action anomalies.

**Weaknesses:** Disagreement can be low for OOD inputs that happen to lie along directions where the bootstrapped members generalise similarly. Training 5 networks is heavier than the closed-form detectors.

---

### 3. Autoencoder (`autoencoder`)

**Family:** Reconstruction

Trains a neural autoencoder to compress and reconstruct ID states through a low-dimensional bottleneck, then scores new states by reconstruction error. States the autoencoder never learned to compress reconstruct poorly.

**Fit:** Standardise states per dimension, then train an encoder (`in_dim -> hidden -> latent`) and mirrored decoder (`latent -> hidden -> in_dim`) with MSE loss. Defaults: `hidden=64`, `epochs=50`, `lr=1e-3`, and `latent_dim = max(2, state_dim // 3)` unless overridden. Compute the mean and std of reconstruction errors on the training set.

**Score:**

    error(t) = || decode(encode(s_t)) - s_t ||_2      (in standardised space)
    score(t) = (error(t) - mu_error) / sigma_error

**Strengths:** Learns a nonlinear model of the ID state manifold, so it can flag states off that manifold even when their marginal statistics look normal. State-only, so it needs no action or next-state data.

**Weaknesses:** Pointwise — ignores temporal structure and dynamics, so it misses anomalies that keep states on the ID manifold (stuck actuators, subtle dynamics changes). Bottleneck size trades sensitivity against false alarms. Falls back to plain PCA reconstruction without `torch`.

---

### 4. Kernel Density Estimation (`density_kde`)

**Family:** Density

Fits a Gaussian kernel density estimator to the ID state distribution and scores by negative log-density.

**Fit:** Subsample ID states to `max_train_samples=5000` points for tractability, project them with PCA (keeping components for 95% of variance, capped at `max_pca_components`, default `min(state_dim, 8)`), then fit `scipy.stats.gaussian_kde` with Silverman bandwidth selection (or a user-specified `bandwidth`).

**Score:**

    score(t) = -log p_kde( PCA(s_t) )

States in low-density regions of the ID distribution get high scores.

**Strengths:** Non-parametric — captures the actual shape of the ID distribution, including multimodality. Good at detecting any state that falls outside the ID support.

**Weaknesses:** KDE suffers from the curse of dimensionality; the PCA projection mitigates this but discards variance outside the retained components. Pointwise — ignores temporal context. Bandwidth selection is critical and automatic methods may not be optimal.

---

## Time-Series Detectors

### 5. CUSUM (`cusum`)

**Family:** Time-series / Sequential analysis
**Reference:** Page (1954)

A classical changepoint detection method. Monitors cumulative deviations of a statistic from its expected value. Once deviations accumulate beyond noise, the CUSUM statistic grows, signalling a change.

**Fit:** Compute the per-dimension mean and std of ID states.

**Score:** Convert each state to per-dimension z-scores, then run a bilateral CUSUM recursion independently in every state dimension `d`, with an exponential decay on the carried statistic:

    S_pos(t,d) = max(0, decay * S_pos(t-1,d) + z(t,d) - drift)
    S_neg(t,d) = max(0, decay * S_neg(t-1,d) - z(t,d) - drift)
    score(t)   = mean_d( max(S_pos(t,d), S_neg(t,d)) )

Defaults are `drift=0.5` and `decay=0.95`. The statistics reset at episode boundaries. The `drift` parameter controls sensitivity: smaller drift catches smaller shifts but produces more false alarms. The `decay` factor lets the statistic leak back down when evidence stops accumulating, so the detector can recover after transient deviations and track intermittent anomalies rather than latching high permanently.

**Strengths:** Designed for sequential changepoint detection. Accumulates evidence over time, so it excels at detecting persistent shifts even when individual timesteps are ambiguous. The per-dimension formulation catches shifts that change state structure without changing overall magnitude.

**Weaknesses:** Averaging over dimensions can dilute a shift confined to one dimension of a high-dimensional state. Purely marginal — blind to anomalies in dynamics or actions that leave per-dimension state statistics unchanged.

---

### 6. Time-Series Features (`time_series_features`)

**Family:** Time-series
**Reference:** Nasvytis et al. (2024), DEXTER

Extracts a set of temporal features from sliding windows over the state sequence, then scores by how unusual those features are relative to ID windows.

**Fit:** For each ID trajectory, compute temporal features in a sliding window of `window_size=20` at every timestep (windows are truncated at episode starts and never span boundaries): rolling mean and standard deviation per state dimension, mean and std of first differences (rate of change), and window range (max - min). Store the mean and std of these features across all ID data.

**Score:** Extract the same features for the test trajectory. Compute z-scores per feature and average:

    score(t) = mean( |feat(t) - mu_feat| / sigma_feat )

**Strengths:** Captures temporal structure that pointwise methods miss — changes in variance, rate of change, and range are all reflected in the feature vector.

**Weaknesses:** The fixed window size may not match the timescale of the anomaly. The z-score aggregation can dilute strong signals in a few features with noise in many others. Does not use actions or next-states.

---

## Physics-Informed Detectors

### 7. Lyapunov Divergence (`lyapunov_divergence`)

**Family:** Physics-informed (dynamical systems theory)

Estimates the local Lyapunov exponent — the rate at which nearby trajectories diverge or converge. In a stable ID system, the Lyapunov exponent follows a characteristic distribution. OOD conditions change the system's stability, altering the exponent.

**Fit:** Project states with PCA (components for 95% of variance, capped at `window_size // 3` dimensions). At each timestep, fit a local linear Jacobian `J` by regularised least squares from a sliding window of projected `(s, s')` pairs. The window length adapts to trajectory length: `w = min(window_size, max(10, T // 20))` with `window_size=50`. The local Lyapunov exponent is the log of the largest singular value of `J`:

    lambda(t) = log( sigma_max(J(t)) )

Windows that span an episode boundary are skipped (the previous estimate is carried), and the leading `w` steps of each trajectory have no valid window. Store the mean and std of lambda across all valid ID timesteps.

**Score:**

    score(t) = smooth( |lambda(t) - mu_lambda| / sigma_lambda )

smoothed with an episode-aware rolling mean of `smooth_window=20`. Leading steps without a valid window receive a neutral score of 0.

**Strengths:** Directly probes the system's stability properties. Sensitive to dynamics changes and transitions between stable and unstable regimes. The PCA projection keeps the local regression well-conditioned in higher-dimensional state spaces.

**Weaknesses:** Local linear approximation is noisy in small windows. In systems whose stability barely varies, the exponent carries little discriminative signal. Cannot detect action anomalies. Long windows delay detection.

---

## Probabilistic Dynamics Detector

### 8. PEDM (`pedm`)

**Family:** Probabilistic dynamics
**References:** Haider et al. (2023); ensemble architecture from PETS, Chua et al. (2018)

A Probabilistic Ensemble Dynamics Model. Instead of a point estimate of the next state, each ensemble member predicts a full distribution over it, and the anomaly score asks: could *any* plausible sample from the learned dynamics have produced the observed transition?

**Fit:**

1. **Standardisation and ensemble training:** Inputs `[state, action features]` and prediction targets (next-state deltas `s' - s`) are standardised with statistics shared across the whole ensemble, so all members place their predictive Gaussians in the same measure. Train `n_models=5` bootstrapped probabilistic networks (PETS-style): each is an MLP (two hidden layers of `hidden=128` ReLU units) with separate mean and log-variance heads outputting a diagonal-Gaussian over the standardised delta, log-variances softly clamped between learnable bounds for numerical stability, trained with Gaussian negative log-likelihood for `epochs=80` at `lr=1e-3`.
2. **Validation-based threshold:** Following the reference method, transitions are split 90/10 (`validation_fraction=0.1`); the ensemble trains on the 90% and the decision threshold is set from scores on the held-out 10% using `threshold_strategy="max"` (alternatives: `mean`, `max_1_5` = 1.5 x max).

**Score:** For each transition, draw `n_particles=200` samples from every member's predictive Gaussian (seeded by `score_seed=0` for reproducibility) and compute each particle's mean squared error against the observed next-state delta. The score is the minimum over all members and particles:

    score(t) = min_{m,k} (1/D) * || delta_hat(t,m,k) - delta(t) ||_2^2

A high score means not even the most favourable sample from the learned dynamics distribution comes close to the observed transition. Scoring is strictly per-transition — no temporal windowing is applied.

**Strengths:** Action-aware and captures both aleatoric uncertainty (per-member predictive variance) and epistemic uncertainty (spread across bootstrapped members). The min-over-particles score is conservative: it only fires when the transition is implausible under the entire learned dynamics distribution, which keeps false positives low in stochastic environments.

**Weaknesses:** The heaviest detector in the benchmark: 5 probabilistic networks to train plus particle sampling at score time. Per-transition scoring means slowly accumulating drifts that keep every individual transition plausible can go unnoticed. Ensemble size, particle count, and threshold strategy are hyperparameters that may need tuning per environment.

---

## Summary Table

| Detector | Registry name | Inputs Used | Temporal | Best Against | Worst Against |
|---|---|---|---|---|---|
| Mahalanobis | `mahalanobis_distance` | states | No | State noise, regime shift | Dynamics, actions |
| Ensemble | `ensemble_disagreement` | states + actions | No | Unfamiliar state-action regions | OOD inputs where members generalise alike |
| Autoencoder | `autoencoder` | states | No | Off-manifold states | Dynamics, actions |
| KDE | `density_kde` | states | No | State noise, regime shift | Dynamics, actions |
| CUSUM | `cusum` | states | Yes (recursive, decayed) | Persistent shifts | Single-dimension shifts in high-dim states |
| TS-Features | `time_series_features` | states | Yes (windowed) | Temporal noise | Correlated noise, dynamics |
| Lyapunov | `lyapunov_divergence` | states + next_states | Yes (windowed) | Stability changes | Subtle perturbations |
| PEDM | `pedm` | states + actions + next_states | No (per-transition) | Action anomalies, dynamics | Slow drifts, intermittent faults |
