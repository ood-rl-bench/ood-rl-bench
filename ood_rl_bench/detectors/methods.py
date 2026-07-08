from __future__ import annotations
import warnings
from bisect import bisect_right
from typing import Optional, Sequence
import numpy as np
from scipy import stats
from ood_rl_bench.core.base import BaseDetector, Trajectory
from ood_rl_bench.core.registry import Registry

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _warn_torch_fallback(component: str) -> None:
    """Loudly flag that a neural component is running as a surrogate.

    Without torch, the neural detectors silently become different
    algorithms (random-Fourier-feature ridge regression / PCA), producing
    numbers that are not comparable to the torch-based implementations.
    """
    warnings.warn(
        f"torch is not installed: {component} is falling back to a "
        "random-Fourier-feature/PCA surrogate. Results are NOT comparable "
        "to the neural implementations; install the torch extra "
        "(pip install 'ood-rl-bench[torch]') to use the real models.",
        RuntimeWarning,
        stacklevel=3,
    )


def _estimate_bandwidth(X: np.ndarray, rng: np.random.RandomState, n_pairs: int = 10000) -> float:
    n = len(X)
    idx1 = rng.randint(0, n, min(n_pairs, n * (n - 1) // 2))
    idx2 = rng.randint(0, n, len(idx1))
    dists = np.sqrt(((X[idx1] - X[idx2]) ** 2).sum(axis=1))
    return max(float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0, 1e-6)


def _pca_fit(data, max_components=None, variance_threshold=0.95):
    """Fit PCA, return (mean, components) keeping enough dims."""
    mean = data.mean(axis=0)
    centered = data - mean
    cov = np.cov(centered.T)
    if cov.ndim == 0:
        cov = np.array([[cov]])
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(-eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    cumvar = np.cumsum(eigenvalues) / max(eigenvalues.sum(), 1e-10)
    n_comp = max(1, int(np.searchsorted(cumvar, variance_threshold)) + 1)
    if max_components is not None:
        n_comp = min(n_comp, max_components)
    n_comp = min(n_comp, len(eigenvalues))
    return mean, eigenvectors[:, :n_comp]


def _train_transition_mlp(X, Y, hidden=64, epochs=50, batch_size=256, lr=1e-3, seed=42):
    if not _HAS_TORCH:
        _warn_torch_fallback("transition MLP")
        rng = np.random.RandomState(seed)
        sigma = _estimate_bandwidth(X, rng)
        n_features = 256
        W_proj = rng.randn(X.shape[1], n_features) / sigma
        b_proj = rng.uniform(0, 2 * np.pi, n_features)
        X_proj = np.sqrt(2.0 / n_features) * np.cos(X @ W_proj + b_proj)
        reg = 1e-3 * np.eye(n_features)
        W = np.linalg.solve(X_proj.T @ X_proj + reg, X_proj.T @ Y)
        return ('rff', W_proj, b_proj, W, n_features)

    torch.manual_seed(seed)
    in_d, out_d = X.shape[1], Y.shape[1]
    model = nn.Sequential(
        nn.Linear(in_d, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_d),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X_t = torch.tensor(X, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.float32)
    n = len(X)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            batch = perm[i:i + batch_size]
            loss = ((model(X_t[batch]) - Y_t[batch]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return ('mlp', model)


def _predict_transition(model_tuple, X):
    if model_tuple[0] == 'rff':
        _, W_proj, b_proj, W, n_features = model_tuple
        X_proj = np.sqrt(2.0 / n_features) * np.cos(X @ W_proj + b_proj)
        return X_proj @ W
    else:
        _, model = model_tuple
        with torch.no_grad():
            return model(torch.tensor(X, dtype=torch.float32)).numpy()


def _train_transition_ensemble(X, Y, n_models=5, hidden=64, epochs=50, batch_size=256, lr=1e-3, rng_seed=42):
    rng = np.random.RandomState(rng_seed)
    models = []
    n = len(X)
    for _ in range(n_models):
        seed = int(rng.randint(0, 2**31))
        idx = rng.choice(n, size=n, replace=True)
        m = _train_transition_mlp(X[idx], Y[idx], hidden, epochs, batch_size, lr, seed)
        models.append(m)
    return models


def _predict_ensemble(models, X):
    return np.stack([_predict_transition(m, X) for m in models], axis=0)


def _as_2d_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=float)
    if actions.ndim == 1:
        actions = actions.reshape(-1, 1)
    return actions


def _actions_are_integer_categorical(actions: np.ndarray) -> bool:
    actions = _as_2d_actions(actions)
    if actions.shape[1] != 1 or actions.size == 0:
        return False
    flat = actions[:, 0]
    rounded = np.rint(flat)
    if not np.allclose(flat, rounded, atol=1e-6):
        return False
    if np.any(rounded < 0):
        return False
    # Small integer-coded action vocabularies are treated as discrete actions.
    return len(np.unique(rounded.astype(int))) <= 32


def _infer_action_feature_spec(
    trajectories: Sequence[Trajectory],
) -> tuple[str, Optional[int]]:
    action_space_type = None
    n_actions = None
    for trajectory in trajectories:
        info = getattr(trajectory, "info", {}) or {}
        action_space_type = action_space_type or info.get("action_space_type")
        if n_actions is None:
            for key in ("n_actions", "action_n"):
                if key in info and info[key] is not None:
                    n_actions = int(info[key])
                    break

    all_actions = np.concatenate(
        [_as_2d_actions(t.actions) for t in trajectories], axis=0
    )
    if action_space_type == "discrete" or (
        action_space_type is None and _actions_are_integer_categorical(all_actions)
    ):
        if n_actions is None:
            n_actions = int(np.max(np.rint(all_actions[:, 0]))) + 1
        if n_actions <= 1:
            raise ValueError("Discrete action spaces must declare at least 2 actions")
        return ("discrete", int(n_actions))

    return ("continuous", None)


def _action_features(
    actions: np.ndarray,
    spec: tuple[str, Optional[int]],
) -> np.ndarray:
    actions = _as_2d_actions(actions)
    kind, n_actions = spec
    if kind != "discrete":
        return actions

    if actions.shape[1] != 1 or n_actions is None:
        raise ValueError("Discrete action features require a single action column")
    flat = actions[:, 0]
    idx = np.rint(flat).astype(int)
    if not np.allclose(flat, idx, atol=1e-6):
        raise ValueError("Discrete action features received non-integer actions")
    one_hot = np.zeros((len(idx), int(n_actions)), dtype=float)
    # The vocabulary is inferred from the fitting data, so an OOD episode
    # can contain never-seen action indices. Encode them as all-zero rows
    # (no known action) instead of raising and killing the whole run.
    valid = (idx >= 0) & (idx < int(n_actions))
    if not np.all(valid):
        warnings.warn(
            f"{int((~valid).sum())} discrete action index(es) outside "
            f"[0, {int(n_actions)}) encountered; encoding them as all-zero "
            "action features.",
            RuntimeWarning,
            stacklevel=2,
        )
    one_hot[np.arange(len(idx))[valid], idx[valid]] = 1.0
    return one_hot


def _trajectory_action_features(
    trajectory: Trajectory,
    spec: tuple[str, Optional[int]],
) -> np.ndarray:
    return _action_features(trajectory.actions, spec)


def _concat_action_features(
    trajectories: Sequence[Trajectory],
    spec: tuple[str, Optional[int]],
) -> np.ndarray:
    return np.concatenate(
        [_trajectory_action_features(t, spec) for t in trajectories], axis=0
    )


# ---------------------------------------------------------------------------
# Probabilistic transition ensemble (PETS-style, Chua et al. 2018) used by
# PEDMDetector. Kept separate from the deterministic helpers above, which
# remain in use by EnsembleDisagreementDetector.
# ---------------------------------------------------------------------------

if _HAS_TORCH:
    class _ProbabilisticDynamicsNet(nn.Module):
        """Diagonal-Gaussian forward-dynamics network (Chua et al. 2018, PETS).

        Outputs the mean and log-variance of the next-state delta in a
        standardised target space. The log-variance is softly clamped between
        learnable bounds so the Gaussian NLL loss stays numerically stable.
        """

        def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
            self.mean_head = nn.Linear(hidden, out_dim)
            self.logvar_head = nn.Linear(hidden, out_dim)
            # Learnable, regularised variance bounds (PETS trick).
            self.max_logvar = nn.Parameter(torch.full((out_dim,), 0.5))
            self.min_logvar = nn.Parameter(torch.full((out_dim,), -10.0))

        def forward(self, x):
            h = self.body(x)
            mean = self.mean_head(h)
            logvar = self.logvar_head(h)
            logvar = self.max_logvar - nn.functional.softplus(self.max_logvar - logvar)
            logvar = self.min_logvar + nn.functional.softplus(logvar - self.min_logvar)
            return mean, logvar


def _fit_probabilistic_net(Xn, Dn, hidden=128, epochs=80, batch_size=256, lr=1e-3, seed=42):
    """Fit one probabilistic dynamics member on already-standardised inputs Xn
    and standardised next-state deltas Dn.

    Returns a model tuple whose prediction is (mean, log-variance) in the same
    standardised delta space. Falls back to a random-Fourier-feature ridge with
    homoscedastic per-dimension variance when torch is unavailable.
    """
    if not _HAS_TORCH:
        _warn_torch_fallback("probabilistic dynamics network")
        rng = np.random.RandomState(seed)
        sigma = _estimate_bandwidth(Xn, rng)
        n_features = 256
        W_proj = rng.randn(Xn.shape[1], n_features) / sigma
        b_proj = rng.uniform(0, 2 * np.pi, n_features)
        Xp = np.sqrt(2.0 / n_features) * np.cos(Xn @ W_proj + b_proj)
        reg = 1e-2 * np.eye(n_features)
        W = np.linalg.solve(Xp.T @ Xp + reg, Xp.T @ Dn)
        resid = Dn - Xp @ W
        logvar = np.log(np.maximum(resid.var(axis=0), 1e-6))
        return ('prff', W_proj, b_proj, W, n_features, logvar)

    torch.manual_seed(seed)
    in_d, out_d = Xn.shape[1], Dn.shape[1]
    model = _ProbabilisticDynamicsNet(in_d, out_d, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X_t = torch.tensor(Xn, dtype=torch.float32)
    Y_t = torch.tensor(Dn, dtype=torch.float32)
    n = len(Xn)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            mean, logvar = model(X_t[b])
            inv_var = torch.exp(-logvar)
            nll = 0.5 * (((Y_t[b] - mean) ** 2) * inv_var + logvar).sum(dim=1).mean()
            bound_reg = 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
            loss = nll + bound_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return ('pmlp', model)


def _predict_probabilistic_net(model_tuple, Xn):
    """Predict (mean, log-variance) of the standardised next-state delta for
    already-standardised inputs Xn."""
    if model_tuple[0] == 'prff':
        _, W_proj, b_proj, W, n_features, logvar = model_tuple
        Xp = np.sqrt(2.0 / n_features) * np.cos(Xn @ W_proj + b_proj)
        mean = Xp @ W
        return mean, np.broadcast_to(logvar, mean.shape)
    _, model = model_tuple
    with torch.no_grad():
        mean, logvar = model(torch.tensor(Xn, dtype=torch.float32))
    return mean.numpy(), logvar.numpy()


def _train_probabilistic_ensemble(X, Y, n_models=5, hidden=128, epochs=80,
                                  batch_size=256, lr=1e-3, rng_seed=42):
    """Train a bootstrapped ensemble of probabilistic dynamics networks.

    Standardisation statistics are computed once over the full dataset and
    shared by every member, so all members place their predictive Gaussians in
    the same measure and the ensemble mixture likelihood is well defined. The
    prediction target is the next-state delta (s' - s). Returns
    ``(members, stats)`` where ``stats = (x_mean, x_std, d_mean, d_std,
    state_dim)``.
    """
    state_dim = Y.shape[1]
    delta = Y - X[:, :state_dim]
    x_mean = X.mean(axis=0)
    x_std = np.maximum(X.std(axis=0), 1e-6)
    d_mean = delta.mean(axis=0)
    d_std = np.maximum(delta.std(axis=0), 1e-6)
    Xn = (X - x_mean) / x_std
    Dn = (delta - d_mean) / d_std

    rng = np.random.RandomState(rng_seed)
    n = len(Xn)
    members = []
    for _ in range(n_models):
        seed = int(rng.randint(0, 2 ** 31))
        idx = rng.choice(n, size=n, replace=True)
        members.append(
            _fit_probabilistic_net(Xn[idx], Dn[idx], hidden, epochs, batch_size, lr, seed)
        )
    stats = (x_mean, x_std, d_mean, d_std, state_dim)
    return members, stats


def _get_episode_ranges(dones: np.ndarray):
    T = len(dones)
    boundaries = np.where(dones)[0]
    ranges = []
    prev = 0
    for b in boundaries:
        ranges.append((prev, b + 1))
        prev = b + 1
    if prev < T:
        ranges.append((prev, T))
    return ranges


def _episode_aware_smooth(raw_scores: np.ndarray, dones: np.ndarray, window_size: int) -> np.ndarray:
    T = len(raw_scores)
    smoothed = np.zeros(T)
    for start, end in _get_episode_ranges(dones):
        seg = raw_scores[start:end]
        n = len(seg)
        if n == 0:
            continue
        cumsum = np.cumsum(seg)
        for i in range(n):
            lookback = min(i + 1, window_size)
            if i - lookback >= 0:
                smoothed[start + i] = (cumsum[i] - cumsum[i - lookback]) / lookback
            else:
                smoothed[start + i] = cumsum[i] / lookback
    return smoothed


# ---------------------------------------------------------------------------
# 1. MahalanobisDistanceDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "mahalanobis_distance",
    metadata={
        "family": "distance",
        "paper": "Lee2018",
    },
)
class MahalanobisDistanceDetector(BaseDetector):
    def __init__(self, regularization: float = 1e-5, **kwargs):
        super().__init__(**kwargs)
        self.reg = regularization
        self._mean = None
        self._cov_inv = None

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)
        self._mean = all_states.mean(axis=0)
        cov = np.cov(all_states.T) + self.reg * np.eye(all_states.shape[1])
        self._cov_inv = np.linalg.inv(cov)
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        diff = trajectory.states - self._mean
        left = diff @ self._cov_inv
        scores = np.sqrt(np.sum(left * diff, axis=1))
        return scores


# ---------------------------------------------------------------------------
# 2. EnsembleDisagreementDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "ensemble_disagreement",
    metadata={
        "family": "ensemble",
        "paper": "Lakshminarayanan2017",
    },
)
class EnsembleDisagreementDetector(BaseDetector):
    def __init__(self, n_models: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.n_models = n_models
        self._models = []
        self._action_feature_spec = ("continuous", None)

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        self.used_torch_fallback = not _HAS_TORCH
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )

        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)
        self._action_feature_spec = _infer_action_feature_spec(trajectories)
        all_actions = _concat_action_features(
            fit_trajectories, self._action_feature_spec
        )
        all_next = np.concatenate([t.next_states for t in fit_trajectories], axis=0)

        X = np.hstack([all_states, all_actions])
        Y = all_next

        self._models = _train_transition_ensemble(X, Y, self.n_models, rng_seed=seed)
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        actions = _trajectory_action_features(trajectory, self._action_feature_spec)
        X = np.hstack([trajectory.states, actions])

        predictions = _predict_ensemble(self._models, X)
        disagreement = predictions.std(axis=0).mean(axis=1)
        return disagreement


# ---------------------------------------------------------------------------
# 3. KernelDensityDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "density_kde",
    metadata={
        "family": "density",
    },
)
class KernelDensityDetector(BaseDetector):
    def __init__(
        self, bandwidth: Optional[float] = None, max_train_samples: int = 5000,
        max_pca_components: Optional[int] = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.bandwidth = bandwidth
        self.max_train_samples = max_train_samples
        self.max_pca_components = max_pca_components
        self._kde = None
        self._pca_mean = None
        self._pca_components = None

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)

        if len(all_states) > self.max_train_samples:
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(all_states), self.max_train_samples, replace=False)
            all_states = all_states[idx]

        max_comp = self.max_pca_components if self.max_pca_components is not None else min(all_states.shape[1], 8)
        self._pca_mean, self._pca_components = _pca_fit(
            all_states, max_components=max_comp, variance_threshold=0.95
        )
        projected = (all_states - self._pca_mean) @ self._pca_components

        bw = self.bandwidth or "silverman"
        try:
            self._kde = stats.gaussian_kde(projected.T, bw_method=bw)
        except np.linalg.LinAlgError:
            projected += np.random.RandomState(42).normal(0, 1e-6, projected.shape)
            self._kde = stats.gaussian_kde(projected.T, bw_method=bw)
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        projected = (trajectory.states - self._pca_mean) @ self._pca_components
        log_density = self._kde.logpdf(projected.T)
        return -log_density


# ---------------------------------------------------------------------------
# 4. CUSUMDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "cusum",
    metadata={
        "family": "time_series",
        "paper": "Page1954",
    },
)
class CUSUMDetector(BaseDetector):
    def __init__(self, drift: float = 0.5, decay: float = 0.95, **kwargs):
        super().__init__(**kwargs)
        self.drift = drift
        self.decay = decay
        self._id_mean = None
        self._id_std = None

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)
        self._id_mean = all_states.mean(axis=0)
        self._id_std = np.maximum(all_states.std(axis=0), 1e-8)
        self._is_fitted = True
        self._calibrate_threshold(calibration, percentile=80)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        z = (trajectory.states - self._id_mean) / self._id_std
        T, D = z.shape
        alpha = self.decay

        cusum_pos = np.zeros((T, D))
        cusum_neg = np.zeros((T, D))

        for t in range(1, T):
            if trajectory.dones[t - 1]:  # previous step was terminal -> reset
                cusum_pos[t] = np.maximum(0, z[t] - self.drift)
                cusum_neg[t] = np.maximum(0, -z[t] - self.drift)
            else:
                cusum_pos[t] = np.maximum(0, alpha * cusum_pos[t - 1] + z[t] - self.drift)
                cusum_neg[t] = np.maximum(0, alpha * cusum_neg[t - 1] - z[t] - self.drift)

        return np.maximum(cusum_pos, cusum_neg).mean(axis=1)


# ---------------------------------------------------------------------------
# 5. TimeSeriesFeaturesDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "time_series_features",
    metadata={
        "family": "time_series",
        "paper": "Nasvytis2024_DEXTER",
    },
)
class TimeSeriesFeaturesDetector(BaseDetector):
    def __init__(self, window_size: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self._id_features_mean = None
        self._id_features_std = None

    def _extract_features(self, states: np.ndarray, dones: np.ndarray) -> np.ndarray:
        T = len(states)
        features_list = []
        w = self.window_size

        # Build episode-start indices from dones
        ep_starts = [0]
        for i, d in enumerate(dones):
            if d and i + 1 < T:
                ep_starts.append(i + 1)

        for t in range(T):
            ep_start = ep_starts[bisect_right(ep_starts, t) - 1]
            start = max(ep_start, t - w)
            window = states[start : t + 1]

            feats = []
            feats.append(window.mean(axis=0))
            feats.append(window.std(axis=0))
            if len(window) > 1:
                diffs = np.diff(window, axis=0)
                feats.append(diffs.mean(axis=0))
                feats.append(diffs.std(axis=0))
            else:
                feats.append(np.zeros(states.shape[1]))
                feats.append(np.zeros(states.shape[1]))
            feats.append(window.max(axis=0) - window.min(axis=0))

            features_list.append(np.concatenate(feats))

        return np.array(features_list)

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_features = []
        for traj in fit_trajectories:
            feats = self._extract_features(traj.states, traj.dones)
            all_features.append(feats)

        all_features = np.concatenate(all_features, axis=0)
        self._id_features_mean = all_features.mean(axis=0)
        self._id_features_std = np.maximum(all_features.std(axis=0), 1e-8)
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        feats = self._extract_features(trajectory.states, trajectory.dones)
        z_scores = np.abs((feats - self._id_features_mean) / self._id_features_std)
        return z_scores.mean(axis=1)


# ---------------------------------------------------------------------------
# 6. LyapunovDivergenceDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "lyapunov_divergence",
    metadata={
        "family": "physics_informed",
        "theory": "dynamical_systems",
        "description": "Monitors local Lyapunov exponent divergence from ID behavior",
    },
)
class LyapunovDivergenceDetector(BaseDetector):
    def __init__(self, window_size: int = 50, smooth_window: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.smooth_window = smooth_window
        self._id_lyapunov_mean = 0.0
        self._id_lyapunov_std = 1.0
        self._pca_mean = None
        self._pca_components = None

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)

        max_dim = max(1, self.window_size // 3)
        self._pca_mean, self._pca_components = _pca_fit(
            all_states, max_components=max_dim, variance_threshold=0.95
        )

        all_lyap = []
        for traj in fit_trajectories:
            lyap = self._estimate_local_lyapunov(
                traj.states, traj.next_states, traj.dones
            )
            all_lyap.append(lyap)
        all_lyap = np.concatenate(all_lyap)
        valid = all_lyap[~np.isnan(all_lyap)]
        self._id_lyapunov_mean = valid.mean() if len(valid) > 0 else 0.0
        self._id_lyapunov_std = max(valid.std(), 1e-8) if len(valid) > 0 else 1.0
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def _estimate_local_lyapunov(
        self,
        states: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
    ) -> np.ndarray:
        s_proj = (states - self._pca_mean) @ self._pca_components
        ns_proj = (next_states - self._pca_mean) @ self._pca_components
        dim = s_proj.shape[1]

        T = len(s_proj)
        # Adaptive window: cap at 5% of trajectory length to limit leading-step bias
        w = min(self.window_size, max(10, T // 20))
        lyap = np.zeros(T)

        for t in range(w, T):
            # Check if any done in [t-w, t-1] — skip windows spanning boundaries
            if np.any(dones[t - w : t]):
                lyap[t] = lyap[t - 1] if t > w else 0.0
                continue

            s_window = s_proj[t - w : t]
            ns_window = ns_proj[t - w : t]

            ds = s_window - s_window.mean(axis=0)
            dns = ns_window - ns_window.mean(axis=0)

            try:
                reg = 1e-4 * np.eye(dim)
                J = np.linalg.solve(ds.T @ ds + reg, ds.T @ dns).T
                s_vals = np.linalg.svd(J, compute_uv=False)
                lyap[t] = np.log(max(s_vals[0], 1e-10))
            except np.linalg.LinAlgError:
                lyap[t] = 0.0

        # Leading steps have no valid window — mark as NaN for downstream handling.
        lyap[:w] = np.nan
        return lyap

    def score(self, trajectory: Trajectory) -> np.ndarray:
        lyap = self._estimate_local_lyapunov(
            trajectory.states, trajectory.next_states, trajectory.dones
        )
        # Fill leading NaN steps with ID mean so they produce a neutral score of 0.
        lyap = np.where(np.isnan(lyap), self._id_lyapunov_mean, lyap)
        raw = np.abs(lyap - self._id_lyapunov_mean) / self._id_lyapunov_std
        return _episode_aware_smooth(raw, trajectory.dones, self.smooth_window)


# ---------------------------------------------------------------------------
# 7. PEDMDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "pedm",
    metadata={
        "family": "probabilistic_dynamics",
        "paper": "Haider2023",
        "description": (
            "Probabilistic Ensemble Dynamics Model — bootstrapped ensemble of "
            "probabilistic forward-dynamics networks scored by minimum sampled "
            "prediction error"
        ),
    },
)
class PEDMDetector(BaseDetector):
    """Probabilistic Ensemble Dynamics Model (Haider et al. 2023).

    Trains a bootstrapped ensemble of probabilistic neural dynamics models,
    each mapping ``(s, a)`` to a diagonal-Gaussian distribution over the
    next-state delta (PETS, Chua et al. 2018). The per-timestep anomaly score
    follows Haider et al.'s sampling-based similarity measure: draw particles
    from each ensemble member's predictive distribution, compute the mean
    squared prediction error to the observed next state for every particle, and
    use the minimum particle error as the final score:

        z_t = min_{m,k} (1 / |s|) * ||s'_{t+1,m,k} - s_{t+1}||_2^2

    A larger ``z_t`` means the transition is less similar to the fitted
    in-distribution dynamics. Scoring is per transition; no temporal windowing
    is applied. Fitting follows the paper's 90/10 train/validation split by
    default; the validation scores calibrate the detector threshold.
    """

    def __init__(self, n_models: int = 5, hidden: int = 128, epochs: int = 80,
                 lr: float = 1e-3, n_particles: int = 200,
                 score_seed: int = 0, validation_fraction: float = 0.1,
                 threshold_strategy: str = "max", **kwargs):
        super().__init__(**kwargs)
        self.n_models = n_models
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.n_particles = max(1, int(n_particles))
        self.score_seed = int(score_seed)
        self.validation_fraction = float(validation_fraction)
        self.threshold_strategy = threshold_strategy
        self._members = []
        self._stats = None
        self._action_feature_spec = ("continuous", None)

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        self.used_torch_fallback = not _HAS_TORCH

        all_states = np.concatenate([t.states for t in trajectories], axis=0)
        self._action_feature_spec = _infer_action_feature_spec(trajectories)
        raw_actions = np.concatenate(
            [_as_2d_actions(t.actions) for t in trajectories], axis=0
        )
        all_actions = _concat_action_features(trajectories, self._action_feature_spec)
        all_next = np.concatenate([t.next_states for t in trajectories], axis=0)

        X = np.hstack([all_states, all_actions])
        Y = all_next
        train_idx, val_idx = self._train_validation_indices(len(X), seed)

        self._members, self._stats = _train_probabilistic_ensemble(
            X[train_idx], Y[train_idx], self.n_models,
            hidden=self.hidden, epochs=self.epochs,
            lr=self.lr, rng_seed=seed,
        )
        self._is_fitted = True
        validation = Trajectory(
            states=all_states[val_idx],
            actions=raw_actions[val_idx],
            rewards=np.zeros(len(val_idx)),
            next_states=all_next[val_idx],
            dones=np.zeros(len(val_idx), dtype=bool),
        )
        self._calibrate_pedm_threshold([validation])

    def _train_validation_indices(
        self, n: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        indices = np.arange(n)
        if n < 2 or self.validation_fraction <= 0:
            return indices, indices

        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        n_val = int(round(n * self.validation_fraction))
        n_val = max(1, min(n - 1, n_val))
        return perm[n_val:], perm[:n_val]

    def _calibrate_pedm_threshold(self, trajectories: Sequence[Trajectory]) -> None:
        scores = np.concatenate([self.score(t) for t in trajectories])
        strategy = self.threshold_strategy.lower().replace("-", "_")
        if strategy == "mean":
            threshold = float(np.mean(scores))
        elif strategy == "max":
            threshold = float(np.max(scores))
        elif strategy in {"max_1_5", "1_5max", "1.5max"}:
            threshold = 1.5 * float(np.max(scores))
        else:
            raise ValueError(
                "threshold_strategy must be one of: mean, max, max_1_5"
            )
        self._calibrated_threshold = threshold

    def score(self, trajectory: Trajectory) -> np.ndarray:
        T = trajectory.states.shape[0]
        if not self._members or self._stats is None:
            return np.zeros(T)

        actions = _trajectory_action_features(trajectory, self._action_feature_spec)
        X = np.hstack([trajectory.states, actions])

        x_mean, x_std, d_mean, d_std, state_dim = self._stats
        Xn = (X - x_mean) / x_std
        delta = trajectory.next_states - trajectory.states[:, :state_dim]

        rng = np.random.RandomState(self.score_seed)
        scores = np.full(T, np.inf)
        # Cap temporary particle arrays so high-dimensional environments do not
        # allocate the full T x K x D tensor at once.
        denom = max(self.n_particles * state_dim, 1)
        chunk_size = max(1, min(T, 1_000_000 // denom))

        for member in self._members:
            mean, logvar = _predict_probabilistic_net(member, Xn)
            logvar = np.clip(logvar, -10.0, 10.0)
            mean_delta = mean * d_std + d_mean
            std_delta = np.exp(0.5 * logvar) * d_std

            for start in range(0, T, chunk_size):
                end = min(start + chunk_size, T)
                eps = rng.normal(
                    size=(end - start, self.n_particles, state_dim)
                )
                particles = (
                    mean_delta[start:end, None, :]
                    + eps * std_delta[start:end, None, :]
                )
                err = particles - delta[start:end, None, :]
                particle_mse = np.mean(err * err, axis=2)
                scores[start:end] = np.minimum(
                    scores[start:end], particle_mse.min(axis=1)
                )

        return np.nan_to_num(scores, nan=0.0, posinf=1e12, neginf=0.0)


# ---------------------------------------------------------------------------
# 8. AutoencoderDetector
# ---------------------------------------------------------------------------

@Registry.register(
    "detector",
    "autoencoder",
    metadata={
        "family": "reconstruction",
        "description": "Autoencoder reconstruction error on state observations",
    },
)
class AutoencoderDetector(BaseDetector):
    def __init__(
        self,
        latent_dim: Optional[int] = None,
        hidden: int = 64,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 1e-3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._model = None
        self._error_mean = 0.0
        self._error_std = 1.0
        self._state_mean = None
        self._state_std = None

    def _build_and_train(self, data: np.ndarray, seed: int):
        in_dim = data.shape[1]
        latent = self.latent_dim if self.latent_dim is not None else max(2, in_dim // 3)

        if not _HAS_TORCH:
            _warn_torch_fallback("autoencoder")
            # PCA fallback: keep `latent` components
            mean = data.mean(axis=0)
            centered = data - mean
            cov = np.cov(centered.T)
            if cov.ndim == 0:
                cov = np.array([[cov]])
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            idx = np.argsort(-eigenvalues)
            components = eigenvectors[:, idx[:latent]]
            return ('pca', mean, components)

        import torch
        import torch.nn as nn

        torch.manual_seed(seed)

        encoder = nn.Sequential(
            nn.Linear(in_dim, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, latent),
        )
        decoder = nn.Sequential(
            nn.Linear(latent, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, in_dim),
        )
        model = nn.Sequential(encoder, decoder)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)

        X_t = torch.tensor(data, dtype=torch.float32)
        n = len(data)
        model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                batch = perm[i:i + self.batch_size]
                recon = model(X_t[batch])
                loss = ((recon - X_t[batch]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        return ('nn', model)

    def _reconstruct(self, data: np.ndarray) -> np.ndarray:
        """Get reconstructions from the trained model."""
        if self._model[0] == 'pca':
            _, mean, components = self._model
            centered = data - mean
            projected = centered @ components
            return projected @ components.T + mean

        _, model = self._model
        import torch
        with torch.no_grad():
            recon = model(torch.tensor(data, dtype=torch.float32))
            return recon.numpy()

    def fit(self, trajectories: Sequence[Trajectory], **kwargs) -> None:
        seed = kwargs.get("seed", 42)
        self.used_torch_fallback = not _HAS_TORCH
        fit_trajectories, calibration = self._split_fit_calibration(
            trajectories, seed=seed
        )
        all_states = np.concatenate([t.states for t in fit_trajectories], axis=0)

        self._state_mean = all_states.mean(axis=0)
        self._state_std = np.maximum(all_states.std(axis=0), 1e-8)
        normed = (all_states - self._state_mean) / self._state_std

        self._model = self._build_and_train(normed, seed)

        recon = self._reconstruct(normed)
        errors = np.linalg.norm(recon - normed, axis=1)
        self._error_mean = float(errors.mean())
        self._error_std = float(max(errors.std(), 1e-8))
        self._is_fitted = True
        self._calibrate_threshold(calibration)

    def score(self, trajectory: Trajectory) -> np.ndarray:
        normed = (trajectory.states - self._state_mean) / self._state_std
        recon = self._reconstruct(normed)
        errors = np.linalg.norm(recon - normed, axis=1)
        return (errors - self._error_mean) / self._error_std
