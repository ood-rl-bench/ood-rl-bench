# OOD-RL-Bench: Architecture & Code Reference

This document describes the design of OOD-RL-Bench: the core abstractions, the registry system, the experiment configuration, the evaluation protocol, and how data flows through a benchmark run. Detailed, per-implementation references for the anomaly injectors and detectors live in [ANOMALIES.md](ANOMALIES.md) and [DETECTORS.md](DETECTORS.md).

---

## Project Structure

```
ood-rl-bench/
├── pyproject.toml                 # Build config, dependencies, optional extras
├── README.md
├── LICENSE
├── ood_rl_bench/
│   ├── __init__.py                # Package root, version, public API exports
│   ├── core/
│   │   ├── __init__.py            # Re-exports core classes
│   │   ├── registry.py            # Plugin registration system
│   │   ├── base.py                # Abstract interfaces and data containers
│   │   ├── config.py              # Experiment configuration dataclasses
│   │   ├── protocol.py            # Evaluation protocol with statistical testing
│   │   └── benchmark.py           # BenchmarkRunner orchestrator
│   ├── anomalies/
│   │   ├── __init__.py            # Triggers registration of all injectors
│   │   └── injectors.py           # 9 anomaly injection implementations
│   ├── detectors/
│   │   ├── __init__.py            # Triggers registration of all detectors
│   │   └── methods.py             # 8 detector implementations
│   ├── metrics/
│   │   ├── __init__.py            # Triggers registration of all metrics
│   │   └── evaluators.py          # 8 metric implementations
│   ├── environments/
│   │   └── __init__.py            # Reserved for environment wrappers (empty)
│   └── utils/
│       ├── __init__.py
│       └── imports.py             # File-based import helper
├── experiments/
│   └── lunar_lander/              # LunarLander-v3 benchmark scripts + checkpoint
├── docs/                          # This document, ANOMALIES.md, DETECTORS.md
└── tests/test_behaviour.py
```

---

## 1. Package Root

### `ood_rl_bench/__init__.py`

Defines package metadata (`__version__` = `"0.1.0"`, `__author__` = `"OOD-RL-Bench Contributors"`) and re-exports the public API: `Registry`, `BenchmarkRunner`, `BenchmarkConfig`, and `EvaluationProtocol`.

### `ood_rl_bench/core/__init__.py`

Re-exports the core building blocks (`Registry` from `registry.py`; `BaseAnomalyInjector`, `BaseDetector`, `BaseMetric` from `base.py`) so users can write `from ood_rl_bench.core import Registry, BaseDetector`.

---

## 2. Core Module (`ood_rl_bench/core/`)

The core module defines the framework's architecture: data structures, abstract interfaces, the registry system, experiment configuration, evaluation protocol, and the benchmark runner.

### 2.1 `registry.py` — Plugin Registration System

The registry enables extensibility. Any new detector, anomaly, or metric can be added by decorating a class with `@Registry.register(...)`, and the framework discovers it automatically.

#### `RegistryError(Exception)`

Custom exception raised when a component is not found, a category is invalid, or a name is registered twice.

#### `_RegistryStore`

Internal storage for a single component category (e.g., all detectors). Not used directly; it implements `register` (raising `RegistryError` on duplicate names), `get`, `create`, `list_registered`, and `get_metadata`.

#### `Registry`

The public API. All methods are class methods operating on a shared global state: a dict of `_RegistryStore`s keyed by category, with `VALID_CATEGORIES = {"anomaly", "detector", "metric", "environment"}`.

| Method | Description |
|---|---|
| `register(category, name, metadata)` | Returns a decorator that registers the decorated class. If the metadata has no `"description"`, the class docstring is used. Also stamps `_registry_name` and `_registry_category` onto the class |
| `get(category, name)` | Returns the raw class (not instantiated) |
| `create(category, name, **kwargs)` | Instantiates and returns a component |
| `list_registered(category)` | Lists all names in a category |
| `list_all()` | Returns `{category: [names]}` for all populated categories |
| `get_metadata(category, name)` | Returns the metadata dict for a component |
| `reset()` | Clears all registries (used in testing) |

**How registration works:** Importing `ood_rl_bench.anomalies` (or the package root) imports `injectors.py`, which triggers all `@Registry.register(...)` decorators at module load time. The same applies to `detectors/` and `metrics/`. `BenchmarkRunner` additionally re-imports (and, after a `Registry.reset()`, reloads) these modules before a run so the built-ins are always available.

---

### 2.2 `base.py` — Abstract Interfaces and Data Containers

Defines the data structures that flow through the system and the abstract base classes that all pluggable components must implement.

#### Data Classes

##### `Trajectory`

A single RL episode, stored as aligned numpy arrays: `states (T, state_dim)`, `actions` (`(T, action_dim)`, or `(T,)` for discrete actions), `rewards (T,)`, `next_states (T, state_dim)`, boolean `dones (T,)`, and an optional `info` dict. The `length` property returns `len(self.rewards)`; `window(start, end)` returns a new `Trajectory` sliced to `[start, end)` (array-valued `info` entries are sliced too).

##### `DetectionResult`

The output of a detector applied to a single trajectory: per-timestep anomaly `scores` (higher = more anomalous), binary `labels` after thresholding (`scores >= threshold`), the `threshold` used, and a `metadata` dict (e.g. `used_torch_fallback`). The `detection_rate` property returns the fraction of timesteps labeled OOD (`labels.mean()`).

##### `AnomalySpec`

Describes what anomaly was injected and when, used for ground-truth labeling: `name` (registry name), `category` (one of `"state"`, `"action"`, `"reward"`, `"dynamics"`, `"temporal"`), `severity` in [0, 1], `onset_step`, `offset_step` (`None` = persistent), and a `params` dict. `is_active(t)` returns whether the anomaly is active at timestep `t`.

##### `MetricResult`

A single metric evaluation result: `name`, `value`, optional `confidence_interval` tuple, and a `metadata` dict.

#### Abstract Base Classes

##### `BaseAnomalyInjector`

All anomaly injectors inherit from this. An injector takes a clean trajectory and returns a corrupted version with ground-truth labels.

| Method | Abstract? | Description |
|---|---|---|
| `__init__(severity=0.5, seed=42, **kwargs)` | No | Clips severity to [0, 1], stores an RNG seeded with `seed`. Unknown keyword arguments raise `TypeError` so typo'd hyperparameters cannot silently configure a different experiment |
| `inject(trajectory, onset_step, offset_step=None)` | Yes | Returns `(corrupted_trajectory, ground_truth_labels)`. The ground truth is a binary array where 1 = anomalous timestep |
| `get_spec(onset_step=0, offset_step=None)` | Yes | Returns an `AnomalySpec` describing the injection |
| `category` (property) | Yes | Returns the anomaly category string |
| `requires_online_environment` (property) | No | `True` if post-hoc injection into a recorded trajectory would misrepresent the environment dynamics (default `False`). `BenchmarkRunner` skips such injectors; the hybrid experiment runner evaluates them in the live environment |
| `get_log()` | No | Returns list of all `AnomalySpec`s from past injections |

##### `BaseDetector`

All OOD detectors inherit from this. A detector fits on in-distribution data, then scores new trajectories.

| Method | Abstract? | Description |
|---|---|---|
| `__init__(**kwargs)` | No | Sets `_is_fitted = False`, `_calibrated_threshold = None`, `used_torch_fallback = False`. Unknown keyword arguments raise `TypeError` |
| `fit(trajectories, **kwargs)` | Yes | Train/calibrate on a list of ID trajectories. Must set `_is_fitted = True` |
| `score(trajectory)` | Yes | Returns `np.ndarray (T,)` of per-timestep anomaly scores |
| `detect(trajectory, threshold=None)` | No | Calls `score()`, applies a threshold, returns a `DetectionResult` (with `used_torch_fallback` recorded in the metadata when applicable) |
| `_split_fit_calibration(...)` / `_calibrate_threshold(...)` | No | Deterministic trajectory-level 90/10 split: detectors fit on the 90% and store a score percentile of the held-out 10% as `_calibrated_threshold` (default 95th; CUSUM-family detectors use the 80th), so thresholds are not under-set by overfitting to the fitting data |
| `_default_threshold(scores)` | No | Returns `_calibrated_threshold` if it was set during fitting; otherwise falls back to the 95th percentile of the scores being thresholded |
| `is_fitted` (property) | No | Returns `self._is_fitted` |

The `detect()` method is a convenience wrapper: it calls `score()`, determines a threshold (provided, calibrated, or percentile fallback), generates binary labels, and packages everything into a `DetectionResult`.

##### `BaseMetric`

All evaluation metrics inherit from this. Abstract members: `compute(ground_truth, detection_result, trajectory=None)` returning a `MetricResult`, and the `name` property. Optional properties: `requires_trajectory` (whether `compute()` needs the raw trajectory, default `False`) and `higher_is_better` (default `True`).

---

### 2.3 `config.py` — Experiment Configuration

Defines dataclasses for fully specifying a benchmark run. Configurations are JSON-serializable for reproducibility.

##### `AnomalyConfig`

| Field | Default | Description |
|---|---|---|
| `name` | (required) | Registry name of the anomaly injector |
| `severity` | `0.5` | Severity level in [0, 1] |
| `onset_fraction` | `0.5` | Anomaly onset is placed at `onset_fraction * T` |
| `duration_fraction` | `0.5` | Fraction of the *remaining* episode after onset that is corrupted — the window is `[onset, onset + (T - onset) * duration_fraction)`, so it never overruns the episode |
| `params` | `{}` | Extra keyword arguments passed to the injector |

##### `DetectorConfig`

`name` (required registry name), `params` (keyword arguments for the detector constructor, default `{}`), and `threshold` (default `None` = use the detector's calibrated threshold).

##### `MetricConfig`

`names` defaults to `["auroc", "auprc", "fpr_at_95tpr", "detection_delay", "temporal_auroc", "segment_precision", "segment_recall"]`; `confidence_level` defaults to `0.95` and `bootstrap_samples` to `1000`.

##### `BenchmarkConfig`

The top-level configuration that drives an entire experiment.

| Field | Default | Description |
|---|---|---|
| `experiment_name` | `"ood_rl_benchmark"` | Human-readable experiment ID |
| `anomalies` | `[]` | List of `AnomalyConfig` |
| `detectors` | `[]` | List of `DetectorConfig` |
| `metrics` | (default `MetricConfig`) | Metric configuration |
| `n_id_episodes` | `100` | Number of in-distribution episodes |
| `n_ood_episodes` | `100` | Number of out-of-distribution episodes per anomaly |
| `max_episode_steps` | `1000` | Maximum steps per episode |
| `seeds` | `[42, 123, 456, 789, 1024]` | Random seeds for multi-seed evaluation |
| `output_dir` | `"./results"` | Where to save results |
| `save_trajectories` | `False` | Whether to persist raw trajectory data |
| `save_scores` | `True` | Whether to persist detector scores |
| `env_id` | `"HalfCheetah-v4"` | Gymnasium environment ID (any registered ID works; the shipped experiments use LunarLander-v3) |
| `env_params` | `{}` | Extra kwargs for `gymnasium.make()` |
| `policy_path` | `None` | Path to a pretrained policy |
| `policy_type` | `"random"` | Policy type if no path given |

`validate(strict_registry=False)` returns a list of warnings (empty configs, out-of-range fractions, policy inconsistencies) and raises `ValueError` on duplicate anomaly/detector/metric names, since results are pooled by name. With `strict_registry=True`, it also verifies that every configured name exists in the registry, that every `params` key matches a named constructor parameter somewhere in the class's MRO, and flags anomalies that require online environment simulation. `to_dict()`/`from_dict()` and `save(path)`/`load(path)` provide dict and JSON round-tripping.

---

### 2.4 `protocol.py` — Evaluation Protocol

Implements the standardized evaluation pipeline: run detectors on episodes, compute metrics, aggregate across seeds, and perform statistical significance tests.

#### Data Classes

##### `EpisodeEvaluation`

Result of evaluating one detector on one episode: `detector_name`, `anomaly_name`, `seed`, the computed `metrics` dict, plus copies of the episode's `ground_truth`, `scores`, and `labels` arrays (retained so block-bootstrap CIs can be recomputed at the timestep level).

##### `AggregatedResult`

Cross-seed summary for one (detector, anomaly) pair: `metric_means`, `metric_stds` (sample standard deviation, `ddof=1`), `metric_cis` (bootstrap confidence intervals), `n_seeds`, `raw_values` (per-episode values), `raw_by_seed` (per-seed mean of each metric, the input to paired comparisons), and `metric_ci_methods` (which CI method produced each interval).

##### `ScoreTrendProfile`

Some detectors naturally assign higher scores to later parts of an episode even on clean data. `ScoreTrendProfile.fit(detector, trajectories, ...)` estimates that clean per-timestep score trend (mean/std and median/MAD profiles) and derives residual thresholds at a configurable percentile. Its `transform()` method converts a `DetectionResult` into residual scores (`demean`, `zscore`, or `robust_zscore` variants) before metric computation, so detectors cannot exploit episode-phase drift. A transform can be passed into the protocol via the `result_transform` argument.

#### `EvaluationProtocol`

The central evaluator class.

| Method | Description |
|---|---|
| `__init__(metrics, confidence_level=0.95, bootstrap_samples=1000, significance_alpha=None, seed=0)` | Stores the list of `BaseMetric` instances, bootstrap parameters, the significance level (default 0.05, independent of the CI level), and a base seed for reproducible resampling |
| `evaluate_episode(detector, trajectory, ground_truth, ...)` | Runs `detector.detect()` on one trajectory, then delegates to `evaluate_detection_result()`, which optionally applies a score transform, computes all metrics against the ground truth, and returns an `EpisodeEvaluation` |
| `aggregate(evaluations, ci_method="episode", block_length=25)` | Groups `EpisodeEvaluation`s by (detector, anomaly) pair and computes mean/std/CI per metric. With `ci_method="block"`, the threshold-free ranking metrics (`auroc`, `auprc`, `fpr_at_95tpr`) get a moving-block bootstrap over timesteps instead of the episode-level bootstrap |
| `paired_difference_ci(results_a, results_b, metric_name)` | Bootstrap CI on the per-seed paired difference between two detectors |
| `significance_test(results_a, results_b, metric_name)` | Two-sided permutation test comparing two detectors on a given metric. Uses an add-one correction so Monte Carlo p-values are never exactly 0. Returns `{"detector_a", "detector_b", "metric", "observed_diff", "p_value", "significant", "alpha"}` |
| `_bootstrap_ci(values)` | Bootstrap CI by resampling the values array; returns `(nan, nan)` when fewer than two values exist |

All resampling seeds are derived from the configured base seed plus a stable hash of the input data, so results are reproducible while distinct (detector, metric) pairs still get distinct permutations. The end-to-end evaluation flow — detect, compute metrics per episode, aggregate, test significance — is diagrammed in the [Data Flow](#8-data-flow) section.

---

### 2.5 `benchmark.py` — Benchmark Orchestrator

The top-level runner that ties everything together for full experiments with real Gymnasium environments.

#### `BenchmarkReport`

Bundles everything a run produced: the `config`, `aggregated_results`, raw `episode_evaluations`, `significance_tests`, per-phase `timing`, and `metadata` (framework version, evaluation count, skipped anomalies, torch-fallback detectors). `summary_table()` generates a formatted ASCII table grouped by anomaly with one row per detector; `to_dict()` serializes the report; `save(path)` writes it to JSON, replacing non-finite floats (NaN/Inf sentinels) with `null`.

#### `BenchmarkRunner`

| Method | Description |
|---|---|
| `_init_components()` | Ensures the built-in component modules are imported (reloading them if `Registry.reset()` emptied a category), then uses `Registry.create()` to instantiate all detectors, anomaly injectors, and metrics from the config |
| `_make_env_and_policy(seed)` | Creates a Gymnasium environment from `config.env_id`/`config.env_params` and seeds its action space. Only `policy_type="random"` is supported — anything else raises `NotImplementedError`; use an environment-specific entry point (see `experiments/`) for trained policies |
| `_collect_trajectory(env, policy, max_steps, seed)` | Runs one episode: resets env, steps until done or max_steps, returns a `Trajectory` |
| `run()` | Executes the full pipeline: validate the config (strict registry mode), partition out injectors with `requires_online_environment=True` (they are skipped with a warning and recorded under `skipped_anomalies` in the report metadata), then for each seed: (1) collect ID data, (2) fit detectors via `fit(id_trajectories, seed=seed)`, (3) for each anomaly x episode: inject into a fresh trajectory and evaluate all detectors. Finally aggregates, runs pairwise significance tests, saves `<experiment_name>_results.json` and `<experiment_name>_config.json` to `output_dir`, and returns a `BenchmarkReport` |

---

## 3. Anomalies Module (`ood_rl_bench/anomalies/`)

`injectors.py` provides **9 anomaly injectors**, all subclassing `BaseAnomalyInjector` and registered at import time. Each takes a scalar severity in [0, 1] and returns a corrupted trajectory plus a binary ground-truth array. They span four categories: **state** (`gaussian_state_noise`, `state_feature_dropout`, `correlation_break`), **action** (`stuck_actuator`), **dynamics** (`dynamics_scaling`, `action_conditioned_dynamics`, `gradual_drift`), and **temporal** (`regime_switch`, `observation_delay`). Four injectors — `stuck_actuator`, `dynamics_scaling`, `action_conditioned_dynamics`, and `gradual_drift` — report `requires_online_environment=True`: faithfully realizing them requires intervening in a live environment rather than editing a recorded trajectory, so `BenchmarkRunner` skips them and the hybrid experiment runner collects them online. Per-injector semantics, parameters, and severity calibration are documented in [ANOMALIES.md](ANOMALIES.md).

---

## 4. Detectors Module (`ood_rl_bench/detectors/`)

`methods.py` provides **8 detector implementations**, all subclassing `BaseDetector` and registered at import time:

| Family | Detectors |
|---|---|
| Distance / density | `mahalanobis_distance`, `density_kde` |
| Reconstruction | `autoencoder` |
| Dynamics-model ensembles | `ensemble_disagreement`, `pedm` |
| Time-series / change-point | `cusum`, `time_series_features` |
| Physics-informed | `lyapunov_divergence` |

Several detectors train torch MLPs (`ensemble_disagreement`, `pedm`, `autoencoder`). torch is an optional dependency: when it is not installed, these detectors fall back to random-Fourier-feature ridge regression / PCA surrogates and emit a `RuntimeWarning` via `_warn_torch_fallback`, flagging that the results are not comparable to the neural implementations. The fallback is also recorded as `used_torch_fallback` in `DetectionResult` metadata and in the `BenchmarkReport` metadata. All detectors fit on a deterministic 90/10 trajectory split (`_split_fit_calibration`) and calibrate their decision threshold on the held-out 10%. Per-detector theory, parameters, and references are documented in [DETECTORS.md](DETECTORS.md).

---

## 5. Metrics Module (`ood_rl_bench/metrics/`)

`evaluators.py` provides **8 metric implementations**, all subclassing `BaseMetric`. Point-wise classification metrics: `auroc`, `auprc`, `fpr_at_95tpr` (lower is better), `f1_score`. Temporal-aware metrics: `detection_delay` (lower is better), `temporal_auroc` (exponentially weighted toward early detection), `segment_precision`, `segment_recall` (overlap-based segment matching). The ranking metrics (`auroc`, `auprc`, `fpr_at_95tpr`) operate on raw scores and ignore the threshold; the thresholded metrics (`f1_score`, delay, segment metrics) use the binary labels from `DetectionResult`.

---

## 6. Utilities and Environments

### `ood_rl_bench/utils/imports.py`

`load_attr_from_file(module_name, path, attr_name)` loads a single attribute from a Python file under an explicit module name via `importlib` machinery. The experiment scripts use it to load policy network classes from a file path without requiring those files to be importable packages.

### `ood_rl_bench/environments/`

Empty package, reserved for future environment wrappers. The `"environment"` registry category exists for the same purpose.

---

## 7. Experiments (`experiments/lunar_lander/`)

The shipped benchmark for LunarLander-v3. `lunar_lander.py` is the single entry point: it fits the configured detector suite on clean trajectories, runs the anomalies listed in `lunar_lander.yaml` — offline post-hoc injection for recordable anomalies, live-environment collection for injectors with `requires_online_environment=True` — across severity sweeps with one shared detector suite and ID calibration set. Full sweeps write `results.yaml`, `sweep_results.yaml`, and `run_meta.yaml`; quick runs write `results.yaml` and `run_meta.yaml`. Supporting files: `lunar_lander.yaml` (experiment configuration, including the hyperparameters used to train the shipped DQN checkpoint), `network.py` (Q-network definitions), `training_utils.py` (config loading and anomaly-spec helpers), `show_results.py` (renders the YAML result files as formatted tables), and `checkpoints/dqn_flat_best.pt` (the trained DQN policy checkpoint used to collect trajectories).

---

## 8. Data Flow

The complete pipeline from configuration to results:

```
BenchmarkConfig
    │  validate(strict_registry=True) — registry names, constructor
    │  params, duplicates; online-only anomalies flagged
    ▼
BenchmarkRunner._init_components()
    │  Registry.create() instantiates injectors, detectors, metrics
    │  (injectors requiring a live environment are skipped + recorded)
    ▼
Collect ID Trajectories
    │  env.step() loop → Trajectory objects
    ▼
Detector.fit(id_trajectories, seed=seed)
    │  90/10 fit/calibration split; threshold calibrated on holdout
    ▼
For each (anomaly, episode):
    ├── Collect clean trajectory
    ├── AnomalyInjector.inject(traj, onset, offset) → (corrupted, ground_truth)
    └── For each detector:
        ├── EvaluationProtocol.evaluate_episode()
        │   ├── detector.detect(corrupted) → DetectionResult
        │   └── metric.compute(ground_truth, detection_result) → MetricResult
        └── EpisodeEvaluation
            ▼
EvaluationProtocol.aggregate()
    │  Groups by (detector, anomaly); mean, std (ddof=1), bootstrap CI
    ▼
AggregatedResult[]
    ├── significance_test() — permutation tests between detector pairs
    └── BenchmarkReport
        ├── summary_table() — formatted ASCII output
        └── save() — JSON serialization (NaN → null)
```

---

## 9. Design Patterns

### Registry Pattern

The `Registry` class provides a global, category-namespaced store of component classes. Components self-register via decorators at import time. This enables a plugin architecture: users add new detectors by creating a class with `@Registry.register("detector", "my_det")` and importing the module. No central file needs to be edited.

### Strategy + Factory Patterns

`BaseDetector`, `BaseAnomalyInjector`, and `BaseMetric` define interfaces with multiple interchangeable implementations; the framework operates only on the abstract interfaces. `Registry.create(category, name, **kwargs)` instantiates components from their string names and parameters, decoupling configuration (strings in YAML/JSON) from implementation (Python classes).

### Dataclass Configuration

All configuration and result objects are Python dataclasses with `to_dict()`/`from_dict()` methods. This provides JSON/YAML serialization for reproducibility — every experiment is fully specified by its config dict.

### Two-Phase Detection with Held-Out Calibration

Detection follows a fit-then-score pattern:
1. `fit()` learns the ID distribution from training trajectories (offline), splitting off a calibration holdout to set the decision threshold
2. `score()` assigns per-timestep anomaly scores to new trajectories (online)

The `detect()` method in `BaseDetector` wraps `score()` with thresholding to produce binary labels, but the ranking metrics (AUROC, AUPRC, FPR@95TPR) operate on the raw scores, making the threshold irrelevant for those evaluations.

### Fail-Loud Configuration

Base classes reject unknown constructor keyword arguments, config validation raises on duplicate component names, and missing torch triggers explicit fallback warnings — misconfigurations surface immediately instead of silently altering the experiment.

---

## 10. Extending the Framework

### Adding a new detector

```python
import numpy as np
from ood_rl_bench.core.base import BaseDetector
from ood_rl_bench.core.registry import Registry

@Registry.register("detector", "my_detector", metadata={
    "family": "custom",
})
class MyDetector(BaseDetector):
    def __init__(self, window_size: int = 10, **kwargs):
        super().__init__(**kwargs)  # base class rejects unknown kwargs
        self.window_size = window_size

    def fit(self, trajectories, **kwargs):
        # Learn from ID trajectories; optionally calibrate a threshold:
        fit_trajs, calib = self._split_fit_calibration(trajectories)
        # ... fit on fit_trajs ...
        self._is_fitted = True
        self._calibrate_threshold(calib)

    def score(self, trajectory):
        # Return np.ndarray of shape (T,)
        return np.zeros(trajectory.length)
```

### Adding a new anomaly injector

```python
import numpy as np
from ood_rl_bench.core.base import AnomalySpec, BaseAnomalyInjector
from ood_rl_bench.core.registry import Registry

@Registry.register("anomaly", "my_anomaly", metadata={"category": "dynamics"})
class MyAnomaly(BaseAnomalyInjector):
    @property
    def category(self) -> str:
        return "dynamics"

    def inject(self, trajectory, onset_step, offset_step=None):
        end = offset_step if offset_step is not None else trajectory.length
        gt = np.zeros(trajectory.length, dtype=int)
        gt[onset_step:end] = 1
        corrupted = ...  # modify a copy of the trajectory
        return corrupted, gt

    def get_spec(self, onset_step=0, offset_step=None):
        return AnomalySpec(name="my_anomaly", category=self.category,
                           severity=self.severity, onset_step=onset_step,
                           offset_step=offset_step)
```

### Adding a new metric

```python
from ood_rl_bench.core.base import BaseMetric, MetricResult
from ood_rl_bench.core.registry import Registry

@Registry.register("metric", "my_metric")
class MyMetric(BaseMetric):
    @property
    def name(self) -> str:
        return "my_metric"

    def compute(self, ground_truth, detection_result, trajectory=None):
        value = ...  # compute from ground_truth and detection_result.scores
        return MetricResult(name=self.name, value=value)
```
