# OOD-RL-Bench

A unified benchmark framework for **out-of-distribution detection in reinforcement learning**.

OOD-RL-Bench evaluates anomaly detectors on RL trajectories under a common protocol: detectors are fitted on clean in-distribution rollouts, anomalies are injected either post hoc into recorded trajectories or online into the live environment, and detection quality is scored with **matched-time metrics** that compare anomalous scores against clean scores at the same timesteps — preventing detectors from exploiting natural early-to-late score drift.

## Features

- **8 detectors** spanning distance-based (Mahalanobis, KDE density), reconstruction (autoencoder), dynamics-model (PEDM probabilistic ensemble, ensemble disagreement), statistical (CUSUM, time-series features), and nonlinear-dynamics (Lyapunov divergence) families.
- **9 anomaly injectors** covering sensor, temporal, action, transition, and distributional channels — each with a scalar severity parameter, usable post hoc on recorded trajectories or online in the live environment.
- **Matched-time evaluation protocol** with AUROC, AUPRC, FPR@95TPR, F1, detection delay, temporal AUROC, and segment precision/recall, plus episode-bootstrap confidence intervals.
- **Null-baseline diagnostics**: counterfactual post-onset labels on clean trajectories quantify how much apparent detection is protocol artifact rather than signal.
- **Severity sweeps** over per-injector grids, with per-severity matched-time results.
- **Full provenance**: every full sweep writes human-readable YAML (`results.yaml`, `sweep_results.yaml`, `run_meta.yaml`) recording framework version, dependency versions, seeds, config, device, and policy checkpoint hash. Quick runs write `results.yaml` and `run_meta.yaml`. Every reported number traces to a YAML entry.
- **Registry-based extensibility**: new detectors, injectors, and metrics plug in via a decorator, no framework changes required.

## Installation

```bash
git clone https://github.com/ood-rl-bench/ood-rl-bench
cd ood-rl-bench
pip install -e ".[experiments]"   # torch + gymnasium[box2d], everything for the LunarLander benchmark
```

`pip install -e .` alone installs the core library (numpy/scipy/gymnasium/pyyaml). Without torch, the neural detectors fall back to deterministic RFF/PCA surrogates and warn loudly.

## Quickstart: library

```python
import numpy as np
from ood_rl_bench.core.registry import Registry
from ood_rl_bench.core.base import Trajectory
import ood_rl_bench.detectors   # populates the registry
import ood_rl_bench.anomalies

def random_trajectory(T=200, d=8, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(T, d))
    return Trajectory(states=s, actions=rng.integers(0, 4, T),
                      rewards=rng.normal(size=T), next_states=np.roll(s, -1, 0),
                      dones=np.zeros(T, dtype=bool))

clean = [random_trajectory(seed=i) for i in range(10)]

detector = Registry.create("detector", "mahalanobis_distance")
detector.fit(clean)

injector = Registry.create("anomaly", "gaussian_state_noise", severity=0.5)
corrupted, labels = injector.inject(random_trajectory(seed=99), onset_step=66)

scores = detector.score(corrupted)   # one anomaly score per step
```

## Reproducing the LunarLander benchmark

The `experiments/lunar_lander/` directory contains the full benchmark used in the paper: 8 detectors × 9 anomalies × 5 severities on LunarLander-v3, with a trained DQN policy checkpoint included.

```bash
cd experiments/lunar_lander

python lunar_lander.py --quick   # single severity per anomaly (~minutes)
python lunar_lander.py           # full severity sweep (the paper protocol)

python show_results.py output/latest_hybrid/sweep_results.yaml   # render result tables
```

Anomalies that corrupt observations are injected post hoc into recorded trajectories; actuator and dynamics faults run online in the live environment. Both paths share one detector suite and one calibration set. The detector list, anomaly set, severity grids, and episode counts all live in `lunar_lander.yaml`.

## Repository layout

```
ood_rl_bench/            core library
├── core/                Trajectory/detector/injector/metric contracts,
│                        registry, evaluation protocol, benchmark runner
├── detectors/           8 detector implementations
├── anomalies/           9 anomaly injectors
└── metrics/             8 evaluation metrics
experiments/
└── lunar_lander/        paper benchmark: runner, config, DQN checkpoint,
                         result renderer
docs/                    architecture, detectors, anomalies, protocol
tests/                   behavior tests
```

## Extending

**New detector** — subclass and register; it becomes available by name in configs:

```python
from ood_rl_bench.core.base import BaseDetector
from ood_rl_bench.core.registry import Registry

@Registry.register("detector", "my_detector")
class MyDetector(BaseDetector):
    def fit(self, trajectories, **kwargs): ...
    def score(self, trajectory): ...   # -> np.ndarray of per-step scores
```

**New anomaly** — subclass `BaseAnomalyInjector`, implement `inject(trajectory, onset_step, offset_step=None)` returning the corrupted trajectory and per-step ground-truth labels, and register it the same way. See `docs/ARCHITECTURE.md` for the full contracts.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — framework design and component contracts
- [`docs/DETECTORS.md`](docs/DETECTORS.md) — detector descriptions and assumptions
- [`docs/ANOMALIES.md`](docs/ANOMALIES.md) — anomaly injector families
- [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) — matched-time protocol, null baselines, CIs

## License

Apache-2.0. See [LICENSE](LICENSE).
