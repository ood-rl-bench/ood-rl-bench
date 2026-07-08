"""Shared helpers for the benchmark entry scripts.

Config loading and anomaly-spec utilities used by the
benchmark script (``lunar_lander.py``).
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import yaml

_BENCH_DIR = Path(__file__).resolve().parent


def load_env_config(env_name: str) -> dict:
    """Load the YAML config for a benchmark environment.

    The config file lives next to the per-env benchmark entry script,
    e.g. ``lunar_lander.yaml`` for ``env_name="lunar_lander"``.
    """
    config_path = _BENCH_DIR / f"{env_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Expected a YAML next to the benchmark entry script."
        )
    with open(config_path) as f:
        return yaml.safe_load(f)


def anomaly_configs_to_tuples(configs_list: list) -> list:
    """Convert YAML list-of-dicts to the (name, params) tuple format used
    by the benchmark entry scripts' `for anom_name, params in ...` loops.
    """
    out = []
    for item in configs_list:
        item = dict(item)
        name = item.pop("name")
        out.append((name, item))
    return out


def anomaly_requires_online_environment(
    name: str,
    params: Optional[dict] = None,
    severity: float = 0.5,
) -> bool:
    """Return whether an anomaly is unsafe to inject into an offline log."""
    from ood_rl_bench.core.registry import Registry

    params = dict(params or {})
    injector = Registry.create("anomaly", name, severity=severity, **params)
    return bool(getattr(injector, "requires_online_environment", False))
