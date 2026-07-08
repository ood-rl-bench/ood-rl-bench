#!/usr/bin/env python3
"""Display OOD-RL-Bench results from YAML files.

Reads results.yaml or sweep_results.yaml and prints formatted tables
matching the benchmark's live output. When residual trend-corrected
metric blocks are present, those corrected fields are rendered by
default while the raw metrics remain available in the YAML.

If a run_meta.yaml exists alongside the results file, it prints the
run header (environment, device, timing, config) first.

Usage:
    python3 show_results.py output/latest/results.yaml
    python3 show_results.py output/latest/sweep_results.yaml
    python3 show_results.py --runner-output output/latest/sweep_results.yaml
    python3 show_results.py output/20260401_153000_sweep/sweep_results.yaml
    python3 show_results.py lunar_lander_results.yaml
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import yaml


# ── Display helpers ────────────────────────────────────────────────────

def _print_header(meta: dict, data: dict):
    """Print the run header from metadata and/or result data."""
    env = meta.get("environment") or data.get("environment", "Unknown")
    mode = meta.get("mode", "unknown")
    version = meta.get("framework_version") or data.get("version", "?")

    print("=" * 90)
    print(f"  OOD-RL-Bench Results — {env}")
    print("=" * 90)

    if meta:
        ts = meta.get("timestamp_utc", "")
        wall = meta.get("wall_time_seconds")
        device = meta.get("device", "")
        git = meta.get("git_hash", "")
        hostname = meta.get("hostname", "")
        cfg = meta.get("config", {})
        n_det = cfg.get("n_detectors") or data.get("n_detectors", "?")
        n_id = cfg.get("n_id_trajectories") or data.get("n_id_trajectories", "?")
        n_ood = cfg.get("n_ood_episodes") or data.get("n_ood_episodes", "?")
        n_steps = cfg.get("n_steps") or data.get("n_steps", "?")

        print(f"\n  Timestamp:   {ts}")
        print(f"  Mode:        {mode}")
        print(f"  Version:     {version}")
        if device:
            print(f"  Device:      {device}")
        if hostname:
            print(f"  Host:        {hostname}")
        if git and git != "unknown":
            print(f"  Git:         {git}")
        print(f"  ID trajs:    {n_id}")
        print(f"  OOD eps:     {n_ood}")
        print(f"  Steps/ep:    {n_steps}")
        print(f"  Detectors:   {n_det}")
        if wall is not None:
            mins = wall / 60
            print(f"  Wall time:   {wall:.1f}s ({mins:.1f}min)")
    else:
        # Minimal header from data only
        n_det = data.get("n_detectors", "?")
        n_anom = data.get("n_anomalies", "?")
        policy = data.get("policy", "")
        print(f"\n  Version:     {version}")
        print(f"  Policy:      {policy}")
        print(f"  Detectors:   {n_det}")
        print(f"  Anomalies:   {n_anom}")

    print()


def _has_matched_time_metrics(data: dict) -> bool:
    """Return True when results contain matched-time clean-vs-anomaly metric blocks."""
    for row in data.get("results", []):
        if row.get("matched_time_metrics"):
            return True
    for severity_rows in data.get("sweep", {}).values():
        for entry in severity_rows or []:
            if entry.get("matched_time_metrics"):
                return True
    return False


def _preferred_source_name(data: dict) -> str | None:
    """Name the preferred metric block present in the file, if any."""
    if _has_matched_time_metrics(data):
        return "matched-time"
    for row in data.get("results", []):
        if row.get("detrended_metrics"):
            return "trend-corrected"
    for severity_rows in data.get("sweep", {}).values():
        for entry in severity_rows or []:
            if entry.get("detrended_metrics"):
                return "trend-corrected"
    return None


def _preferred_metric_names_from_result_row(row: dict) -> set:
    """Metric names the row's preferred (matched-time/detrended) block provides."""
    preferred = row.get("matched_time_metrics") or row.get("detrended_metrics") or {}
    return set(preferred)


def _preferred_metric_names_from_sweep_entry(entry: dict, detector: str) -> set:
    """Metric names the entry's preferred block provides for one detector."""
    preferred = (
        entry.get("matched_time_metrics", {}).get(detector)
        or entry.get("detrended_metrics", {}).get(detector)
        or {}
    )
    return set(preferred)


def _variant_label(source: str | None, preferred_flags: list) -> str:
    """Describe which metric variant a summary or ranking uses."""
    if not source or not preferred_flags or not any(preferred_flags):
        return "raw"
    if all(preferred_flags):
        return source
    return f"{source} where available, else raw"


def _section_tag(metric_name: str, preferred_names: set, source: str | None) -> str:
    """Suffix for a table section title stating the metric's provenance."""
    if not source:
        return ""
    return f" ({source})" if metric_name in preferred_names else " (raw)"


def _metrics_from_result_row(row: dict) -> dict:
    """Prefer matched-time metrics, falling back per metric for compatibility."""
    base = row.get("metrics", {})
    preferred = row.get("matched_time_metrics") or row.get("detrended_metrics") or {}
    return {**base, **preferred}


def _metrics_from_sweep_entry(entry: dict, detector: str) -> dict:
    """Prefer matched-time metrics, falling back per metric for compatibility."""
    base = entry.get("detectors", {}).get(detector, {})
    preferred = (
        entry.get("matched_time_metrics", {}).get(detector)
        or entry.get("detrended_metrics", {}).get(detector)
        or {}
    )
    return {**base, **preferred}


def _metric_mean(metrics: dict, metric_name: str) -> float:
    """Return a metric mean from a serialized metric block."""
    value = metrics.get(metric_name, {})
    if isinstance(value, dict):
        return float(value.get("mean", 0.0) or 0.0)
    return float(value or 0.0)


def _metric_std(metrics: dict, metric_name: str) -> float:
    """Return a metric standard deviation from a serialized metric block."""
    value = metrics.get(metric_name, {})
    if isinstance(value, dict):
        return float(value.get("std", 0.0) or 0.0)
    return 0.0


def _detector_order_by_section(
    severity_entries: list[dict],
    section_name: str,
    metric_name: str,
) -> list[str]:
    """Order detectors like the live runner: by mean metric across severities."""
    detector_names = sorted(
        {
            detector_name
            for entry in severity_entries
            for detector_name in entry.get(section_name, {})
        }
    )

    def _detector_mean(detector_name: str) -> float:
        vals = [
            _metric_mean(entry.get(section_name, {}).get(detector_name, {}), metric_name)
            for entry in severity_entries
            if detector_name in entry.get(section_name, {})
        ]
        return float(np.mean(vals)) if vals else 0.0

    detector_names.sort(key=_detector_mean, reverse=True)
    return detector_names


def _print_metric_sweep_table_from_section(
    title: str,
    severity_entries: list[dict],
    section_name: str,
    metric_name: str,
    value_format: str,
    detector_names: list[str],
) -> None:
    """Print one runner-style sweep table from a serialized metric section."""
    severities = [entry.get("severity", "?") for entry in severity_entries]
    severity_headers = "".join(
        f" {'s=' + str(severity):>9}" for severity in severities
    )

    print(f"\n  {title}")
    print(f"  {'Detector':<28}{severity_headers}  {'mean':>7}")
    print("  " + "─" * (28 + 10 * len(severities) + 8))

    for detector_name in detector_names:
        row = f"  {detector_name:<28}"
        vals = []
        for entry in severity_entries:
            metrics = entry.get(section_name, {}).get(detector_name, {})
            value = _metric_mean(metrics, metric_name)
            vals.append(value)
            row += f" {value:{value_format}}"
        if metric_name == "detection_delay":
            row += f"  {np.mean(vals):>6.1f}"
        else:
            row += f"  {np.mean(vals):>6.3f}"
        print(row)


def _print_runner_raw_sweep_tables(severity_entries: list[dict]) -> None:
    """Print the raw sweep tables emitted by lunar_lander.py."""
    if not severity_entries:
        return

    detector_names = _detector_order_by_section(
        severity_entries,
        "detectors",
        "auroc",
    )
    _print_metric_sweep_table_from_section(
        "AUROC",
        severity_entries,
        "detectors",
        "auroc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Detection Delay (steps)",
        severity_entries,
        "detectors",
        "detection_delay",
        ">9.1f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "FPR @ 95% TPR",
        severity_entries,
        "detectors",
        "fpr_at_95tpr",
        ">9.3f",
        detector_names,
    )


def _print_runner_corrected_sweep_tables(
    anom_name: str,
    severity_entries: list[dict],
) -> None:
    """Print corrected sweep tables in lunar_lander.py's live format."""
    detector_names = _detector_order_by_section(
        severity_entries,
        "detrended_metrics",
        "auroc",
    )
    if not detector_names:
        return

    print(f"\n  Corrected metrics for {anom_name} (clean time-profile residual)")
    _print_metric_sweep_table_from_section(
        "Corrected AUROC",
        severity_entries,
        "detrended_metrics",
        "auroc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Corrected AUPRC",
        severity_entries,
        "detrended_metrics",
        "auprc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Corrected Detection Delay (steps)",
        severity_entries,
        "detrended_metrics",
        "detection_delay",
        ">9.1f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Corrected FPR @ 95% TPR",
        severity_entries,
        "detrended_metrics",
        "fpr_at_95tpr",
        ">9.3f",
        detector_names,
    )


def _print_runner_matched_time_sweep_tables(
    anom_name: str,
    severity_entries: list[dict],
) -> None:
    """Print matched-time sweep tables in lunar_lander.py's live format."""
    detector_names = _detector_order_by_section(
        severity_entries,
        "matched_time_metrics",
        "auroc",
    )
    if not detector_names:
        return

    print(f"\n  Matched-time metrics for {anom_name} (raw OOD vs same-time clean)")
    _print_metric_sweep_table_from_section(
        "Matched-time AUROC",
        severity_entries,
        "matched_time_metrics",
        "auroc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Matched-time AUPRC",
        severity_entries,
        "matched_time_metrics",
        "auprc",
        ">9.3f",
        detector_names,
    )
    _print_metric_sweep_table_from_section(
        "Matched-time FPR @ 95% TPR",
        severity_entries,
        "matched_time_metrics",
        "fpr_at_95tpr",
        ">9.3f",
        detector_names,
    )


def _print_runner_style_sweep_tables(data: dict, results_path: Path) -> None:
    """Print sweep output in the same table layout as lunar_lander.py."""
    sweep = data.get("sweep", {})
    if not sweep:
        print("  No sweep data found.")
        return

    total_conditions = data.get("total_conditions")
    if total_conditions is None:
        total_conditions = sum(len(entries or []) for entries in sweep.values())

    print(f"  Output directory: {results_path.parent}")
    print(f"\n[4] HYBRID SEVERITY SWEEP ({total_conditions} conditions)")
    print("-" * 72)

    for anom_name, severity_entries in sweep.items():
        execution_mode = "unknown"
        if severity_entries:
            execution_mode = severity_entries[0].get("execution_mode", "unknown")

        print(f"\n  ══ {anom_name} ({execution_mode}) ══")
        print("  Raw metrics")
        _print_runner_raw_sweep_tables(severity_entries)
        _print_runner_corrected_sweep_tables(anom_name, severity_entries)
        _print_runner_matched_time_sweep_tables(anom_name, severity_entries)
        print()


def _display_mode(mode: str) -> str:
    """Use the live quick-run labels for serialized execution modes."""
    return {
        "offline_posthoc": "offline",
        "online_live": "online",
        "online_required": "online",
    }.get(mode, mode or "unknown")


def _print_runner_raw_single_table(rows: list[dict]) -> None:
    """Print the raw single-severity table emitted by lunar_lander.py."""
    key_metrics = ["auroc", "fpr_at_95tpr", "detection_delay", "temporal_auroc"]
    rows = sorted(
        rows,
        key=lambda row: _metric_mean(row.get("metrics", {}), "auroc"),
        reverse=True,
    )

    header = f"  {'Detector':<28}  {'clean_fpr':>9}"
    for metric_name in key_metrics:
        header += f" {metric_name:>16}"
    print(header)
    print("  " + "─" * (38 + 16 * len(key_metrics)))

    for row_data in rows:
        clean_fpr = (
            row_data.get("null_baseline", {}).get("clean_detection_rate", 0.0)
            or 0.0
        )
        row = f"  {row_data.get('detector', 'unknown'):<28}  {clean_fpr:>8.3f} "
        metrics = row_data.get("metrics", {})
        for metric_name in key_metrics:
            mean = _metric_mean(metrics, metric_name)
            std = _metric_std(metrics, metric_name)
            row += f" {mean:>7.3f}±{std:<6.3f}"
        print(row)


def _print_runner_corrected_single_table(rows: list[dict]) -> None:
    """Print the corrected single-severity table emitted by lunar_lander.py."""
    key_metrics = ["auroc", "auprc", "fpr_at_95tpr", "detection_delay"]
    rows = sorted(
        rows,
        key=lambda row: _metric_mean(row.get("detrended_metrics", {}), "auroc"),
        reverse=True,
    )

    print("  Corrected metrics (clean time-profile residual)")
    header = f"  {'Detector':<28}"
    for metric_name in key_metrics:
        header += f" {metric_name:>16}"
    print(header)
    print("  " + "─" * (28 + 17 * len(key_metrics)))

    for row_data in rows:
        row = f"  {row_data.get('detector', 'unknown'):<28}"
        metrics = row_data.get("detrended_metrics", {})
        for metric_name in key_metrics:
            mean = _metric_mean(metrics, metric_name)
            std = _metric_std(metrics, metric_name)
            row += f" {mean:>7.3f}±{std:<6.3f}"
        print(row)


def _print_runner_style_single_tables(data: dict, results_path: Path) -> None:
    """Print single-severity output in the same table layout as the live runner."""
    results = data.get("results", [])
    if not results:
        print("  No results found.")
        return

    print(f"  Output directory: {results_path.parent}")

    mode_order = ["offline_posthoc", "online_live", "online_required"]
    seen_modes = {row.get("execution_mode", "unknown") for row in results}
    ordered_modes = [mode for mode in mode_order if mode in seen_modes]
    ordered_modes.extend(sorted(seen_modes - set(ordered_modes)))

    section_numbers = {
        "offline_posthoc": 4,
        "online_live": 5,
        "online_required": 5,
    }
    section_titles = {
        "offline_posthoc": "OFFLINE POST-HOC EVALUATION",
        "online_live": "ONLINE LIVE EVALUATION",
        "online_required": "ONLINE LIVE EVALUATION",
    }

    for mode in ordered_modes:
        mode_rows = [row for row in results if row.get("execution_mode") == mode]
        if not mode_rows:
            continue
        section_number = section_numbers.get(mode, 4)
        section_title = section_titles.get(mode, f"{_display_mode(mode).upper()} EVALUATION")
        print(f"\n[{section_number}] {section_title}")
        print("-" * 72)

        anomalies = []
        for row in mode_rows:
            anomaly = row.get("anomaly", "unknown")
            if anomaly not in anomalies:
                anomalies.append(anomaly)

        for anom_name in anomalies:
            anom_rows = [row for row in mode_rows if row.get("anomaly") == anom_name]
            severity = anom_rows[0].get("severity") if anom_rows else None
            severity_suffix = f" (severity={severity})" if severity is not None else ""
            print(
                f"\n  ── {anom_name} {_display_mode(mode)}{severity_suffix} ──"
            )
            print("  Raw metrics")
            _print_runner_raw_single_table(anom_rows)
            _print_runner_corrected_single_table(anom_rows)


def _print_single_severity_tables(data: dict):
    """Print tables for single-severity results.yaml format."""
    results = data.get("results", [])
    if not results:
        print("  No results found.")
        return

    # Collect unique anomalies and detectors preserving order
    anomalies = []
    detectors = []
    for r in results:
        if r["anomaly"] not in anomalies:
            anomalies.append(r["anomaly"])
        if r["detector"] not in detectors:
            detectors.append(r["detector"])

    # Build lookup
    lookup = {}
    for r in results:
        lookup[(r["detector"], r["anomaly"])] = r

    key_metrics = ["auroc", "auprc", "fpr_at_95tpr", "detection_delay", "temporal_auroc"]

    preferred_source = _preferred_source_name(data)
    if preferred_source:
        print(
            f"  Columns marked * use {preferred_source} metrics; "
            "unmarked columns are raw.\n"
        )

    # Per-anomaly tables (same format as --quick output)
    for anom in anomalies:
        print(f"  ── {anom} ──")

        starred = set()
        for det in detectors:
            row_data = lookup.get((det, anom))
            if row_data:
                starred |= _preferred_metric_names_from_result_row(row_data)

        header = f"  {'Detector':<28}"
        for mn in key_metrics:
            label = f"{mn}*" if mn in starred else mn
            header += f" {label:>16}"
        print(header)
        print("  " + "─" * (28 + 16 * len(key_metrics)))

        # Sort detectors by AUROC descending for this anomaly
        scored = []
        for det in detectors:
            row_data = lookup.get((det, anom))
            if row_data:
                scored.append((det, _metrics_from_result_row(row_data)))
        scored.sort(key=lambda x: x[1].get("auroc", {}).get("mean", 0), reverse=True)

        for det, metrics in scored:
            row = f"  {det:<28}"
            for mn in key_metrics:
                mean = metrics.get(mn, {}).get("mean", 0.0)
                std = metrics.get(mn, {}).get("std", 0.0)
                row += f" {mean:>7.3f}±{std:<6.3f}"
            print(row)
        print()

    # Overall summary tables (one per metric)
    for metric_name, metric_label in [("auroc", "AUROC"), ("auprc", "AUPRC")]:
        variant = _variant_label(
            preferred_source,
            [
                metric_name in _preferred_metric_names_from_result_row(r)
                for r in results
            ],
        )
        print(f"  ══ Overall {metric_label} Summary ({variant} metrics) ══\n")
        anom_headers = "".join(f" {a[:11]:>12}" for a in anomalies)
        print(f"  {'Detector':<28}{anom_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 13 * len(anomalies) + 8))

        det_means = {}
        for det in detectors:
            row = f"  {det:<28}"
            vals = []
            for anom in anomalies:
                row_data = lookup.get((det, anom))
                m = _metrics_from_result_row(row_data) if row_data else {}
                v = m[metric_name]["mean"] if m and metric_name in m else 0.0
                vals.append(v)
                row += f" {v:>12.3f}"
            mean_v = np.mean(vals)
            det_means[det] = mean_v
            row += f"  {mean_v:>6.3f}"
            print(row)

        ranked = sorted(det_means.items(), key=lambda x: x[1], reverse=True)
        print(f"\n  {metric_label} Ranking: ", end="")
        print(", ".join(f"{d} ({v:.3f})" for d, v in ranked[:5]))
        if len(ranked) > 5:
            print(f"           ... and {len(ranked) - 5} more")
        print()


def _print_sweep_tables(data: dict):
    """Print tables for sweep_results.yaml format."""
    sweep = data.get("sweep", {})
    if not sweep:
        print("  No sweep data found.")
        return

    total_conditions = data.get("total_conditions", "?")
    n_anomalies = len(sweep)
    first_anom = next(iter(sweep.values()))
    n_severities = len(first_anom) if first_anom else 0
    if first_anom:
        first_entry = first_anom[0]
        n_detectors = len(
            set(first_entry.get("detectors", {}))
            | set(first_entry.get("detrended_metrics", {}))
            | set(first_entry.get("matched_time_metrics", {}))
        )
    else:
        n_detectors = "?"

    detector_results = n_anomalies * n_severities * n_detectors if isinstance(n_detectors, int) else "?"
    print(
        f"  Sweep: {n_anomalies} anomalies × {n_severities} severities × {n_detectors} detectors "
        f"= {total_conditions} severity cells / {detector_results} detector results\n"
    )

    preferred_source = _preferred_source_name(data)
    if preferred_source:
        print(
            f"  Table sections labeled ({preferred_source}) use that metric "
            "block; sections labeled (raw) use uncorrected metrics.\n"
        )

    # Per-anomaly tables
    for anom_name, sev_entries in sweep.items():
        severities = [e["severity"] for e in sev_entries]

        # Collect detector names
        det_names = set()
        for entry in sev_entries:
            det_names.update(entry.get("detectors", {}).keys())

        # Sort by mean AUROC across severities
        def _det_mean(dname):
            vals = []
            for entry in sev_entries:
                dm = _metrics_from_sweep_entry(entry, dname)
                auroc = dm.get("auroc", {}).get("mean", 0.0)
                vals.append(auroc)
            return np.mean(vals) if vals else 0.0

        det_names = sorted(det_names, key=_det_mean, reverse=True)

        # Build lookup: (detector, severity_index) -> metrics dict
        lookup = {}
        for si, entry in enumerate(sev_entries):
            det_keys = set(entry.get("detectors", {})) | set(entry.get("detrended_metrics", {}))
            det_keys |= set(entry.get("matched_time_metrics", {}))
            for dname in det_keys:
                lookup[(dname, si)] = _metrics_from_sweep_entry(entry, dname)

        print(f"  ══ {anom_name} ══")

        starred = set()
        for entry in sev_entries:
            for dname in det_names:
                starred |= _preferred_metric_names_from_sweep_entry(entry, dname)

        sev_headers = "".join(f" {'s=' + str(s):>9}" for s in severities)

        # AUROC
        print(f"\n  AUROC{_section_tag('auroc', starred, preferred_source)}")
        print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 10 * len(severities) + 8))
        for dname in det_names:
            row = f"  {dname:<28}"
            vals = []
            for si in range(len(severities)):
                m = lookup.get((dname, si), {})
                v = m.get("auroc", {}).get("mean", 0.0)
                vals.append(v)
                row += f" {v:>9.3f}"
            row += f"  {np.mean(vals):>6.3f}"
            print(row)

        # AUPRC
        print(f"\n  AUPRC{_section_tag('auprc', starred, preferred_source)}")
        print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 10 * len(severities) + 8))
        for dname in det_names:
            row = f"  {dname:<28}"
            vals = []
            for si in range(len(severities)):
                m = lookup.get((dname, si), {})
                v = m.get("auprc", {}).get("mean", 0.0)
                vals.append(v)
                row += f" {v:>9.3f}"
            row += f"  {np.mean(vals):>6.3f}"
            print(row)

        # Detection Delay
        print(
            "\n  Detection Delay (steps)"
            f"{_section_tag('detection_delay', starred, preferred_source)}"
        )
        print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 10 * len(severities) + 8))
        for dname in det_names:
            row = f"  {dname:<28}"
            vals = []
            for si in range(len(severities)):
                m = lookup.get((dname, si), {})
                v = m.get("detection_delay", {}).get("mean", 0.0)
                vals.append(v)
                row += f" {v:>9.1f}"
            row += f"  {np.mean(vals):>6.1f}"
            print(row)

        # FPR@95TPR
        print(
            "\n  FPR @ 95% TPR"
            f"{_section_tag('fpr_at_95tpr', starred, preferred_source)}"
        )
        print(f"  {'Detector':<28}{sev_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 10 * len(severities) + 8))
        for dname in det_names:
            row = f"  {dname:<28}"
            vals = []
            for si in range(len(severities)):
                m = lookup.get((dname, si), {})
                v = m.get("fpr_at_95tpr", {}).get("mean", 0.0)
                vals.append(v)
                row += f" {v:>9.3f}"
            row += f"  {np.mean(vals):>6.3f}"
            print(row)

        print()

    # Overall cross-anomaly summary at highest severity (AUROC then AUPRC)
    anom_names = list(sweep.keys())
    anom_headers = "".join(f" {a[:11]:>12}" for a in anom_names)
    all_dets = set()
    for entries in sweep.values():
            if entries:
                all_dets.update(entries[-1].get("detectors", {}).keys())
                all_dets.update(entries[-1].get("detrended_metrics", {}).keys())
                all_dets.update(entries[-1].get("matched_time_metrics", {}).keys())

    for metric_name, metric_label in [("auroc", "AUROC"), ("auprc", "AUPRC")]:
        variant = _variant_label(
            preferred_source,
            [
                any(
                    metric_name
                    in _preferred_metric_names_from_sweep_entry(entries[-1], dname)
                    for dname in all_dets
                )
                for entries in sweep.values()
                if entries
            ],
        )
        print(
            f"  ══ Overall {metric_label} at Maximum Severity "
            f"({variant} metrics) ══\n"
        )

        def _overall_mean(dname, mn=metric_name):
            vals = []
            for entries in sweep.values():
                if entries:
                    m = _metrics_from_sweep_entry(entries[-1], dname)
                    vals.append(m.get(mn, {}).get("mean", 0.0))
            return np.mean(vals) if vals else 0.0

        ordered = sorted(all_dets, key=_overall_mean, reverse=True)

        print(f"  {'Detector':<28}{anom_headers}  {'mean':>7}")
        print("  " + "─" * (28 + 13 * len(anom_names) + 8))

        for dname in ordered:
            row = f"  {dname:<28}"
            vals = []
            for anom in anom_names:
                entries = sweep[anom]
                if entries:
                    m = _metrics_from_sweep_entry(entries[-1], dname)
                    v = m.get(metric_name, {}).get("mean", 0.0)
                else:
                    v = 0.0
                vals.append(v)
                row += f" {v:>12.3f}"
            row += f"  {np.mean(vals):>6.3f}"
            print(row)

        print()


# ── Main ───────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display OOD-RL-Bench results from results.yaml or sweep_results.yaml.",
    )
    parser.add_argument(
        "results_path",
        type=Path,
        help="Path to results.yaml or sweep_results.yaml.",
    )
    parser.add_argument(
        "--runner-output",
        "--live-output",
        dest="runner_output",
        action="store_true",
        help=(
            "Render the raw, corrected, and matched-time result table sections "
            "in the same layout printed by lunar_lander.py."
        ),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    results_path = args.results_path
    if not results_path.exists():
        print(f"ERROR: File not found: {results_path}", file=sys.stderr)
        sys.exit(1)

    # Load results
    with open(results_path) as f:
        data = yaml.safe_load(f)

    if data is None:
        print(f"ERROR: Empty or invalid YAML: {results_path}", file=sys.stderr)
        sys.exit(1)

    # Try to load run_meta.yaml from the same directory
    meta_path = results_path.parent / "run_meta.yaml"
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            try:
                meta = yaml.safe_load(f) or {}
            except yaml.YAMLError:
                # Ignore unsupported Python-specific tags rather than invoking
                # PyYAML's object-construction loaders on result metadata.
                f.seek(0)
                try:
                    meta = yaml.load(f, Loader=yaml.BaseLoader) or {}
                except Exception:
                    meta = {}  # give up on metadata, still show results

    # Detect format: sweep vs single-severity
    is_sweep = "sweep" in data

    if args.runner_output:
        if is_sweep:
            _print_runner_style_sweep_tables(data, results_path)
        else:
            _print_runner_style_single_tables(data, results_path)
        return

    _print_header(meta, data)

    preferred_source = _preferred_source_name(data)
    if preferred_source:
        print(f"  Metric view: {preferred_source} metrics preferred when available;")
        print("  column/section labels below mark each metric's provenance.")
        print("  Raw metric blocks remain in the YAML.\n")

    if is_sweep:
        _print_sweep_tables(data)
    else:
        _print_single_severity_tables(data)

    print("=" * 90)


if __name__ == "__main__":
    main()
