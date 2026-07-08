from __future__ import annotations
from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from ood_rl_bench.core.base import (
    BaseDetector,
    BaseMetric,
    DetectionResult,
    MetricResult,
    Trajectory,
)


@dataclass
class EpisodeEvaluation:
    detector_name: str
    anomaly_name: str
    seed: int
    metrics: Dict[str, MetricResult]
    ground_truth: Optional[np.ndarray] = None
    scores: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None


@dataclass
class AggregatedResult:
    detector_name: str
    anomaly_name: str
    metric_means: Dict[str, float]
    metric_stds: Dict[str, float]
    metric_cis: Dict[str, Tuple[float, float]]
    n_seeds: int
    raw_values: Dict[str, List[float]]
    raw_by_seed: Dict[str, Dict[int, float]]
    metric_ci_methods: Dict[str, str]


@dataclass
class ScoreTrendProfile:
    """Clean per-timestep score profile for removing episode-phase drift.

    Some detectors naturally assign higher scores to later parts of an
    episode, even on clean trajectories. This profile estimates that clean
    time trend and converts detector scores into residual scores before metric
    computation.
    """

    mean_scores: np.ndarray
    std_scores: np.ndarray
    median_scores: np.ndarray
    mad_scores: np.ndarray
    thresholds: Dict[str, float]
    percentile: float
    n_trajectories: int
    n_threshold_trajectories: int
    n_scores: int
    scale_floor: float

    @classmethod
    def fit(
        cls,
        detector: BaseDetector,
        trajectories: Sequence[Trajectory],
        threshold_trajectories: Optional[Sequence[Trajectory]] = None,
        percentile: float = 95.0,
        scale_floor: float = 1e-6,
    ) -> "ScoreTrendProfile":
        score_arrays = [
            np.asarray(detector.score(trajectory), dtype=float)
            for trajectory in trajectories
        ]
        if not score_arrays:
            return cls(
                mean_scores=np.array([0.0], dtype=float),
                std_scores=np.array([1.0], dtype=float),
                median_scores=np.array([0.0], dtype=float),
                mad_scores=np.array([1.0], dtype=float),
                thresholds={
                    "demean": 0.0,
                    "zscore": 0.0,
                    "robust_zscore": 0.0,
                },
                percentile=float(percentile),
                n_trajectories=0,
                n_threshold_trajectories=0,
                n_scores=0,
                scale_floor=float(scale_floor),
            )

        max_len = max(len(scores) for scores in score_arrays)
        padded = np.full((len(score_arrays), max_len), np.nan, dtype=float)
        for row, scores in enumerate(score_arrays):
            padded[row, : len(scores)] = scores

        mean_scores = np.nanmean(padded, axis=0)
        mean_scores = np.where(np.isfinite(mean_scores), mean_scores, 0.0)
        std_scores = np.nanstd(padded, axis=0)
        std_scores = np.where(np.isfinite(std_scores), std_scores, 1.0)
        std_scores = np.maximum(std_scores, float(scale_floor))
        median_scores = np.nanmedian(padded, axis=0)
        median_scores = np.where(np.isfinite(median_scores), median_scores, 0.0)
        mad_scores = np.nanmedian(np.abs(padded - median_scores), axis=0) * 1.4826
        mad_scores = np.where(np.isfinite(mad_scores), mad_scores, 1.0)
        mad_scores = np.maximum(mad_scores, float(scale_floor))

        threshold_score_arrays = (
            [
                np.asarray(detector.score(trajectory), dtype=float)
                for trajectory in threshold_trajectories
            ]
            if threshold_trajectories is not None
            else score_arrays
        )
        if not threshold_score_arrays:
            threshold_score_arrays = score_arrays
        thresholds = {}
        for variant in ("demean", "zscore", "robust_zscore"):
            residuals = np.concatenate(
                [
                    _transform_scores_for_length(
                        scores,
                        mean_scores,
                        std_scores,
                        median_scores,
                        mad_scores,
                        variant=variant,
                        alignment="absolute",
                    )
                    for scores in threshold_score_arrays
                ]
            )
            finite = residuals[np.isfinite(residuals)]
            thresholds[variant] = (
                float(np.percentile(finite, percentile)) if finite.size else 0.0
            )

        return cls(
            mean_scores=mean_scores,
            std_scores=std_scores,
            median_scores=median_scores,
            mad_scores=mad_scores,
            thresholds=thresholds,
            percentile=float(percentile),
            n_trajectories=len(score_arrays),
            n_threshold_trajectories=len(threshold_score_arrays),
            n_scores=int(sum(len(scores) for scores in score_arrays)),
            scale_floor=float(scale_floor),
        )

    @property
    def residual_threshold(self) -> float:
        return float(self.thresholds.get("demean", 0.0))

    def transform(
        self,
        result: DetectionResult,
        variant: str = "demean",
        alignment: str = "absolute",
    ) -> DetectionResult:
        scores = np.asarray(result.scores, dtype=float)
        transformed_scores = _transform_scores_for_length(
            scores,
            self.mean_scores,
            self.std_scores,
            self.median_scores,
            self.mad_scores,
            variant=variant,
            alignment=alignment,
        )
        threshold = float(self.thresholds.get(variant, 0.0))
        labels = (transformed_scores >= threshold).astype(int)
        metadata = dict(result.metadata)
        metadata.update(
            {
                "score_transform": f"clean_time_profile_{variant}",
                "score_transform_alignment": alignment,
                "raw_threshold": float(result.threshold),
                "residual_threshold": threshold,
                "profile_percentile": float(self.percentile),
            }
        )
        return DetectionResult(
            scores=transformed_scores,
            labels=labels,
            threshold=threshold,
            metadata=metadata,
        )

    def transform_demean(self, result: DetectionResult) -> DetectionResult:
        return self.transform(result, variant="demean", alignment="absolute")

    def summary(self) -> Dict[str, float | int | str]:
        return {
            "score_transform": "clean_time_profile_demean",
            "profile_length": int(len(self.mean_scores)),
            "threshold_percentile": float(self.percentile),
            "residual_threshold": round(float(self.residual_threshold), 6),
            "zscore_threshold": round(float(self.thresholds.get("zscore", 0.0)), 6),
            "robust_zscore_threshold": round(
                float(self.thresholds.get("robust_zscore", 0.0)), 6
            ),
            "n_trajectories": int(self.n_trajectories),
            "n_threshold_trajectories": int(self.n_threshold_trajectories),
            "n_scores": int(self.n_scores),
            "scale_floor": float(self.scale_floor),
        }


class EvaluationProtocol:
    def __init__(
        self,
        metrics: Sequence[BaseMetric],
        confidence_level: float = 0.95,
        bootstrap_samples: int = 1000,
        significance_alpha: Optional[float] = None,
        seed: int = 0,
    ):
        self.metrics = list(metrics)
        self.confidence_level = confidence_level
        self.bootstrap_samples = bootstrap_samples
        # significance_alpha is independent from the CI's confidence_level.
        # Callers can tighten/loosen either knob without affecting the other.
        # Default to the conventional 0.05 if not provided.
        self.significance_alpha = (
            significance_alpha if significance_alpha is not None else 0.05
        )
        self.seed = int(seed)

    def evaluate_episode(
        self,
        detector: BaseDetector,
        trajectory: Trajectory,
        ground_truth: np.ndarray,
        detector_name: str = "",
        anomaly_name: str = "",
        seed: int = 0,
        threshold: Optional[float] = None,
        result_transform: Optional[Callable[[DetectionResult], DetectionResult]] = None,
    ) -> EpisodeEvaluation:
        result = detector.detect(trajectory, threshold=threshold)
        return self.evaluate_detection_result(
            result=result,
            trajectory=trajectory,
            ground_truth=ground_truth,
            detector_name=detector_name or type(detector).__name__,
            anomaly_name=anomaly_name,
            seed=seed,
            result_transform=result_transform,
        )

    def evaluate_detection_result(
        self,
        result: DetectionResult,
        trajectory: Trajectory,
        ground_truth: np.ndarray,
        detector_name: str = "",
        anomaly_name: str = "",
        seed: int = 0,
        result_transform: Optional[Callable[[DetectionResult], DetectionResult]] = None,
    ) -> EpisodeEvaluation:
        if result_transform is not None:
            result = result_transform(result)
        metric_results = {}
        for metric in self.metrics:
            if metric.requires_trajectory:
                mr = metric.compute(ground_truth, result, trajectory)
            else:
                mr = metric.compute(ground_truth, result)
            metric_results[metric.name] = mr

        return EpisodeEvaluation(
            detector_name=detector_name,
            anomaly_name=anomaly_name,
            seed=seed,
            metrics=metric_results,
            ground_truth=np.asarray(ground_truth, dtype=int).copy(),
            scores=np.asarray(result.scores, dtype=float).copy(),
            labels=np.asarray(result.labels, dtype=int).copy(),
        )

    def aggregate(
        self,
        evaluations: Sequence[EpisodeEvaluation],
        ci_method: str = "episode",
        block_length: int = 25,
    ) -> List[AggregatedResult]:
        groups: Dict[Tuple[str, str], List[EpisodeEvaluation]] = {}
        for ev in evaluations:
            key = (ev.detector_name, ev.anomaly_name)
            groups.setdefault(key, []).append(ev)

        results = []
        for (det_name, anom_name), evals in groups.items():
            raw: Dict[str, List[float]] = {}
            values_by_seed: Dict[str, Dict[int, List[float]]] = {}
            for ev in evals:
                for mname, mr in ev.metrics.items():
                    raw.setdefault(mname, []).append(mr.value)
                    values_by_seed.setdefault(mname, {}).setdefault(
                        int(ev.seed), []
                    ).append(float(mr.value))

            # Per-seed MEAN over all episodes of that seed. A plain dict
            # assignment would keep only the last episode per seed, so the
            # paired bootstrap in paired_difference_ci would discard all
            # but one episode's metric per seed.
            raw_by_seed: Dict[str, Dict[int, float]] = {
                mname: {
                    seed: float(np.mean(vals)) for seed, vals in by_seed.items()
                }
                for mname, by_seed in values_by_seed.items()
            }

            means, stds, cis, ci_methods = {}, {}, {}, {}
            for mname, values in raw.items():
                arr = np.array(values)
                means[mname] = float(arr.mean())
                # Sample std (ddof=1) for finite-sample variability across
                # episodes/seeds. np.std defaults to ddof=0 (population std),
                # which consistently underestimates variance.
                stds[mname] = (
                    float(arr.std(ddof=1)) if arr.size > 1 else 0.0
                )
                if ci_method == "block" and mname in _BLOCK_BOOTSTRAP_METRICS:
                    cis[mname] = self._block_bootstrap_ci(
                        evals, mname, block_length=block_length
                    )
                    ci_methods[mname] = "moving_block_bootstrap"
                else:
                    cis[mname] = self._bootstrap_ci(arr)
                    ci_methods[mname] = "episode_bootstrap"

            results.append(
                AggregatedResult(
                    detector_name=det_name,
                    anomaly_name=anom_name,
                    metric_means=means,
                    metric_stds=stds,
                    metric_cis=cis,
                    n_seeds=len(set(ev.seed for ev in evals)),
                    raw_values=raw,
                    raw_by_seed=raw_by_seed,
                    metric_ci_methods=ci_methods,
                )
            )

        return results

    def paired_difference_ci(
        self,
        results_a: AggregatedResult,
        results_b: AggregatedResult,
        metric_name: str,
        adjusted: bool = False,
    ) -> Tuple[float, float]:
        by_seed_a = results_a.raw_by_seed.get(metric_name, {})
        by_seed_b = results_b.raw_by_seed.get(metric_name, {})
        seeds = sorted(set(by_seed_a).intersection(by_seed_b))
        if len(seeds) <= 1:
            return (float("nan"), float("nan"))

        diffs = np.array([by_seed_a[s] - by_seed_b[s] for s in seeds], dtype=float)
        data_hash = _stable_seed(diffs, metric_name, "paired_difference_ci", adjusted)
        rng = np.random.RandomState((self.seed + data_hash) % (2**31))
        boot = []
        for _ in range(self.bootstrap_samples):
            sample = rng.choice(diffs, size=len(diffs), replace=True)
            boot.append(float(sample.mean()))

        boot = np.sort(np.asarray(boot, dtype=float))
        alpha = 1 - self.confidence_level
        lo = float(np.percentile(boot, 100 * alpha / 2))
        hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
        if adjusted:
            # Presentation-only shift onto the 0.5-centred "advantage"
            # scale (0.5 = no difference). The bootstrap distribution is
            # never clipped, so large differences keep their magnitude and
            # width; for metrics bounded in [0, 1] the adjusted bounds lie
            # in [-0.5, 1.5].
            lo, hi = lo + 0.5, hi + 0.5
        return (lo, hi)

    def significance_test(
        self,
        results_a: AggregatedResult,
        results_b: AggregatedResult,
        metric_name: str,
    ) -> Dict[str, Any]:
        vals_a = np.array(results_a.raw_values.get(metric_name, []))
        vals_b = np.array(results_b.raw_values.get(metric_name, []))

        if len(vals_a) == 0 or len(vals_b) == 0:
            return {"error": "Insufficient data for significance test."}

        observed_diff = abs(vals_a.mean() - vals_b.mean())
        combined = np.concatenate([vals_a, vals_b])
        n_a = len(vals_a)
        count_extreme = 0
        # Derive the permutation seed from the configured base seed plus a
        # data-dependent component so users can reproduce results by setting
        # `seed` while still getting distinct permutations for distinct
        # (detector_a, detector_b, metric) pairs.
        data_hash = _stable_seed(vals_a, vals_b, metric_name)
        rng = np.random.RandomState((self.seed + data_hash) % (2**31))

        for _ in range(self.bootstrap_samples):
            perm = rng.permutation(combined)
            perm_diff = abs(perm[:n_a].mean() - perm[n_a:].mean())
            if perm_diff >= observed_diff:
                count_extreme += 1

        # Add-one correction: prevents p-values of exactly 0, which are
        # statistically invalid for a Monte Carlo permutation test.
        p_value = (count_extreme + 1) / (self.bootstrap_samples + 1)

        return {
            "detector_a": results_a.detector_name,
            "detector_b": results_b.detector_name,
            "metric": metric_name,
            "observed_diff": float(observed_diff),
            "p_value": float(p_value),
            "significant": p_value < self.significance_alpha,
            "alpha": float(self.significance_alpha),
        }

    def _bootstrap_ci(self, values: np.ndarray) -> Tuple[float, float]:
        if len(values) <= 1:
            # Single-sample CI is not computable; return NaN sentinels so
            # downstream consumers can distinguish "not enough data" from
            # a genuinely zero-width interval.
            return (float("nan"), float("nan"))

        data_hash = _stable_seed(values, "bootstrap_ci")
        rng = np.random.RandomState((self.seed + data_hash) % (2**31))
        boot_means = []
        for _ in range(self.bootstrap_samples):
            sample = rng.choice(values, size=len(values), replace=True)
            boot_means.append(sample.mean())

        boot_means = np.sort(boot_means)
        alpha = 1 - self.confidence_level
        lo = float(np.percentile(boot_means, 100 * alpha / 2))
        hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        return (lo, hi)

    def _block_bootstrap_ci(
        self,
        evaluations: Sequence[EpisodeEvaluation],
        metric_name: str,
        block_length: int = 25,
    ) -> Tuple[float, float]:
        usable = [
            ev
            for ev in evaluations
            if ev.ground_truth is not None and ev.scores is not None and ev.labels is not None
        ]
        if len(usable) <= 1:
            return (float("nan"), float("nan"))

        data_hash = _stable_seed(
            np.array([ev.metrics[metric_name].value for ev in usable], dtype=float),
            metric_name,
            "block_bootstrap_ci",
        )
        rng = np.random.RandomState((self.seed + data_hash) % (2**31))
        boot_means = []
        n_bootstrap = min(int(self.bootstrap_samples), 100)
        for _ in range(n_bootstrap):
            sample_indices = rng.choice(len(usable), size=len(usable), replace=True)
            values = []
            for idx in sample_indices:
                ev = usable[int(idx)]
                gt, scores, labels = _moving_block_sample(
                    ev.ground_truth,
                    ev.scores,
                    ev.labels,
                    block_length=block_length,
                    rng=rng,
                )
                values.append(_metric_value_from_arrays(metric_name, gt, scores, labels))
            boot_means.append(float(np.mean(values)))

        boot_means = np.sort(np.asarray(boot_means, dtype=float))
        alpha = 1 - self.confidence_level
        lo = float(np.percentile(boot_means, 100 * alpha / 2))
        hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
        return (lo, hi)


def _stable_seed(*parts: Any) -> int:
    """Derive a reproducible 31-bit seed from arrays and small metadata."""
    digest = hashlib.blake2b(digest_size=8)
    for part in parts:
        if isinstance(part, np.ndarray):
            arr = np.ascontiguousarray(part)
            digest.update(str(arr.dtype).encode("utf-8"))
            digest.update(str(arr.shape).encode("utf-8"))
            digest.update(arr.tobytes())
        else:
            digest.update(repr(part).encode("utf-8"))
        digest.update(b"\0")
    return int.from_bytes(digest.digest(), "little") % (2**31)


_BLOCK_BOOTSTRAP_METRICS = {"auroc", "auprc", "fpr_at_95tpr"}


def _profile_for_length(
    profile: np.ndarray,
    length: int,
    alignment: str = "absolute",
) -> np.ndarray:
    if alignment == "fractional":
        if len(profile) == 0:
            return np.zeros(length, dtype=float)
        if length <= 0:
            return np.array([], dtype=float)
        if len(profile) == 1:
            return np.full(length, float(profile[0]), dtype=float)
        source_x = np.arange(len(profile), dtype=float)
        target_x = np.linspace(0.0, float(len(profile) - 1), int(length))
        return np.interp(target_x, source_x, profile).astype(float)

    if length <= len(profile):
        return profile[:length]
    if len(profile) == 0:
        return np.zeros(length, dtype=float)
    out = np.empty(length, dtype=float)
    out[: len(profile)] = profile
    out[len(profile) :] = profile[-1]
    return out


def _transform_scores_for_length(
    scores: np.ndarray,
    mean_scores: np.ndarray,
    std_scores: np.ndarray,
    median_scores: np.ndarray,
    mad_scores: np.ndarray,
    variant: str,
    alignment: str,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if variant == "demean":
        trend = _profile_for_length(mean_scores, len(scores), alignment=alignment)
        return scores - trend
    if variant == "zscore":
        mean = _profile_for_length(mean_scores, len(scores), alignment=alignment)
        scale = _profile_for_length(std_scores, len(scores), alignment=alignment)
        return (scores - mean) / scale
    if variant == "robust_zscore":
        median = _profile_for_length(median_scores, len(scores), alignment=alignment)
        scale = _profile_for_length(mad_scores, len(scores), alignment=alignment)
        return (scores - median) / scale
    raise ValueError(f"Unknown score transform variant: {variant}")


def _moving_block_sample(
    ground_truth: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    block_length: int,
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(scores)
    if n == 0:
        return (
            np.asarray(ground_truth, dtype=int),
            np.asarray(scores, dtype=float),
            np.asarray(labels, dtype=int),
        )

    block_length = max(1, min(int(block_length), n))
    gt_blocks, score_blocks, label_blocks = [], [], []
    while sum(len(block) for block in score_blocks) < n:
        start = int(rng.randint(0, n))
        end = min(start + block_length, n)
        gt_blocks.append(ground_truth[start:end])
        score_blocks.append(scores[start:end])
        label_blocks.append(labels[start:end])
    gt = np.concatenate(gt_blocks)[:n]
    sampled_scores = np.concatenate(score_blocks)[:n]
    sampled_labels = np.concatenate(label_blocks)[:n]
    return gt, sampled_scores, sampled_labels


def _metric_value_from_arrays(
    metric_name: str,
    ground_truth: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
) -> float:
    gt = np.asarray(ground_truth, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if metric_name == "auroc":
        return _fast_auroc(gt, scores)
    if metric_name == "auprc":
        return _fast_auprc(gt, scores)
    if metric_name == "fpr_at_95tpr":
        return _fast_fpr_at_95tpr(gt, scores)
    return float(np.mean(labels == gt))


def _fast_auroc(ground_truth: np.ndarray, scores: np.ndarray) -> float:
    gt = np.asarray(ground_truth, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if np.any(np.isnan(scores)) or gt.sum() == 0 or gt.sum() == len(gt):
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j

    pos = gt == 1
    n_pos = int(pos.sum())
    n_neg = len(gt) - n_pos
    rank_sum = float(ranks[pos].sum())
    auc = (rank_sum - n_pos * (n_pos - 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _fast_auprc(ground_truth: np.ndarray, scores: np.ndarray) -> float:
    gt = np.asarray(ground_truth, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if np.any(np.isnan(scores)):
        return 0.0
    if gt.sum() == 0:
        return 0.0
    desc_idx = np.argsort(-scores, kind="stable")
    gt_sorted = gt[desc_idx]
    tp_cumsum = np.cumsum(gt_sorted)
    n_retrieved = np.arange(1, len(gt_sorted) + 1)
    precision = tp_cumsum / n_retrieved
    recall = tp_cumsum / gt.sum()
    auprc = float(precision[0] * recall[0])
    for i in range(1, len(recall)):
        auprc += float((recall[i] - recall[i - 1]) * precision[i])
    return float(auprc)


def _fast_fpr_at_95tpr(ground_truth: np.ndarray, scores: np.ndarray) -> float:
    gt = np.asarray(ground_truth, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(gt.sum())
    n_neg = len(gt) - n_pos
    if np.any(np.isnan(scores)) or n_pos == 0 or n_neg == 0:
        return 1.0
    pos_scores = scores[gt == 1]
    sorted_pos = np.sort(pos_scores)
    k = int(np.floor(0.05 * n_pos))
    k = max(0, min(k, n_pos - 1))
    threshold = float(sorted_pos[k])
    fp = int(np.sum((scores >= threshold) & (gt == 0)))
    return float(fp / n_neg)
