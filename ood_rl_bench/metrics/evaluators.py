from __future__ import annotations
from typing import Optional
import numpy as np
from ood_rl_bench.core.base import BaseMetric, DetectionResult, MetricResult, Trajectory
from ood_rl_bench.core.registry import Registry


@Registry.register("metric", "auroc")
class AUROC(BaseMetric):
    @property
    def name(self) -> str:
        return "auroc"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        scores = detection_result.scores
        gt = ground_truth.astype(int)

        if np.any(np.isnan(scores)):
            return MetricResult(
                name=self.name, value=0.5, metadata={"warning": "nan_in_scores"}
            )

        if gt.sum() == 0 or gt.sum() == len(gt):
            return MetricResult(
                name=self.name, value=0.5, metadata={"warning": "all-same-label"}
            )

        n_pos = int(gt.sum())
        n_neg = len(gt) - n_pos

        pos_scores = scores[gt == 1][:, None]
        neg_scores = scores[gt == 0][None, :]
        auc = float(
            (np.sum(pos_scores > neg_scores) + 0.5 * np.sum(pos_scores == neg_scores))
            / (n_pos * n_neg)
        )

        return MetricResult(name=self.name, value=float(auc))


@Registry.register("metric", "auprc")
class AUPRC(BaseMetric):
    @property
    def name(self) -> str:
        return "auprc"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        scores = detection_result.scores
        gt = ground_truth.astype(int)

        if np.any(np.isnan(scores)):
            return MetricResult(
                name=self.name, value=0.0, metadata={"warning": "nan_in_scores"}
            )

        if gt.sum() == 0:
            return MetricResult(name=self.name, value=0.0)

        # Stable sort to make tie order deterministic across detectors with
        # many equal scores (e.g. all-zero).
        desc_idx = np.argsort(-scores, kind="stable")
        gt_sorted = gt[desc_idx]

        tp_cumsum = np.cumsum(gt_sorted)
        n_retrieved = np.arange(1, len(gt_sorted) + 1)

        precision = tp_cumsum / n_retrieved
        recall = tp_cumsum / gt.sum()

        auprc = float(precision[0] * recall[0])
        for i in range(1, len(recall)):
            auprc += (recall[i] - recall[i - 1]) * precision[i]

        return MetricResult(name=self.name, value=float(auprc))


@Registry.register("metric", "fpr_at_95tpr")
class FPRat95TPR(BaseMetric):
    @property
    def name(self) -> str:
        return "fpr_at_95tpr"

    @property
    def higher_is_better(self) -> bool:
        return False

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        scores = detection_result.scores
        gt = ground_truth.astype(int)
        n_pos = int(gt.sum())
        n_neg = len(gt) - n_pos

        if np.any(np.isnan(scores)):
            return MetricResult(
                name=self.name, value=1.0, metadata={"warning": "nan_in_scores"}
            )

        if n_pos == 0 or n_neg == 0:
            return MetricResult(name=self.name, value=1.0)

        pos_scores = scores[gt == 1]
        # Choose the highest threshold that still achieves TPR >= 0.95. If
        # ``k`` positives fall below the threshold, TPR = (n_pos - k) / n_pos,
        # so we need ``k <= floor(0.05 * n_pos)``. This guarantees TPR >= 0.95
        # for every n_pos (for small n_pos where 5% rounds to 0, all positives
        # are kept and TPR = 1.0).
        sorted_pos = np.sort(pos_scores)
        k = int(np.floor(0.05 * n_pos))
        k = max(0, min(k, n_pos - 1))
        threshold = float(sorted_pos[k])

        tp = int(np.sum((scores >= threshold) & (gt == 1)))
        fp = int(np.sum((scores >= threshold) & (gt == 0)))
        tpr = tp / n_pos
        fpr = fp / n_neg

        return MetricResult(
            name=self.name,
            value=float(fpr),
            metadata={"achieved_tpr": float(tpr), "threshold": threshold},
        )


@Registry.register("metric", "f1_score")
class F1Score(BaseMetric):
    @property
    def name(self) -> str:
        return "f1_score"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        gt = ground_truth.astype(int)
        pred = detection_result.labels

        tp = np.sum((pred == 1) & (gt == 1))
        fp = np.sum((pred == 1) & (gt == 0))
        fn = np.sum((pred == 0) & (gt == 1))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return MetricResult(
            name=self.name,
            value=float(f1),
            metadata={"precision": float(precision), "recall": float(recall)},
        )


@Registry.register("metric", "detection_delay")
class DetectionDelay(BaseMetric):
    @property
    def name(self) -> str:
        return "detection_delay"

    @property
    def higher_is_better(self) -> bool:
        return False

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        gt = ground_truth.astype(int)
        pred = detection_result.labels

        diffs = np.diff(np.concatenate([[0], gt]))
        onsets = np.where(diffs == 1)[0]

        if len(onsets) == 0:
            return MetricResult(
                name=self.name, value=0.0, metadata={"warning": "no_anomalies"}
            )

        delays = []
        missed = 0
        offsets = np.where(np.diff(np.concatenate([gt, [0]])) == -1)[0] + 1
        if len(offsets) < len(onsets):
            offsets = np.concatenate([offsets, [len(gt)]])

        for onset, offset in zip(onsets, offsets):
            detected = np.where(pred[onset:offset] == 1)[0]
            if len(detected) > 0:
                delays.append(int(detected[0]))
            else:
                # Record the censored delay but count it as a miss so callers
                # can distinguish late detection from no detection.
                delays.append(int(offset - onset))
                missed += 1

        avg_delay = float(np.mean(delays))
        return MetricResult(
            name=self.name,
            value=avg_delay,
            metadata={
                "delays": delays,
                "n_segments": int(len(onsets)),
                "n_missed": int(missed),
                "miss_rate": float(missed / len(onsets)),
            },
        )


@Registry.register("metric", "temporal_auroc")
class TemporalAUROC(BaseMetric):
    def __init__(self, decay_rate: float = 0.05, **kwargs):
        self.decay_rate = decay_rate

    @property
    def name(self) -> str:
        return "temporal_auroc"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        gt = ground_truth.astype(int)
        scores = detection_result.scores

        if np.any(np.isnan(scores)):
            return MetricResult(
                name=self.name, value=0.5, metadata={"warning": "nan_in_scores"}
            )

        if gt.sum() == 0 or gt.sum() == len(gt):
            return MetricResult(name=self.name, value=0.5)

        weights = np.ones(len(gt), dtype=float)
        diffs = np.diff(np.concatenate([[0], gt]))
        onsets = np.where(diffs == 1)[0]

        if len(onsets) > 0:
            # For each anomalous timestep, apply decay from its own
            # segment's onset — not cumulatively across all onsets.
            onset_idx = 0
            for t in range(len(gt)):
                if gt[t]:
                    while onset_idx + 1 < len(onsets) and onsets[onset_idx + 1] <= t:
                        onset_idx += 1
                    weights[t] = np.exp(-self.decay_rate * (t - onsets[onset_idx]))

        pos_mask = gt == 1
        neg_mask = gt == 0

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            return MetricResult(name=self.name, value=0.5)

        pos_scores = scores[pos_mask]
        neg_scores = scores[neg_mask]
        pos_weights = weights[pos_mask]

        auc = 0.0
        total_weight = 0.0
        for i, (ps, pw) in enumerate(zip(pos_scores, pos_weights)):
            auc += pw * (np.sum(ps > neg_scores) + 0.5 * np.sum(ps == neg_scores))
            total_weight += pw * len(neg_scores)

        value = auc / total_weight if total_weight > 0 else 0.5
        return MetricResult(name=self.name, value=float(value))


@Registry.register("metric", "segment_precision")
class SegmentPrecision(BaseMetric):
    @property
    def name(self) -> str:
        return "segment_precision"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        gt_segments = self._get_segments(ground_truth)
        pred_segments = self._get_segments(detection_result.labels)

        if len(pred_segments) == 0:
            return MetricResult(name=self.name, value=0.0)

        hits = sum(
            1
            for ps, pe in pred_segments
            if any(self._overlaps(ps, pe, gs, ge) for gs, ge in gt_segments)
        )
        precision = hits / len(pred_segments)
        return MetricResult(name=self.name, value=float(precision))

    @staticmethod
    def _get_segments(labels: np.ndarray):
        segments = []
        in_seg = False
        start = 0
        for i, v in enumerate(labels):
            if v == 1 and not in_seg:
                start = i
                in_seg = True
            elif v == 0 and in_seg:
                segments.append((start, i))
                in_seg = False
        if in_seg:
            segments.append((start, len(labels)))
        return segments

    @staticmethod
    def _overlaps(s1, e1, s2, e2) -> bool:
        return s1 < e2 and s2 < e1


@Registry.register("metric", "segment_recall")
class SegmentRecall(BaseMetric):
    @property
    def name(self) -> str:
        return "segment_recall"

    def compute(
        self,
        ground_truth: np.ndarray,
        detection_result: DetectionResult,
        trajectory: Optional[Trajectory] = None,
    ) -> MetricResult:
        gt_segments = SegmentPrecision._get_segments(ground_truth)
        pred_segments = SegmentPrecision._get_segments(detection_result.labels)

        if len(gt_segments) == 0:
            return MetricResult(name=self.name, value=1.0)

        hits = sum(
            1
            for gs, ge in gt_segments
            if any(
                SegmentPrecision._overlaps(gs, ge, ps, pe) for ps, pe in pred_segments
            )
        )
        recall = hits / len(gt_segments)
        return MetricResult(name=self.name, value=float(recall))
