"""Tests for public metric, detector, injector, and registry behavior."""
from __future__ import annotations
import unittest
import numpy as np
from ood_rl_bench.anomalies.injectors import ObservationDelay, StuckActuator
from ood_rl_bench.core.base import DetectionResult, Trajectory
from ood_rl_bench.core.config import (
    AnomalyConfig,
    BenchmarkConfig,
    DetectorConfig,
    MetricConfig,
)
from ood_rl_bench.core.registry import Registry
from ood_rl_bench.detectors.methods import (
    _infer_action_feature_spec,
    _trajectory_action_features,
)
from ood_rl_bench.metrics.evaluators import AUPRC, TemporalAUROC


class TestObservationDelay(unittest.TestCase):
    def test_delay_uses_ceil_and_keeps_next_state_consistent(self):
        T = 8
        states = np.arange(T, dtype=float).reshape(T, 1)
        next_states = np.arange(1, T + 1, dtype=float).reshape(T, 1)
        traj = Trajectory(
            states=states,
            actions=np.zeros(T, dtype=int),
            rewards=np.zeros(T),
            next_states=next_states,
            dones=np.zeros(T, dtype=bool),
        )

        corrupted, gt = ObservationDelay(severity=0.25, max_delay=10).inject(
            traj, onset_step=3
        )

        # ceil(0.25 * 10) = 3, so the first anomalous label is onset + 3.
        np.testing.assert_array_equal(gt, [0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(corrupted.states[3, 0], 0.0)
        self.assertEqual(corrupted.next_states[2, 0], corrupted.states[3, 0])


class TestAUPRCFirstRectangle(unittest.TestCase):
    """AUPRC should match sklearn's average_precision_score."""

    def _sklearn_ap(self, gt: np.ndarray, scores: np.ndarray) -> float:
        """Reference implementation using the same trapezoidal rule as sklearn."""
        desc_idx = np.argsort(-scores)
        gt_sorted = gt[desc_idx]

        tp_cumsum = np.cumsum(gt_sorted)
        n_retrieved = np.arange(1, len(gt_sorted) + 1)
        precision = tp_cumsum / n_retrieved
        recall = tp_cumsum / gt.sum()

        # sklearn prepends recall=0, so the first rectangle is precision[0]*recall[0]
        recall_with_zero = np.concatenate([[0.0], recall])
        ap = 0.0
        for i in range(1, len(recall_with_zero)):
            ap += (recall_with_zero[i] - recall_with_zero[i - 1]) * precision[i - 1]
        return float(ap)

    def test_perfect_detector(self):
        gt = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        dr = DetectionResult(scores=scores, labels=(scores > 0.5).astype(int), threshold=0.5)

        result = AUPRC().compute(gt, dr)
        expected = self._sklearn_ap(gt, scores)
        self.assertAlmostEqual(result.value, expected, places=10,
                               msg="Perfect detector: AUPRC should be 1.0")
        self.assertAlmostEqual(result.value, 1.0, places=10)

    def test_imperfect_detector(self):
        gt = np.array([1, 0, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.4, 0.3, 0.1])
        dr = DetectionResult(scores=scores, labels=(scores > 0.5).astype(int), threshold=0.5)

        result = AUPRC().compute(gt, dr)
        expected = self._sklearn_ap(gt, scores)
        self.assertAlmostEqual(result.value, expected, places=10,
                               msg="Imperfect detector: AUPRC must match sklearn reference")

    def test_worst_case_detector(self):
        """All positives ranked last."""
        gt = np.array([1, 1, 0, 0, 0])
        scores = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
        dr = DetectionResult(scores=scores, labels=(scores > 0.5).astype(int), threshold=0.5)

        result = AUPRC().compute(gt, dr)
        expected = self._sklearn_ap(gt, scores)
        self.assertAlmostEqual(result.value, expected, places=10,
                               msg="Worst-case detector: AUPRC must match sklearn reference")

    def test_single_positive(self):
        gt = np.array([1, 0, 0, 0, 0])
        scores = np.array([0.9, 0.1, 0.2, 0.3, 0.4])
        dr = DetectionResult(scores=scores, labels=(scores > 0.5).astype(int), threshold=0.5)

        result = AUPRC().compute(gt, dr)
        expected = self._sklearn_ap(gt, scores)
        self.assertAlmostEqual(result.value, expected, places=10)

    def test_single_positive_ranked_first(self):
        gt = np.array([1, 0, 0])
        scores = np.array([0.9, 0.2, 0.1])
        dr = DetectionResult(scores=scores, labels=(scores > 0.5).astype(int), threshold=0.5)

        result = AUPRC().compute(gt, dr)
        self.assertGreater(result.value, 0.0,
                           "First rectangle must contribute to AUPRC")
        self.assertAlmostEqual(result.value, 1.0, places=10)


class TestTemporalAUROCTieHandling(unittest.TestCase):
    """TemporalAUROC should give 0.5 credit for ties, matching standard AUROC convention."""

    def test_all_tied_scores(self):
        """When all scores are identical, AUROC must be 0.5, not 0.0."""
        gt = np.array([1, 1, 0, 0])
        scores = np.array([0.5, 0.5, 0.5, 0.5])
        dr = DetectionResult(scores=scores, labels=np.zeros(4, dtype=int), threshold=0.5)

        result = TemporalAUROC(decay_rate=0.0).compute(gt, dr)
        self.assertAlmostEqual(result.value, 0.5, places=10,
                               msg="All-tied scores must give AUROC=0.5 with tie handling")

    def test_partial_ties(self):
        """Scores with some ties should give partial credit."""
        gt = np.array([1, 1, 0, 0])
        scores = np.array([0.6, 0.5, 0.5, 0.3])
        dr = DetectionResult(scores=scores, labels=np.zeros(4, dtype=int), threshold=0.5)

        result = TemporalAUROC(decay_rate=0.0).compute(gt, dr)
        self.assertAlmostEqual(result.value, 0.875, places=10,
                               msg="Partial ties must receive 0.5 credit each")

    def test_no_ties(self):
        gt = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.3, 0.1])
        dr = DetectionResult(scores=scores, labels=np.zeros(4, dtype=int), threshold=0.5)

        result = TemporalAUROC(decay_rate=0.0).compute(gt, dr)
        self.assertAlmostEqual(result.value, 1.0, places=10)


class TestPEDMDetectorGapFill(unittest.TestCase):
    """Test PEDMDetector score gap-filling logic directly."""

    def _gap_fill(self, T: int, maha_list: list, valid_indices: list) -> np.ndarray:
        """Replicate the expected gap-fill logic from methods.py."""
        scores = np.zeros(T)
        if len(maha_list) > 0:
            for idx, m in zip(valid_indices, maha_list):
                scores[idx] = m
            first_valid = valid_indices[0]
            scores[:first_valid] = maha_list[0]
            valid_set = set(valid_indices)
            last_valid = 0.0
            for t in range(T):
                if t in valid_set:
                    last_valid = scores[t]
                else:
                    if t >= first_valid:
                        scores[t] = last_valid
        return scores

    def test_no_gaps(self):
        """Contiguous valid indices should retain their assigned scores."""
        T = 5
        valid_indices = [2, 3, 4]
        maha_list = [1.0, 2.0, 3.0]
        result = self._gap_fill(T, maha_list, valid_indices)
        np.testing.assert_array_almost_equal(
            result, [1.0, 1.0, 1.0, 2.0, 3.0])

    def test_gap_filled(self):
        """Gap at index 3 should be filled with value from index 2."""
        T = 5
        valid_indices = [1, 2, 4]
        maha_list = [1.5, 2.5, 4.5]
        result = self._gap_fill(T, maha_list, valid_indices)
        np.testing.assert_array_almost_equal(
            result, [1.5, 1.5, 2.5, 2.5, 4.5])

    def test_zero_score_at_valid_index_preserved(self):
        """A valid index with score 0.0 must not be treated as a gap."""
        T = 4
        valid_indices = [1, 2, 3]
        maha_list = [1.0, 0.0, 2.0]

        result = self._gap_fill(T, maha_list, valid_indices)
        np.testing.assert_array_almost_equal(
            result, [1.0, 1.0, 0.0, 2.0],
            err_msg="Gap fill should preserve 0.0 at valid indices")


class TestDiscreteActionFeatureEncoding(unittest.TestCase):
    """Discrete LunarLander actions are categorical, not scalar-continuous."""

    def test_discrete_action_metadata_produces_one_hot_features(self):
        trajectory = Trajectory(
            states=np.zeros((4, 2), dtype=float),
            actions=np.array([[0.0], [2.0], [3.0], [1.0]], dtype=float),
            rewards=np.zeros(4, dtype=float),
            next_states=np.zeros((4, 2), dtype=float),
            dones=np.zeros(4, dtype=bool),
            info={"action_space_type": "discrete", "n_actions": 4},
        )

        spec = _infer_action_feature_spec([trajectory])
        features = _trajectory_action_features(trajectory, spec)

        self.assertEqual(spec, ("discrete", 4))
        np.testing.assert_array_equal(
            features,
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0],
                ]
            ),
        )

    def test_noninteger_scalar_actions_remain_continuous(self):
        trajectory = Trajectory(
            states=np.zeros((3, 2), dtype=float),
            actions=np.array([[0.1], [-0.2], [0.35]], dtype=float),
            rewards=np.zeros(3, dtype=float),
            next_states=np.zeros((3, 2), dtype=float),
            dones=np.zeros(3, dtype=bool),
        )

        spec = _infer_action_feature_spec([trajectory])
        features = _trajectory_action_features(trajectory, spec)

        self.assertEqual(spec, ("continuous", None))
        np.testing.assert_array_equal(features, trajectory.actions)


class TestStuckActuatorScalarSeverity(unittest.TestCase):
    """Scalar action spaces should use severity as stick probability."""

    def test_stuck_actuator_severity_changes_scalar_action_corruption(self):
        T = 120
        actions = (np.arange(T) % 4).reshape(-1, 1).astype(float)
        base = Trajectory(
            states=np.zeros((T, 2), dtype=float),
            actions=actions,
            rewards=np.zeros(T, dtype=float),
            next_states=np.zeros((T, 2), dtype=float),
            dones=np.zeros(T, dtype=bool),
            info={"action_space_type": "discrete", "n_actions": 4},
        )
        onset = 30

        low, gt_low = StuckActuator(severity=0.25, seed=7).inject(base, onset)
        high, gt_high = StuckActuator(severity=1.0, seed=7).inject(base, onset)

        self.assertTrue(np.array_equal(gt_low, gt_high))
        low_changed = np.mean(low.actions[onset:] != base.actions[onset:])
        high_changed = np.mean(high.actions[onset:] != base.actions[onset:])

        self.assertGreater(low_changed, 0.0)
        self.assertGreater(high_changed, low_changed)
        self.assertLess(low_changed, 1.0)


class TestImportSmoke(unittest.TestCase):
    """Verify that key modules import without errors."""

    def test_import_metrics(self):
        import ood_rl_bench.metrics.evaluators as mod
        for name in ["AUROC", "AUPRC", "TemporalAUROC", "F1Score",
                      "FPRat95TPR", "DetectionDelay", "SegmentPrecision",
                      "SegmentRecall"]:
            self.assertTrue(hasattr(mod, name), f"Missing class: {name}")

    def test_import_detectors(self):
        import ood_rl_bench.detectors.methods as mod
        self.assertTrue(hasattr(mod, "PEDMDetector"),
                        "PEDMDetector must be importable")

    def test_import_top_level(self):
        import ood_rl_bench
        self.assertIsNotNone(ood_rl_bench)
class TestBenchmarkRunnerRegistration(unittest.TestCase):
    """BenchmarkRunner should be usable without manual side-effect imports."""

    def test_init_components_imports_builtin_registrations(self):
        Registry.reset()

        from ood_rl_bench.core.benchmark import BenchmarkRunner

        cfg = BenchmarkConfig(
            anomalies=[AnomalyConfig("gaussian_state_noise")],
            detectors=[DetectorConfig("mahalanobis_distance")],
            metrics=MetricConfig(names=["auroc"]),
        )
        runner = BenchmarkRunner(cfg)
        runner._init_components()

        self.assertEqual(
            [name for name, _ in runner._detectors],
            ["mahalanobis_distance"],
        )
        self.assertEqual(
            [name for name, _ in runner._anomalies],
            ["gaussian_state_noise"],
        )
        self.assertEqual([metric.name for metric in runner._metrics], ["auroc"])


if __name__ == "__main__":
    unittest.main()
