"""Synthetic Phase 2.2 tests. No recordings, model files or camera access."""

import importlib.util
import unittest
from unittest.mock import Mock

if any(importlib.util.find_spec(package) is None for package in ("numpy", "cv2")):
    raise unittest.SkipTest("INCLUDE diagnostics use the separate research environment")

import numpy as np

from research.scripts import include_experiments as exp
from research.scripts.diagnose_include_recognition import Clip, score


def synthetic(n=25):
    data = np.zeros((n, 134), dtype=np.float32)
    data[:, 0] = np.arange(n)
    data[:, 24] = 1.0  # unit shoulder width
    data[:, 30:34] = [0.2, 0.1, 0.8, 0.1]
    data[:, 50:92] = 0.2
    data[:, 92:] = 0.8
    return data


class TemporalTests(unittest.TestCase):
    def test_shapes_determinism_and_input_preservation(self):
        original = synthetic(100)
        original[30:40, 50:92] = np.nan
        data = original.copy()
        data.setflags(write=False)
        times = np.arange(len(data)) / 30
        trials = lambda: dict(exp.temporal_trials(data, times, slice(10, 90)))
        first, second = trials(), trials()
        self.assertEqual(len(first), 30)
        for name, result in first.items():
            with self.subTest(trial=name):
                self.assertEqual(result.shape[1], 134)
                self.assertEqual(result.dtype, np.float32)
                self.assertFalse(np.shares_memory(result, data))
                np.testing.assert_array_equal(result, second[name])
        self.assertEqual(len(first["trim"]), 80)
        np.testing.assert_array_equal(first["trim"], original[10:90])
        np.testing.assert_array_equal(data, original)

    def test_nearest_and_linear_are_distinct_with_fixed_endpoints(self):
        data = synthetic(3)
        nearest = exp.sample(data, 5, "nearest")
        linear = exp.sample(data, 5, "linear")
        np.testing.assert_array_equal(nearest[:, 0], [0, 0, 1, 1, 2])
        np.testing.assert_allclose(linear[:, 0], [0, 0.5, 1, 1.5, 2])

    def test_timestamp_conversion_uses_actual_intervals(self):
        data = synthetic(3)
        times = np.array([0, 0.01, 0.08])
        result = exp.at_25_fps(data, times, "linear")
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[1, 0], 1 + 3/7, places=6)
        self.assertEqual(exp.at_25_fps(data, times, "nearest")[1, 0], 1)
        self.assertEqual(exp.sample(data, 3, "linear")[1, 0], 1)

    def test_regular_25_fps_preserves_missing_and_observed_values(self):
        data = synthetic(69)
        data[1:5, 50:92] = np.nan
        times = np.arange(len(data)) / 25
        for method in exp.METHODS:
            np.testing.assert_array_equal(exp.at_25_fps(data, times, method), data)

    def test_linear_never_bridges_a_dropout(self):
        data = synthetic(3)
        data[1, 50:92] = np.nan
        result = exp.sample(data, 5, "linear")
        self.assertTrue(np.isnan(result[1:4, 50:92]).all())
        self.assertTrue(np.isfinite(result[:, 92:]).all())
        np.testing.assert_array_equal(result[[0, -1]], data[[0, -1]])

    def test_maximum_and_invalid_inputs(self):
        self.assertEqual(exp.sample(synthetic(169), 169, "nearest").shape, (169, 134))
        for invalid in (synthetic(0), synthetic(170), np.zeros(134), np.zeros((5, 133)),
                        np.full((5, 134), np.inf), np.zeros((4, 134), dtype=int)):
            with self.assertRaises(ValueError):
                exp.sample(invalid, 50, "linear")
        for count in (0, -1, 170, 2.5):
            with self.assertRaises(ValueError):
                exp.sample(synthetic(), count, "nearest")
        with self.assertRaises(ValueError):
            exp.sample(synthetic(), 69, "unsupported")
        with self.assertRaises(ValueError):
            exp.at_25_fps(synthetic(3), np.array([0, 4, 8]), "nearest")

    def test_bad_timestamp_rejection(self):
        for times in ([0, 1], [0, 1, 1], [0, 3, 1], [0, np.nan, 3]):
            with self.assertRaises(ValueError):
                exp.at_25_fps(synthetic(3), np.array(times), "linear")


class HandTests(unittest.TestCase):
    def test_swap_is_reversible_with_missing_hand_and_preserves_pose(self):
        data = synthetic()
        data[4, 50:92] = np.nan
        original = data.copy()
        result = exp.swap(data)
        np.testing.assert_array_equal(result[:, :50], data[:, :50])
        np.testing.assert_array_equal(result[:, 50:92], data[:, 92:])
        np.testing.assert_array_equal(result[:, 92:], data[:, 50:92])
        np.testing.assert_array_equal(exp.swap(result), original)
        np.testing.assert_array_equal(data, original)

    def test_upstream_preserves_detector_order_and_routes_single_wrist(self):
        data = synthetic(4)
        left, right = exp.hands(data)[0].copy()
        result = exp.upstream_order(data, [[right, left], [right], [left], []])
        slots = exp.hands(result)
        np.testing.assert_array_equal(slots[0], [right, left])
        np.testing.assert_array_equal(slots[1, 1], right)
        np.testing.assert_array_equal(slots[2, 0], left)
        self.assertTrue(np.isnan(slots[3]).all())
        np.testing.assert_array_equal(data, synthetic(4))

    def test_upstream_rejects_unresolvable_missing_pose(self):
        data = synthetic(1)
        data[0, 30:34] = np.nan
        with self.assertRaises(ValueError):
            exp.upstream_order(data, [[exp.hands(data)[0, 0]]])

    def test_upstream_reads_only_first_two_detector_slots(self):
        data = synthetic(1)
        left, right = exp.hands(data)[0].copy()
        result = exp.upstream_order(data, [[right, left, np.zeros((21, 2))]])
        np.testing.assert_array_equal(exp.hands(result)[0], [right, left])

    def test_continuity_reverses_transient_swap_without_filling_gaps(self):
        data = synthetic(4)
        data[1] = exp.swap(data)[1]
        data[2, 50:] = np.nan
        raw = data.copy()
        result = exp.continuous_order(data)
        np.testing.assert_array_equal(result[1], synthetic(4)[1])
        self.assertTrue(np.isnan(result[2, 50:]).all())
        np.testing.assert_array_equal(raw, data)

    def test_mask_preserves_existing_gaps_and_never_changes_pose(self):
        data = synthetic(5)
        data[0, 50:92] = np.nan
        template = synthetic(3)
        template[1, 92:] = np.nan
        template[2, 50:] = np.nan
        original = data.copy()
        result = exp.impose_mask(data, template)
        np.testing.assert_array_equal(result[:, :50], data[:, :50])
        np.testing.assert_array_equal(exp.visibility(result),
                                      [[0, 1], [1, 1], [1, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(data, original)


class BoundaryAndRankingTests(unittest.TestCase):
    def test_visible_window_retains_internal_gaps_and_guards_short_takes(self):
        data = synthetic(40)
        data[:3, 50:] = np.nan
        data[12:27, 50:] = np.nan
        data[33:, 50:] = np.nan
        self.assertEqual(exp.visible_window(data), slice(3, 33))
        data[27:, 50:] = np.nan
        self.assertEqual(exp.visible_window(data), slice(0, 40))

    def test_missing_hand_is_unknown_motion_while_pose_can_move(self):
        data = synthetic()
        data[:, 30] += np.arange(len(data)) * 0.1
        data[12:15, 50:] = np.nan
        result = exp.motion(data, np.arange(len(data)) / 25)
        self.assertTrue(np.isnan(result.hand_delta[12:16]).all())
        self.assertTrue(result.active.all())
        self.assertEqual(result.trim, slice(0, len(data)))

    def test_measurement_uses_same_slot_points(self):
        data = synthetic(3)
        data[1:, 50::2] += 0.03
        data[1:, 51::2] += 0.04
        motion = exp.motion(data, np.arange(3) / 25)
        self.assertTrue(np.isnan(motion.hand_delta[0]))
        np.testing.assert_allclose(motion.hand_delta[1:], [0.05, 0], atol=1e-6)

    def test_only_quiet_edges_removed_with_context_and_internal_gap_kept(self):
        data = synthetic(60)
        data[:, 30] += np.clip(np.arange(60) - 10, 0, 30) * 0.04
        data[20:25, 50:] = np.nan
        motion = exp.motion(data, np.arange(60) / 25)
        self.assertEqual(motion.trim, slice(9, 43))
        self.assertEqual(len(data[motion.trim]), 34)
        self.assertTrue(np.isnan(data[motion.trim][11:16, 50:]).all())

    def test_unknown_or_static_wrist_speed_does_not_destroy_sequence(self):
        for value in (0.0, np.nan):
            data = synthetic(25)
            data[:, 30] = value
            self.assertEqual(exp.motion(data, np.arange(25) / 25).trim, slice(0, 25))

    def test_longest_missing_interval_includes_edges(self):
        self.assertEqual(exp.longest_gap(np.array([False, False, True, False])), (0, 2))
        self.assertEqual(exp.longest_gap(np.zeros(3, dtype=bool)), (0, 3))
        self.assertEqual(exp.longest_gap(np.ones(3, dtype=bool)), (0, 0))

    def test_expected_rank_outside_top_five(self):
        predictor = Mock()
        predictor.label_map = {f"label{i}": i for i in range(7)}
        predictor.predict.return_value = {
            "top_predictions": [{"label": f"label{i}", "confidence": (7-i)/28}
                                for i in range(7)]
        }
        data = synthetic()
        clip = Clip("control", "label6", data, np.arange(25), [])
        result = score(clip, "probe", data, predictor)
        predictor.predict.assert_called_once_with(data, top_k=7)
        self.assertEqual(result["expected_rank"], 7)
        self.assertAlmostEqual(float(result["expected_pct"]), 100/28)
        self.assertNotIn("label6", result["top5_pct"])


if __name__ == "__main__":
    unittest.main()
