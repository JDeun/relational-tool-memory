"""Independent synthetic checks of the crossed attention-reader comparison."""

import unittest

import numpy as np
from rtm_repair_memodaykeys_score import _rows, grade


def _fixture():
    names = [f"synthetic-{i}" for i in range(256)]
    perm = np.random.default_rng(853903).permutation(256)
    rows = _rows(np.asarray(names)[perm], names)
    day = np.arange(32) % 8
    candidates = np.column_stack((day, (day + 5) % 8))
    source = ((perm // 2) % 2) ^ (perm % 2)
    target = candidates[:, source].T
    pred = np.broadcast_to((target + 1) % 8, (2, 3, 23, 256, 32)).copy()
    pred[:, :, 13] = target
    return pred, candidates, rows, target, perm


class KeysScoreTest(unittest.TestCase):
    def test_nine_controls_and_swap_invariance_diagnostic(self):
        pred, candidates, rows, target, _ = _fixture()
        for i, arm in enumerate((0, 14, 21, 9, 16, 17, 19, 20, 22), start=1):
            pred[0, :, arm, :, :i] = target[:, :i]
        # Neither an unchanged KV permutation nor a tied old external reader
        # is one of the nine registered contrasts.
        pred[:, :, 18] = target
        pred[:, :, 1] = target
        pred[1, :, 15] = target
        result = grade(pred, candidates, rows)
        np.testing.assert_array_equal(result["target"], target)
        for metric in range(2):
            np.testing.assert_allclose(
                result["delta"][0, metric], 1 - np.arange(1, 10) / 32
            )
        np.testing.assert_array_equal(result["internal"], [True, False])
        self.assertFalse(result["passed"][1, 0, 2])
        np.testing.assert_allclose(result["scalarDelta"][0], [1 / 32, 1 / 32])

    def test_pairing_language_and_source_labels(self):
        pred, candidates, rows, target, perm = _fixture()
        pred[0, 0, 13] = candidates[:, 0]
        pred[0, 1, 13] = candidates[:, 1]
        korean = (perm // 4) % 2 == 1
        pred[0, 2, 13, korean] = (target[korean] + 1) % 8
        result = grade(pred, candidates, rows)
        np.testing.assert_array_equal(
            result["counts"][0, :, :, 13],
            [[0, 4096, 4096, 0], [0, 4096, 0, 4096], [2048, 4096, 2048, 2048]],
        )
        np.testing.assert_allclose(result["rate"][0, :, 13], [1 / 6, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(result["byLang"][0, :, 0, 13], [1 / 3, 0])

    def test_reselection_of_two_direct_sets_on_common_draws(self):
        pred, candidates, rows, target, perm = _fixture()
        # Family and order specialists tie overall. The relative strengths
        # change independently in the bootstrap sample. Models differ only in
        # whether the order specialist is also eligible for the scalar control.
        first = perm < 128
        pred[:, :, 2][:, :, first] = target[first]
        pred[0, :, 21, :, :16] = target[:, :16]
        pred[1, :, 8, :, :16] = target[:, :16]
        result = grade(pred, candidates, rows)
        draws = np.random.default_rng(854403).integers(32, size=(4096, 2, 32))
        halves = (draws < 16).mean(axis=2)
        best = halves.max(axis=1)
        for metric in range(2):
            for model in range(2):
                np.testing.assert_allclose(
                    result["interval"][model, metric, 2],
                    np.percentile(1 - best, (2.5, 97.5)),
                )
                scalar = halves[:, 0] if model == 0 else best
                np.testing.assert_allclose(
                    result["scalarInterval"][model, metric],
                    np.percentile(-scalar, (2.5, 97.5)),
                )

    def test_threshold_and_positive_lower_bound_required(self):
        pred, candidates, rows, target, perm = _fixture()
        # One missing family yields a large gap but a zero lower bound.
        pred[0, :, 22][:, perm >= 8] = target[perm >= 8]
        # One failure per order and per family yields a small positive gap.
        pred[1, :, 20] = target
        for i, pair in enumerate(rows[:, 0, 0]):
            pred[1, :, 20][:, pair, i] = (target[pair, i] + 1) % 8
        result = grade(pred, candidates, rows)
        self.assertEqual(result["delta"][0, 0, 8], 1 / 32)
        self.assertEqual(result["interval"][0, 0, 8, 0], 0)
        self.assertEqual(result["delta"][1, 1, 7], 1 / 128)
        self.assertGreater(result["interval"][1, 1, 7, 0], 0)
        np.testing.assert_array_equal(result["internal"], [False, False])

    def test_reject_old_layout_and_wrong_shuffle(self):
        pred, candidates, rows, _, _ = _fixture()
        with self.assertRaises(ValueError):
            grade(pred[:, :, :19], candidates, rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates[:, [0, 0]], rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates, rows % 255)
        with self.assertRaises(AssertionError):
            _rows(np.random.default_rng(853203).permutation(256), np.arange(256))


if __name__ == "__main__":
    unittest.main()
