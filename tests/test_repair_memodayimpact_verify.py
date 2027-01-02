"""Synthetic SQL worlds and independent impact-allocation checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayimpact_extra as allocator
import rtm_repair_memodayimpact_score as score
import rtm_repair_memodayimpact_verify as verify
import rtm_repair_memodaytransfer_service as service


def fixture():
    rng = np.random.default_rng(17)
    plain = rng.normal(size=(2, 64, 4, 2))
    plain[0, :8] = 0
    plain[1, 8:16, 0] = [0.5, 0.5]
    ep = allocator.generate(plain, seed=53, ties=54)
    source = np.stack([service.labels(int(s))["source"] for s in ep["seeds"]])
    pairs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    reports = np.stack([rng.permutation(pairs) for _ in range(64)])
    truth = {
        "source": source,
        "truth": reports,
        "target": reports[np.arange(64), :, source],
    }
    lock = {"pred": rng.integers(2, size=(2, 3, 3, 2, 64, 4))}
    return plain, ep, lock, truth, score.summarize(ep, lock, truth)


class ImpactVerifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = fixture()

    def check(self, *args):
        with patch.multiple(verify, WORLD_SEED=53, RANK_SEED=54):
            return verify.verify(*args)

    def test_synthetic_sql_and_all_score_fields(self):
        result = self.check(*self.panel)
        counts = result["counts"]
        np.testing.assert_array_equal(counts[..., 2], counts[..., 0] + counts[..., 1])
        observed = self.panel[1]
        np.testing.assert_array_equal(observed["calls"].sum(-1), 24)
        for arm in (0, 2):
            np.testing.assert_array_equal(
                observed["choice"][0, :, arm], observed["choice"][1, :, arm]
            )

    def test_first_priority_excludes_future_and_respects_uncertainty(self):
        tie = np.arange(64)[None, :]
        uncertain = np.zeros((1, 64), dtype=bool)
        uncertain[0, [4, 6]] = True
        plain = np.zeros((2, 64, 4, 2))
        plain[:, 3, 0] = [1, -1]
        plain[:, 7, 1:] = [2, -2]
        calls = verify._calls(plain, uncertain, tie)
        for arm, wanted in enumerate(([0, 4, 6], [3, 4, 6], [0, 1, 2], [4, 6, 7])):
            np.testing.assert_array_equal(np.flatnonzero(calls[0, 0, arm, :8]), wanted)
        plain[:, :, 1:] = 0
        changed = verify._calls(plain, uncertain, tie)
        np.testing.assert_array_equal(changed[:, :, :3], calls[:, :, :3])
        self.assertFalse(np.array_equal(changed[:, :, 3], calls[:, :, 3]))

    def test_unobserved_reply_and_corruption_are_checked(self):
        plain, ep, lock, truth, scored = self.panel
        for checked in (False, True):
            altered = ep["observed"].copy()
            row = tuple(np.argwhere(ep["calls"] == checked)[0])
            a, b, reply = altered[row]
            altered[row + (2,)] = a + b - reply if checked else 0
            with self.assertRaises(AssertionError):
                self.check(plain, ep | {"observed": altered}, lock, truth, scored)

    def test_wrong_frozen_inputs_are_detected(self):
        plain, ep, lock, truth, scored = self.panel
        for key in ("tie", "errorRank", "changed", "choice", "calls", "group"):
            changed = ep[key].copy()
            changed.flat[0] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(plain, ep | {key: changed}, lock, truth, scored)
        altered = scored["effect"].copy()
        altered[1, 2] += 1 / 128
        with self.assertRaises(AssertionError):
            self.check(plain, ep, lock, truth, scored | {"effect": altered})

    def test_paired_effects_in_counts_and_cluster_boundaries(self):
        counts = np.zeros((2, 128, 4, 3, 3), dtype=np.int64)
        counts[:, :, 0, 0] = [9, 20, 29]
        counts[:, :, 1, 0] = [10, 20, 30]
        counts[:, :, 1, 1:] = [10, 16, 26]
        counts[1, 0, 1, 0] = [9, 20, 29]
        result = verify._paired(counts)
        np.testing.assert_array_equal(result["effect"][0], [1, 0, 1, 4, 4])
        np.testing.assert_array_equal(result["passed"], [True, False])
        np.testing.assert_array_equal(result["edit"], [True, False])
        counts[0, :, 1, 0] = [9, 20, 29]
        counts[0, :3, 1, 0] = [53, 20, 73]
        result = verify._paired(counts)
        self.assertGreater(result["effect"][0, 0], 1)
        self.assertEqual(result["ci"][0, 0, 0], 0)
        self.assertFalse(result["passed"][0])

    def test_single_source_choice_applies_to_all_four_requests(self):
        _, ep, _, truth, _ = self.panel
        pred = np.zeros((2, 3, 3, 2, 64, 4), dtype=np.int64)
        pred[:] = truth["truth"].transpose(2, 0, 1)
        result = verify.replay(ep, pred, truth)
        expected = 128 + 2 * result["sourceHits"]
        for method in range(3):
            np.testing.assert_array_equal(result["counts"][..., method, 2], expected)
        np.testing.assert_array_equal(result["effect"][:, 3:], 0)


if __name__ == "__main__":
    unittest.main()
