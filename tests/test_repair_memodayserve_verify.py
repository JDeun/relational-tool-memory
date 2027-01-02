"""Synthetic serving checks without any research archives or GPU calls."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayserve_verify as verify
from rtm_repair_memodaytransfer_service import inputs, labels


def trace():
    shape = (2, 6, 64)
    choice = np.arange(64) % 2
    future = np.tile([6, 2], (64, 4, 1))
    target = future[np.arange(64), :, choice]
    scores = np.zeros((*shape, 4, 2, 8), dtype=np.float32)
    scores[:, 1:, ..., 0, 7] = 10  # not offered
    scores[:, 2:4, ..., 0, 6] = 1
    scores[:, 4:, ..., 0, 6] = 1
    scores[:, 4:, ..., 1, 2] = 1
    pred = np.broadcast_to(target, (*shape, 4)).copy()
    pred[:, 1] = 2
    pred[:, 2:4] = 6
    elapsed = np.full(shape, 4.0)
    elapsed[1] = 3.0
    completed = np.stack(
        [
            elapsed[0, ..., None] * np.arange(1, 5) / 4,
            np.repeat(elapsed[1, ..., None], 4, axis=-1),
        ]
    )
    energy = np.tile([1000, 2000], (2, 6, 8, 1))
    energy[:, 0] = -1
    raw = {
        "scores": scores,
        "pred": pred,
        "wallMs": elapsed,
        "cpuMs": elapsed / 2,
        "completedMs": completed,
        "mJ": energy,
        "peakExtra": np.zeros(shape, dtype=np.int64),
        "tokens": np.zeros(shape, dtype=np.int64),
        "cacheBytes": np.zeros(shape, dtype=np.int64),
    }
    return raw, future, choice, target, pred.copy()


class ServeVerifyTest(unittest.TestCase):
    def test_sources_ties_and_unoffered_logits(self):
        out = verify.audit(*trace())
        np.testing.assert_array_equal(out["hits"], [[256, 128, 128, 128, 256, 256]] * 2)
        np.testing.assert_array_equal(out["match"], 256)
        np.testing.assert_array_equal(out["directWin"], False)
        np.testing.assert_allclose(out["interval"], 0.75)
        self.assertTrue(out["faster"])
        self.assertTrue(out["lean"])
        args = trace()
        # These differences are distinguishable only after float64 promotion.
        scores = args[0]["scores"]
        scores[0, 4, 0, 0, 1, 6] = -1e8
        scores[0, 4, 0, 0, 1, 2] = -1e8
        self.assertTrue(verify.audit(*args)["lean"])

    def test_accuracy_agreement_latency_and_memory_boundaries(self):
        args = trace()
        raw, _, _, _, locked = args
        raw["peakExtra"][1, 4, 0] = 1
        for n in (2, 3):
            raw["scores"][1, 4, 0, :n] = 0
            raw["pred"][1, 4, 0, :n] = locked[1, 4, 0, :n] = 2
            out = verify.audit(*args)
            self.assertEqual(out["match"][4], 256 - n)
            self.assertEqual(out["faster"], n == 2)
            self.assertFalse(out["lean"])
        args = trace()
        raw = args[0]
        raw["wallMs"][1, 4, :4] = 5
        raw["completedMs"][1, 4, :4] = 5
        out = verify.audit(*args)
        self.assertEqual(out["wallQuantile"][1, 4, 0], 3)
        self.assertGreater(out["wallQuantile"][1, 4, 1], 3)
        self.assertFalse(out["faster"])

    def test_missing_energy_never_counts_as_free(self):
        args = trace()
        args[0]["mJ"][0, 4, 2] = 1000
        args[0]["mJ"][1, 5, 1] = -1
        out = verify.audit(*args)
        np.testing.assert_array_equal(out["energyJ"][:, 0], -1)
        self.assertEqual(out["energyJ"][0, 4], -1)
        self.assertEqual(out["joulesPerCorrect"][1, 5], -1)
        self.assertEqual(out["joulesPerCorrect"][1, 4], 8 / 256)

    def test_invalid_locks_and_completions(self):
        args = trace()
        args[-1][1, 2, 0, 0] = 7
        with self.assertRaises(AssertionError):
            verify.audit(*args)
        for mode in (0, 1):
            args = trace()
            args[0]["completedMs"][mode, 0, 0, 0] = 10
            with self.assertRaises(ValueError):
                verify.audit(*args)

    def test_seeded_evidence_and_rejection_of_changed_choices(self):
        with patch.multiple(verify.data, SEED=119, TIES=120):
            raw = inputs(119, 120)
            obs = {
                k: v[0] if k in ("calls", "choice", "probe") else v
                for k, v in raw.items()
            }
            ep = {
                "choice": obs["choice"].copy(),
                "order": np.stack(
                    [
                        np.random.default_rng(876303 + j).permutation(12)
                        for j in range(8)
                    ]
                ),
            }
            target = labels(119)["target"]
            verify.evidence(obs, ep, target)
            ep["choice"][1] ^= 1
            with self.assertRaises(AssertionError):
                verify.evidence(obs, ep, target)


if __name__ == "__main__":
    unittest.main()
