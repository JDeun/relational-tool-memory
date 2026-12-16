"""Target-free self tests for R932 transfer pairing and read auditing."""

import unittest

import numpy as np
import rtm_recheck_transfer_bundle as bundle


class TransferReadTests(unittest.TestCase):
    def test_frozen_and_trained_reads(self):
        rng = np.random.default_rng(93201)
        margins = rng.uniform(-0.25, 0.25, size=(128, 27))
        trained = rng.random(3456)
        table = np.stack([np.full_like(trained, 0.5), trained, trained - 0.5], -1)
        choices, trace = bundle.internal.train.sequential(
            margins, lambda ids: table[ids, 2].tolist()
        )
        proof = {
            "run": 932,
            "model": "m",
            "inputs": "k",
            "outputs": table.tolist(),
            "trace": trace,
            "pairs": choices,
            "seconds": 1,
            "prefixSeconds": 1,
            "peakBytes": 1,
        }
        selected, meta = bundle.verify(proof, "m", "k", margins)
        self.assertEqual(selected, choices)
        self.assertEqual(meta["maxDelta"], 0)
        for field, value in (
            ("model", "wrong"),
            ("inputs", "wrong"),
            ("pairs", [-1] * 128),
            ("trace", trace[::-1]),
        ):
            with self.assertRaises(AssertionError):
                bundle.verify(proof | {field: value}, "m", "k", margins)
        trace[0][1] += 0.01
        with self.assertRaises(AssertionError):
            bundle.verify(proof, "m", "k", margins)

    def test_unreached_branch_does_not_change_choice(self):
        margin = np.zeros((128, 27))
        pairs, trace = bundle.internal.train.sequential(
            margin, lambda ids: [1.0] * len(ids)
        )
        for i in range(128):
            self.assertEqual(pairs[i], 0)
        self.assertEqual(len(trace), 256)
        self.assertEqual({idx % 27 for idx, _ in trace}, {0, 2})
