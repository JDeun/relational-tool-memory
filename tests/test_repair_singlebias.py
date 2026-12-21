import unittest

import numpy as np
import rtm_repair_dispatch_data as d
import rtm_repair_dispatch_verify as audit
import rtm_repair_dispatchgate_verify as previous
import rtm_repair_singlebias_policy as src
import rtm_repair_singlebias_score as score
import rtm_repair_singlebias_verify as verify


class SingleBias(unittest.TestCase):
    def test_canonical_opposite_order(self):
        raw = np.broadcast_to(d.SIGNS[:, 0], (48, 2, 4))
        out = src.canonical(raw)
        np.testing.assert_array_equal(out[:, 0], d.SIGNS.T)

    def test_no_label_or_other_display_at_read_time(self):
        rng = np.random.default_rng(6907)
        raw = {
            key: rng.normal(size=shape)
            for key, shape in {
                "base": (96, 2, 2),
                "gradient": (96, 2, 2, 3),
                "unit": (2, 3),
                "signed": (48, 2, 4, 2),
                "literal": (48, 2, 4, 2),
                "route": (48, 2, 2),
            }.items()
        }
        lang = np.arange(96) % 2
        off, _, choice = src.forecast(raw, lang, np.zeros(48))
        for name in ("signed", "literal", "route"):
            raw[name][:, 1] *= -100
        raw["base"][48:] += np.array([100.0, -100.0])
        changed, _, after = src.forecast(raw, lang, np.zeros(48))
        np.testing.assert_array_equal(off, changed)
        np.testing.assert_array_equal(choice[0, 0], after[0, 0])
        np.testing.assert_array_equal(choice[4], choice[5])

    def test_tied_blocks_cannot_be_split(self):
        self.assertEqual(
            score.sweep(np.array([4.0, 4.0]), np.array([0.25, -0.25])), 0.5
        )
        self.assertEqual(
            score.sweep(np.array([5.0, 4.0]), np.array([0.25, -0.25])), 0.75
        )
        with self.assertRaises(ValueError):
            score.sweep(np.array([np.nan]), np.array([0.0]))

    def test_brute_cut_with_repeated_scores(self):
        rng = np.random.default_rng(6909)
        raw = rng.integers(-4, 5, size=(2, 2, 48, 4)).astype(float)
        lang = np.arange(48) % 2
        side = rng.integers(2, size=48)
        flip = np.zeros((17, 21))
        flip[:, [2, 18]] = 0.75
        a = score.ceiling(audit.transitions(flip), raw, lang, side)
        b, cuts = verify.enumerate_cuts(raw, lang, side, previous.moments(flip))
        np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)
        self.assertTrue((cuts <= 10).all())

    def test_wrong_language_on_reverse_display(self):
        prompts = d.inputs()["prompt"].copy()
        x = src.language(prompts)
        prompts[0, 1] = prompts[np.flatnonzero(x != x[0])[0], 1]
        with self.assertRaises(ValueError):
            src.language(prompts)
