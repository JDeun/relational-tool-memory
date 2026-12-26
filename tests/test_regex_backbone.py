import unittest

import numpy as np
import rtm_regex_backbone as b
import rtm_regex_backbone_inputs as pack


class ConditionalFit(unittest.TestCase):
    def test_actions_match_frozen_planner(self):
        rng = np.random.default_rng(57893)
        probabilities = rng.uniform(0.01, 0.999, (3, 7, 107, 3))
        with np.load(pack.DEST.with_suffix(".npz")) as v:
            a, budget = v["c2"], v["c3"]
        expected = pack.previous.shared.choose(probabilities, a, budget)
        for i, h in enumerate((1, 4, 16)):
            actual = b.decide(probabilities, a, budget, horizon=h)
            for key, part in (
                ("verify", 0),
                ("first", slice(1, 3)),
                ("later", slice(3, 5)),
            ):
                np.testing.assert_array_equal(
                    actual[..., part], expected[key][:, :, :, i]
                )

    def test_selected_development_rows_only(self):
        rng = np.random.default_rng(57894)
        x = rng.normal(size=(256, 5, 16))
        p = rng.uniform(0.1, 0.9, size=(256, 3))
        labels = rng.integers(2, size=(192, 2), dtype=np.uint8)
        first = b.fit_one(x, p, labels)
        self.assertTrue((np.diff(first["lossTrace"], axis=-1) <= 0).all())
        x[192:] += 50
        p[192:] = 0.82
        second = b.fit_one(x, p, labels)
        np.testing.assert_array_equal(first["coef"], second["coef"])
        labels[labels[:, 0] == 1, 1] ^= 1
        third = b.fit_one(x, p, labels)
        np.testing.assert_array_equal(first["coef"][:2], third["coef"][:2])
        self.assertGreater(abs(first["coef"][2] - third["coef"][2]).max(), 1e-6)

    def test_locked_read_and_replay(self):
        a = b.read(pack.DEST.with_suffix(".npz"))
        self.assertEqual(set(a), {"states", "base", "labels", "controls", "c2", "c3"})
        np.testing.assert_array_equal(
            a["states"][:, 8192:10240], a["states"][:, -2048:]
        )
        self.assertEqual(a["labels"].shape, (8192, 2))
