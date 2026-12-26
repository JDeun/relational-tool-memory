"""Synthetic action and timing checks for the joint hazard audit."""

import unittest

import numpy as np
import rtm_repair_hazard_policy as original
import rtm_repair_hazard_verify as audit


def mock_stream(n=720):
    rng = np.random.default_rng(681501)
    shape = (1, 2, n)
    p = rng.random((2, 48))
    x, y = rng.uniform(-1, 1, size=(2, 2, *shape))
    w = {
        "ticket": rng.integers(0, 5, size=shape),
        "style": rng.integers(0, 8, size=shape),
        "action": rng.choice([-1, 1], size=shape),
        "bit": rng.integers(0, 2, size=(3, *shape)),
        "q": rng.random(size=(2, 3, *shape)),
        "x": x,
        "y": y,
    }
    return p, w


class TestHazardVerify(unittest.TestCase):
    def test_first_style_key_and_delayed_hypotheses(self):
        ticket = np.array([[[0, 0, 0, 1, 0, 0]]])
        style = np.array([[[1, 2, 1, 1, 1, 2]]])
        p = np.ones((1, 2))
        q = np.array([[[[[0.3, 0.7, 0.6, 0.6, 0.3, 0.9]]]]])
        inputs = np.ones_like(ticket, dtype=float)[None]
        c, h, w = audit.replay(
            p, ticket, style, q, inputs, inputs, np.ones_like(ticket), inputs
        )
        np.testing.assert_array_equal(c[0, 11, 0, 0, 0, 0], [1, 1, -1, 1, 1, -1])
        np.testing.assert_array_equal(c[0, 10, 0, 0, 0, 0], [-1, 1, 1, 1, -1, 1])
        np.testing.assert_allclose(h[..., 0:2, :], 0.25, atol=1e-15, rtol=0)
        prior = np.array([0.8275, 0.4, 0.61375 + 0.21375 * (2 * 0.3 - 1)])
        discount = np.mean(audit.HAZARDS)
        expected = (1 - discount) * prior / prior.sum() + discount / 3
        np.testing.assert_allclose(w[0, 0, 0, 0, 0, 1], expected, atol=1e-15, rtol=0)
        self.assertGreater(np.ptp(h[..., 2, :]), 0.0)

    def test_whole_panel_and_bad_outcome(self):
        p, bank = mock_stream()
        args = (bank["ticket"], bank["x"], bank["y"], bank["action"])

        def run(bit):
            parts = [
                original.play(
                    p[i], args[0], bank["q"][i], *args[1:], bit, bank["style"]
                )
                for i in range(2)
            ]
            return [np.stack(x) for x in zip(*parts, strict=True)]

        wrong = bank["bit"].copy()
        wrong[..., 313] ^= 1
        clean, hazard, trust = run(bank["bit"])
        bad = run(wrong)[0]
        fixture = {
            "choice": clean,
            "badChoice": bad,
            "fixedChoice": clean.copy(),
            "hazard": hazard.astype(np.float32),
            "trust": trust.astype(np.float32),
            "restored": np.ones(trust.shape[:-2], bool),
        }
        start, stop = np.array([[173, 201]]), np.array([[458, 475]])
        edge = np.full(bank["bit"].shape, -0.75)
        rates = 0.61375 - 0.75 * 0.21375 * clean
        time = np.arange(720)
        first, last = start[..., None], stop[..., None]
        masks = (
            time < first,
            (time >= first) & (time < last),
            time >= last,
            time >= 0,
            time >= first,
        )
        path = np.stack([(rates * u).sum(-1) / u.sum(-1) for u in masks], -1)
        score = {"start": start, "stop": stop, "edge": edge, "path": path}
        result = audit.check(p, bank, fixture, score)
        for key in ("hazardError", "trustError"):
            self.assertLess(result[key].max(), 6e-8)
        self.assertLess(result["pathError"].max(), 1e-12)
        self.assertTrue(result["restored"].all())
        self.assertEqual(result["changed"][:, [6, 7, 10, 11]].sum(), 0)
        self.assertGreater(result["changed"].sum(), 0)
        fixture["fixedChoice"].flat[-1] = -1 if clean.flat[-1] != -1 else 1
        with self.assertRaises(AssertionError):
            audit.check(p, bank, fixture, score)

    def test_counterfactual_switch_boundaries(self):
        start, stop = np.array([[154, 241]]), np.array([[447, 501]])
        values = np.zeros((1, 1, 1, 1, 1, 2, 720), np.int8)
        values[..., 0, :154] = 1
        values[..., 1, 501:] = -1
        edge = np.ones((1, 1, 2, 720))
        grades = audit.periods(values, edge, start, stop).reshape(2, 5)
        np.testing.assert_allclose(
            grades[:, :3], [[0.8275, 0.61375, 0.61375], [0.61375, 0.61375, 0.4]]
        )
        np.testing.assert_allclose(
            grades[:, 3], 0.61375 + 0.21375 * np.array([154, -219]) / 720
        )
        np.testing.assert_allclose(
            grades[:, 4], 0.61375 + 0.21375 * np.array([0, -219 / 479])
        )
        with self.assertRaises(ValueError):
            audit.periods(values, edge, start, start)

    def test_style_and_ties(self):
        p, w = mock_stream(16)
        w["x"].fill(1e-12)
        w["y"].fill(0)
        choices, *_ = audit.replay(p, *(w[k] for k in (*audit.PUBLIC, "bit")))
        self.assertFalse(choices.any())
        w["style"].flat[0] = 8
        with self.assertRaises(ValueError):
            audit.replay(p, *(w[k] for k in (*audit.PUBLIC, "bit")))
