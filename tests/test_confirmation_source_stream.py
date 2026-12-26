import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stream as m


class SourceStream(unittest.TestCase):
    def test_registered_seeds_and_temporal_orientation(self):
        shape = (96, 32)
        for i in range(3):
            stream = m.training(i)
            rng = np.random.default_rng([5628, i])
            length = rng.choice([8, 12, 24], size=shape)
            timing = rng.choice([0, 0, 1, 2], size=shape)
            current = rng.integers(2, size=shape)
            kind = current[..., None] ^ (np.arange(3) < timing[..., None])
            counts = rng.binomial(length[..., None], m.Q[kind])
            for key, expected in (
                ("m", length),
                ("timing", timing),
                ("current", current),
                ("counts", counts),
            ):
                np.testing.assert_array_equal(stream["train_" + key], expected)
            self.assertFalse((stream["train_m"] == 16).any())
        with self.assertRaises(ValueError):
            m.training(3)

    def test_extra_bit_including_degenerate_priors(self):
        p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
        check = m.check(p)
        event = np.stack((1 - p, p), axis=1)[:, :, None] * np.stack(
            (1 - m.Q, m.Q), axis=1
        )
        post = event[:, 1] / event.sum(1)
        after = (event * (post[:, None] - np.arange(2)[:, None]) ** 2).sum((1, 2))
        np.testing.assert_allclose(check["updated"], post)
        np.testing.assert_allclose(check["gain"], p * (1 - p) - after, atol=1e-15)
        np.testing.assert_array_equal(
            check["probe"], [False, False, True, False, False]
        )
        with self.assertRaises(ValueError):
            m.check(np.nan)

    def test_archive_marginals_and_controls(self):
        with np.load(m.RAW) as f:
            self.assertEqual(int(f["run"]), 5628)
            np.testing.assert_array_equal(f["grid"] @ [289, 17, 1], np.arange(4913))
            np.testing.assert_allclose(f["joint"].sum(0), m.PRIOR, atol=1e-13, rtol=0)
            np.testing.assert_allclose(f["posterior"].sum(2), f["timing"])
            np.testing.assert_allclose(f["posterior"][:, :, 1].sum(1), f["current"])
            np.testing.assert_array_equal(f["probe"], f["gain"] > m.COST)
            result = m.evaluate(f["current"], f["joint"])
            for arm in ("prior", "recent", "all"):
                self.assertLess(
                    result["selectedWithCost"],
                    m.evaluate(f[arm], f["joint"])["selectedWithCost"],
                )
            for control in ("brier", "alwaysWithCost", "randomWithCost"):
                self.assertLess(result["selectedWithCost"], result[control])

    def test_order_and_middle_event_recovery(self):
        grid = np.array([[0, 4, 3], [4, 0, 3]])
        initial = m.posterior(grid)[1]
        self.assertNotAlmostEqual(initial[0, :, 1].sum(), initial[1, :, 1].sum())
        damaged = grid.copy()
        damaged[:, 1] = 16 - damaged[:, 1]
        self.assertFalse(np.array_equal(m.posterior(damaged)[1], initial))
        damaged[:, 1] = 16 - damaged[:, 1]
        np.testing.assert_array_equal(m.posterior(damaged)[1], initial)
