"""Check future-observation credit against a one-intervention replay."""

import unittest

import numpy as np
import rtm_carry_reuse as study
import rtm_carry_reuse_score as score
import rtm_carry_state_checks as dense


class ReuseTests(unittest.TestCase):
    def test_one_intervention(self):
        *_, row, s = dense.inputs(7, 16)
        credit = study.single(study.trial.compress(row), s)
        for j in (0, 1, 5, 12, 15):
            one = np.zeros((1 + len(s), 16, 3))
            one[1:, j] = s[:, j]
            obs = np.empty(one.shape[:2])
            dense.state.kernel(row, one, observation_out=obs)
            ratio = np.log(obs[1:] / obs[:1]).cumsum(-1)
            np.testing.assert_allclose(ratio[:, : j + 1], 0, rtol=0, atol=1e-12)
            for lag in range(min(4, 16 - j)):
                np.testing.assert_allclose(
                    ratio[:, j + lag], credit[:, j + lag, lag], rtol=0, atol=1e-12
                )

    def test_prefix_and_zero(self):
        *_, row, s = dense.inputs(5, 16)
        a = study.evaluate(row, s)
        alt = tuple(x.copy() for x in row)
        alt[-1][7:] *= 0.1
        s[:, 7:, 1] += 1
        b = study.evaluate(alt, s)
        for p, q in zip(a, b, strict=True):
            np.testing.assert_array_equal(p[..., :7], q[..., :7])
        self.assertGreater(abs(a[0] - b[0]).max(), 1e-6)
        zero, full, choose, codes, ratio = study.evaluate(row, np.zeros_like(s))
        self.assertFalse(choose.any())
        np.testing.assert_array_equal(codes, 1)
        np.testing.assert_allclose(ratio, 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            zero, np.broadcast_to(full[:, None], zero.shape), atol=1e-12, rtol=0
        )

    def test_resume_excludes_first_use(self):
        a = np.array(
            [[0, 0, 1, 0, 1, 0, 1], [0, 0, 0, 1, 1, 1, 0], [1, 0, 1, 1, 0, 0, 1]], bool
        )
        self.assertEqual(
            study.usage(a),
            {
                "uses": [3, 3, 4],
                "stop": [2, 1, 2],
                "resume": [2, 0, 2],
                "resumedHistories": 2,
            },
        )

    def test_continuing_and_repeated_visits(self):
        active = np.array([[0, 1, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 0, 0, 0, 0]], bool)
        short = np.full(active.shape, 0.5)
        y = np.ones(active.shape)
        p = np.where(active, 0.75, 0.5)
        result = score.entries(p[None], short[None], y[None], active[None])
        self.assertEqual(
            [result[k]["n"] for k in ("initial", "resume", "continuing")], [2, 2, 2]
        )
        self.assertAlmostEqual(result["resume"]["mean"], 0.1875)
        self.assertAlmostEqual(result["resume"]["contribution"], 0.1875 / 8)
        prefix = score.starts(active[:, :4])
        for k, v in score.starts(active).items():
            np.testing.assert_array_equal(prefix[k], v[:, :4])
