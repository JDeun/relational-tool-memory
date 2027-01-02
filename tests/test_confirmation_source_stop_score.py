import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_score as study


class TestStopScore(unittest.TestCase):
    def test_order(self):
        s = study.live.rows()
        self.assertEqual(len(s), len(study.TRAIN))
        self.assertEqual(study.TRAIN.sum(), 1152)
        self.assertEqual((~study.TRAIN).sum(), 1296)
        req = (s[:, 1] % 2 == 1) & (s[:, 2] > s[:, 3])
        a = study.policies(req.astype(float)[None])[0]
        for row, expected in zip(s, req, strict=True):
            length, d, i, j = row
            self.assertEqual(a[study.live.LENGTH.index(length), d, i, j], expected)
        self.assertFalse(a[:, -1].any())

    def test_fixed(self):
        scores = np.vstack(
            [np.where(study.live.rows()[:, 1] < k, 1.0, 0.0) for k in range(9)]
        )
        acts = study.policies(scores)
        q = np.array([0.17, 0.61])
        random = np.random.default_rng(13)
        events = {3: random.random((2, len(study.old.DEPTH), 4, 2))}
        s = study.apply_policy(events, acts, q)
        np.testing.assert_allclose(s["weighted"], s["fixed"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            s["count"],
            np.broadcast_to(np.arange(9)[:, None, None], (9, 4, 2)),
            atol=1e-12,
            rtol=0,
        )

    def test_gate(self):
        w = np.full((3, 2, 10, 4), 0.2)
        w[:, :, 0] = 0.1
        w[:, :, -1] = 0.1
        _doc, f = study.summarize(
            {
                "weighted": w,
                "fixed": np.full((3, 2, 9, 4), 0.15),
                "count": np.zeros((3, 10, 4, 2)),
            },
            np.ones((3, 9, 2)),
        )
        self.assertTrue(f[..., :-1].all())
        self.assertFalse(f[..., -1].any())
        w[1, 0, 0, 0] = 0.102
        __doc, f = study.summarize(
            {
                "weighted": w,
                "fixed": np.full((3, 2, 9, 4), 0.15),
                "count": np.zeros((3, 10, 4, 2)),
            },
            np.ones((3, 9, 2)),
        )
        self.assertFalse(f[1, 0, 2])
