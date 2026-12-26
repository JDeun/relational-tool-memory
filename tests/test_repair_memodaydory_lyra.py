import unittest

import rtm_repair_memodaydory_lyra as r
import torch


class TestHeads(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([0, 7])
        self.x = r.signs(self.ids)
        self.t = torch.arange(24, dtype=torch.double) / 37
        self.ctx = r.u.context(28, self.x)

    def test_bits(self):
        self.assertEqual(
            r.signs(torch.tensor([3, 4])).tolist(), [[1, 1, -1], [-1, -1, 1]]
        )

    def test_touched(self):
        mem = self.ctx[1]
        state = r.write(mem, self.x, self.t)
        saved = state.clone()
        new = r.correct(mem, state, self.ids, 2, self.t)
        self.assertEqual(new.tolist(), [2, 5])
        self.assertTrue(torch.equal(state[:, [0, 2, 3]], saved[:, [0, 2, 3]]))
        self.assertTrue(torch.equal(state, r.write(mem, r.signs(new), self.t)))
        r.correct(mem, state, new, 2, self.t)
        self.assertTrue(torch.equal(state, saved))

    def test_rank(self):
        self.assertEqual(
            torch.linalg.matrix_rank(r.factors(self.t)).tolist(), [1, 1, 1]
        )

    def test_analytic(self):
        m = r.compute(self.ctx, self.x, self.t, "matrix")
        for k in ("literal", "exact"):
            torch.testing.assert_close(
                m, r.compute(self.ctx, self.x, self.t, k), rtol=0, atol=1e-12
            )

    def test_unseen(self):
        y, w = r.target({"counts": [0, 8], "hits": [0, 64]})
        self.assertEqual(float(y[0]), 0.86)
        self.assertEqual(float(w[0]), 1 / 3)

    def test_bad(self):
        with self.assertRaises(ValueError):
            r.correct(self.ctx[1], None, self.ids, 8, self.t)

    def test_replay_json(self):
        import json

        freq = torch.zeros(256, dtype=torch.long)
        freq[1] = 2
        hits = freq * 7
        data = json.loads(json.dumps(r.m.summarize(freq, hits, (1, 4, 8))))
        self.assertEqual(r.m.summarize(freq, hits, data["masks"]), data)
