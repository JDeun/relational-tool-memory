import unittest

import rtm_repair_memoparallel_run as r
import torch
from test_repair_memocalc_run import Toy


class Live(Toy):
    def live(self, ids, d):
        return ids[:, :1] + d[:, :2], d.norm(dim=-1)


class Checks(unittest.TestCase):
    @torch.no_grad()
    def test_rotate(self):
        torch.manual_seed(81)
        torch.set_num_threads(1)
        t = Toy()
        rec = {k: torch.randn(64, t.width) for k in ("h", "skip", "aux")}
        rec["final"] = t.replay(**rec)
        rec["logits"] = t.project(rec["final"])
        key = torch.randn(64, 3, 19)
        tr, m = [r.tensor(x[:, :64], "cpu") for x in r.src.rotate()]
        nets, raw = r.fit(t, rec, key, tr, m, "cpu", steps=4)
        self.assertEqual(raw["loss"].shape, (7, 4))
        with self.assertRaises(ValueError):
            r.fit(t, rec, key, tr[:3], m, "cpu", steps=4)
        y, delta, gates, bound, _ = r.measure(t, rec, nets, key, "cpu")
        self.assertEqual(y.shape, (3, 64, 8, 2))
        self.assertTrue(torch.isfinite(y).all())
        for i in range(3):
            torch.testing.assert_close(y[i, :, 4], y[0, :, 4])
            torch.testing.assert_close(y[i, :, 7], rec["logits"])
            p = r.tensor(r.src.TRUST[i], "cpu").expand(len(key), -1)
            for j, path in enumerate(r.PATHS):
                f, d, g = r.read(nets[path], path, t, rec, key, p)
                torch.testing.assert_close(f, y[i, :, j])
                if j == 0:
                    torch.testing.assert_close(d, delta[i])
                    torch.testing.assert_close(g, gates[i])
        self.assertLessEqual(bound.max(), 0.025001)

    def test_batched_live(self):
        t = Live()
        lines = [[j] * (j % 3 + 1) for j in range(85)]
        d = torch.randn(3, len(lines), t.width)
        y, n = r.live_check(t, lines, d, "cpu")
        torch.testing.assert_close(y, d[:, :, :2] + torch.arange(85)[None, :, None])
        torch.testing.assert_close(n, d.norm(dim=-1))

    def test_matching(self):
        for w in (1024, 1536):
            budget = 2068 + 24 * w
            sizes = [r.size(r.select(w, p, budget)) for p in r.PATHS]
            self.assertEqual(sizes[:5], [budget] * 3 + [2052, 2043 + 16 * w])
            for n in sizes[5:]:
                self.assertLessEqual(n, budget)
