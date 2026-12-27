import json
import unittest

import rtm_repair_memodaydory_sardine as s
import torch


class SardineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s.o.t.setup()
        cls.env = s.schedule(9301001, 1)[0]
        cls.stack = s.o.t.make(cls.env["net"])
        cls.axis = s.direction(cls.env["direction"])

    def test_independent_splits_and_dimensions(self):
        seeds = [
            v
            for gap in s.GAPS
            for part in self.env[str(gap)].values()
            for v in part.values()
        ]
        self.assertEqual(len(set(seeds)), 36)
        self.assertAlmostEqual(float(self.axis.norm()), 1)
        words, c = s.draw(self.env["2"]["test"], self.axis, 2, 5)
        self.assertEqual(words.shape, (5, 4, 8))
        self.assertTrue((c.abs() == 1).all())
        view = s.extract(self.stack, words)
        for key in s.FEATURES:
            self.assertEqual(view.features[key].size(1), 16 if key == "both" else 8)
        self.assertTrue(torch.equal(view.features["0"], words[:, -1]))
        self.assertTrue(torch.equal(view.features["first"], words[:, 0]))
        self.assertTrue(torch.equal(view.features["both"][:, 8:], words[:, -1]))

    def test_temporary_queries_and_unmodified_cache(self):
        words, _ = s.draw(self.env["0"]["test"], self.axis, 0, 4)
        view = s.extract(self.stack, words)
        score = torch.tensor([0.75, -0.35, 0.1, -1.8], dtype=s.D)
        for tap in view.taps.values():
            q = tap.step.q.clone()
            self.assertTrue(torch.equal(s.f.sign(s.write(tap, score)), s.f.sign(score)))
            self.assertTrue(
                torch.equal(s.f.sign(s.write(tap, score, -1)), s.f.sign(-score))
            )
            self.assertLess(float(s.write(tap, score, 0).abs().max()), 1e-10)
            self.assertTrue(torch.isfinite(s.write(tap, score, None)).all())
            self.assertTrue(s.f.equal(q, tap.step.q))
        s.check(self.stack, words, view)

    def test_no_intercept_and_validation_selection(self):
        x = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=s.D)
        noise = torch.ones((4, 1), dtype=s.D)
        feats = {"0": noise, "2": x[:, None], "4": noise}
        w, meta, key = s.fit((feats, x), (feats, x))
        self.assertEqual(key, "2")
        self.assertEqual(meta[key]["penalty"], 0.001)
        self.assertAlmostEqual(float(w["0"][0]), 0)
        self.assertAlmostEqual(float(w[key][0]), 4 / 4.001)

    def test_small_split_and_aggregate(self):
        row = s.trial(
            self.stack, self.axis, 0, self.env["0"], train=12, valid=5, test=4
        )
        self.assertEqual(row["protected"], 4)
        self.assertEqual(row["arms"]["direct"]["different"], 0)
        self.assertEqual(row["arms"]["input"], row["arms"]["0"])
        self.assertEqual(row["arms"]["erase"]["hit"], row["source_positive"])
        summary = s.summary([row, row])
        for v in summary["arms"].values():
            self.assertEqual(v["loo"] * 2, v["gap"])
        json.dumps(summary, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
