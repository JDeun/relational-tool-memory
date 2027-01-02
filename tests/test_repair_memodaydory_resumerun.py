"""Toy checks of paired state and resource accounting."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_resumerun as run
import torch


def toy(method, t):
    size = 65536
    common = t * (6144 + 64)
    extra = {
        "dense": size * (t - 1),
        "sparse": size * ((t - 1) // 11),
        "transport": 6144 * t,
    }[method]
    return {
        "method": method,
        "length": t,
        "threads": 1,
        "prePeakBytes": 90,
        "peakBytes": 105 if method == "transport" else 100,
        "growthBytes": 15 if method == "transport" else 10,
        "inputBytes": (t + 3) * 5184 + t * 3072,
        "cacheBytes": common + extra + size,
        "outputBytes": size,
        "buildNs": list(range(1, 16)),
        "editNs": [
            ([1, 3] * 3 if method == "transport" else [2, 4] * 3) for _ in range(15)
        ],
        "python": "test",
        "torch": "test",
        "platform": "test",
    }


class Measurement(unittest.TestCase):
    def test_verify_small_and_reject_changed_memory(self):
        inputs, repl = run.sample(23, torch.float64, 5)

        def small():
            yield "fixture", inputs, repl, (0, 3)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(run, "fixtures", small),
        ):
            root = Path(folder)
            run.capture(root)
            seal = run.io.sha(root / "resume.json")
            self.assertTrue(run.grid(root, seal)["restored"])
            with self.assertRaises(ValueError):
                run.grid(root, "unexpected")
            st, rd = run.forecast(inputs, repl, (0, 3), "transport")
            with (
                patch.object(run, "forecast", return_value=(st + 1, rd)),
                self.assertRaises(ArithmeticError),
            ):
                run.grid(root, seal)

    def test_original_untouched_including_zero_sign(self):
        self.assertFalse(run._same(torch.tensor([-0.0]), torch.tensor([0.0])))
        inputs, repl = run.sample(27, torch.float32, 4)

        def bad(cache, i, y):
            result = cache[0].clone()
            cache[0].fill_(10)
            return result

        with (
            patch.object(run, "edit", side_effect=bad),
            self.assertRaises(ArithmeticError),
        ):
            run.forecast(inputs, repl, (0,), "transport")

    def test_budget_edge_and_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for t in run.LENGTHS:
                for m in run.METHODS:
                    (root / f"{t}-{m}.json").write_text(json.dumps(toy(m, t)))
            result = run.timings(root)
            for v in result["lengths"].values():
                self.assertTrue(v["pass"])
                self.assertEqual(v["timing"]["transport"]["setupAndOne"][0], 10)
            r = toy("transport", 16)
            r.update(peakBytes=106, growthBytes=16)
            (root / "16-transport.json").write_text(json.dumps(r))
            self.assertFalse(run.timings(root)["lengths"]["16"]["pass"])
            r["cacheBytes"] += 1
            with self.assertRaises(ValueError):
                run.stats(r)
