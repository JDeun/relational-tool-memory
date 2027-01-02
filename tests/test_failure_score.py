"""Hand-computed and synthetic policy checks, independent of any trial."""

import json
import unittest

import numpy as np
from failure_plan import plan, value
from failure_score import score


def tiny():
    a = np.zeros((3, 2, 2))
    a[0, 0, 0], a[1, 0, 1], a[2, 1, 1] = 0.4, 0.4, 0.2
    b = a.transpose(0, 2, 1)
    c = np.full((3, 2, 2), 1 / 12)
    d = np.zeros_like(c)
    d[2, 0, 0] = 1
    o = a.copy()
    o[0, 0, 0], o[1, 0, 1], o[2, 1, 1] = 0.5, 0.2, 0.3
    base = {
        "joint": np.stack((a, b, c, d)).tolist(),
        "trace": [[3, 4, 1], [4, 2, -1], [0, -1, -1], [2, -1, -1]],
    }
    edited = {
        "joint": [c.tolist() for _ in range(4)],
        "trace": [[0, -1, -1] for _ in range(4)],
    }
    return {
        "group": [0, 1, 2, 3],
        "n": [10, 10, 10, 10],
        "costs": [[1, 3], [3, 1], [2, 2], [2, 2]],
        "truth": [1, 2, 1, 2],
        "replies": [[0, 1], [1, 1], [1, 0], [0, 0]],
        "oracle": np.stack((o, b, c, d)).tolist(),
        "methods": {"a": {**base, "edit": edited, "undo": base, "redo": edited}},
    }


class FailureScoreTest(unittest.TestCase):
    def test_known(self):
        result = score(tiny())["a"]
        json.dumps(result, allow_nan=False)
        s = result["all"]
        self.assertEqual((s["both"], s["block"], s["path"]), (3, 3, 3))
        self.assertEqual((s["cost"], s["net"]), (5, 25))
        self.assertEqual((s["n0"], s["n1"], s["n2"]), (2, 1, 1))
        self.assertEqual((s["blind"], s["always"], s["forced_x"]), (1, 3, 1))
        self.assertEqual((s["fixed_net"], s["blind_net"]), (14, 10))
        self.assertEqual(
            (s["edited_lost"], s["recovered"], s["edited_changed"]), (3, 3, 3)
        )
        self.assertEqual((s["undo_equal"], s["redo_equal"]), (4, 4))
        self.assertAlmostEqual(result["group0"]["expected"], 6.9)
        self.assertAlmostEqual(result["group1"]["expected"], 6.6)
        self.assertAlmostEqual(s["final_nll"], np.log(3) / 4)
        self.assertAlmostEqual(s["prior_nll"], -np.log(0.4 * 0.2 / 3) / 4)
        for i in range(4):
            for k in ("cases", "both", "cost", "expected"):
                self.assertAlmostEqual(
                    result["omit" + str(i)][k] + result["group" + str(i)][k], s[k]
                )

    def test_bad_traces(self):
        for trace in (
            [4, 3, 1],
            [3, 3, 1],
            [3, 4, 0],
            [3, -1, -1],
            [3, 4, 4],
            [3, 0, -1],
        ):
            p = tiny()
            p["methods"]["a"]["trace"][0] = trace
            with self.assertRaises(ValueError):
                score(p)
        p = tiny()
        p["methods"]["a"]["redo"]["trace"][0] = [0, -1, 1]
        with self.assertRaises(ValueError):
            score(p)

    def test_conditionals(self):
        # Predetermined positive laws and every outcome pair.
        q = (1 + (np.arange(12 * 32).reshape(-1, 3, 2, 2) ** 2 + 1) % 31).astype(float)
        q /= q.sum(axis=(1, 2, 3), keepdims=True)
        q = np.repeat(q, 4, axis=0)
        b = len(q)
        replies = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (b // 4, 1))
        n = np.full(b, 2)
        prices = np.tile(
            [[1 / 16, 0.5], [0.25, 1 / 16], [1 / 16, 1 / 16], [1, 1]], (b // 4, 1)
        )
        trace = np.full((b, 3), -1)
        x = np.full(b, -1)
        y = np.full(b, -1)
        running = np.ones(b, dtype=bool)
        for j in range(3):
            a = plan(q, n, prices, x, y)
            trace[running, j] = a[running]
            x[a == 3] = replies[a == 3, 0]
            y[a == 4] = replies[a == 4, 1]
            running &= a >= 3
        p = {
            "group": [0] * b,
            "n": n,
            "costs": prices,
            "truth": [0] * b,
            "replies": replies,
            "oracle": q,
            "methods": {"synthetic": {"joint": q, "trace": trace}},
        }
        s = score(p)["synthetic"]
        self.assertAlmostEqual(s["all"]["expected"], value(q, n, prices).sum())
        self.assertIsNone(s["omit0"]["final_nll"])
        self.assertNotIn("edited_lost", s["all"])


if __name__ == "__main__":
    unittest.main()
