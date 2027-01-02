"""Unregistered synthetic cases for costed stop policies. No panel execution."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_commit_audit as audit
import rtm_repair_memodaydory_commit_run as run
from rtm_repair_memodaydory_commit_exact import solve
from rtm_repair_memodaydory_commit_policy import execute, plan, policies


class TestCommitPolicy(unittest.TestCase):
    def test_random_tables(self):
        rng = np.random.default_rng(5127)
        for n in (1, 2, 7, 15, 23):
            x = rng.integers(2, size=(n, 5))
            y = rng.integers(2, size=(n, 4))
            w = rng.integers(1, 12, size=n)
            for method in ("adaptive", "none"):
                self.assertEqual(plan(x, y, w, method), solve(x, y, w, method))
            trees = policies(x, y, w, y[0])
            for sig in x:
                for j, tree in enumerate(trees):
                    prediction, trace, cost = execute(tree, lambda i, sig=sig: sig[i])
                    expected, events, price = audit.trace(tree, sig)
                    self.assertEqual(prediction, expected)
                    self.assertEqual(price, cost)
                    self.assertEqual(
                        events[: len(trace)].tolist(), list(map(list, trace))
                    )
                    if j == 4:
                        self.assertTrue(all(a in (0, 2, 3) for a, _ in trace))

    def test_thresholds(self):
        x = [[1] * 5] * 2
        y = [[0, 1, 1, 0], [1, 0, 1, 0]]
        self.assertEqual(plan(x, y, [3, 1]), ((-1, (-1, -1, 1, 0)), 32, 0))
        self.assertEqual(plan(x, y, [4, 1]), ((-1, (0, 1, 1, 0)), 32, 0))
        with self.assertRaises(ValueError):
            plan(x, y, [0, 1])

    def test_no_extra_queries(self):
        leaf = (-1, (-1,) * 4)
        for j in (1, 4):
            child = (j, leaf, leaf)
            with self.assertRaises(ValueError):
                execute((1, child, child), lambda _: 0)
        used = []
        tree = (0, leaf, (1, leaf, leaf))
        data = run.decisions([[tree] * 9], 0, lambda k: used.append(k) or 1)
        self.assertEqual(used, [0, 1])
        self.assertTrue((data[2] == 3).all())

    def test_manifest_guards(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            with self.assertRaises(ValueError):
                run.collect(folder, "outcomes", ["a"])
            with self.assertRaises(ValueError):
                audit.audit(folder, ["a", "b"])
            (folder / "memory.json").write_text("{}")
            with self.assertRaises(ValueError):
                run.collect(folder, "choices", ["bad"])
            self.assertFalse((folder / "choices.json").exists())
