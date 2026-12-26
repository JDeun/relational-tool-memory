import unittest

import numpy as np
import rtm_repair_reproduce as replay


class Reproduce(unittest.TestCase):
    def test_shape_and_kind(self):
        x = {"k": np.array([1, 2])}
        replay.compare(x, x)
        for y in ({}, {"k": np.array([[1, 2]])}, {"k": np.array([1.0, 2.0])}):
            with self.assertRaises(ValueError):
                replay.compare(x, y)

    def test_discrete_and_float_changes(self):
        for x in (True, 1, 1.0, "Qwen"):
            with self.assertRaises(AssertionError):
                replay.compare(
                    {"k": np.asarray(x)},
                    {
                        "k": np.asarray(
                            {bool: False, int: 2, float: 1.001, str: "Gemma"}[type(x)]
                        )
                    },
                )
        with self.assertRaises(ValueError):
            replay.compare({"k": np.asarray(np.nan)}, {"k": np.asarray(np.nan)})


class ReplayRange(unittest.TestCase):
    def test_inclusive(self):
        self.assertEqual(
            replay.select(7918, 7920),
            [
                (7918, "memoparallel", "data"),
                (7919, "memoparallel", "qwen"),
                (7920, "memoparallel", "gemma"),
            ],
        )
        self.assertEqual(replay.select()[0][0], 6879)
        self.assertEqual(replay.select(6879, 6879), replay.select()[:1])
        for lo, hi in ((6878, 6879), (7892, 7891), (0, None), (None, 999999)):
            with self.assertRaises(ValueError):
                replay.select(lo, hi)
        with self.assertRaises(ValueError):
            replay.replay(jobs=0)

    def test_parallel_prints_in_order(self):
        import io
        from contextlib import redirect_stdout

        logs = []
        for jobs in (1, 2):
            out = io.StringIO()
            with redirect_stdout(out):
                replay.replay(7924, 7925, jobs)
            logs.append(out.getvalue())
        self.assertEqual(logs[0], logs[1])
        self.assertEqual([s.split()[0] for s in logs[0].splitlines()], ["7924", "7925"])
