import unittest

import numpy as np
import rtm_repair_memodaypair_data as d


class DayPairDataTest(unittest.TestCase):
    def test_training_fork_and_public_tree(self):
        a, h = np.zeros((3, 4, 8), int), np.ones((3, 8), int)
        train = {
            "a": np.ones((8, 4, 8), int),
            "h": np.zeros((8, 8), int),
            "y": np.arange(8 * 4 * 8).reshape(8, 4, 8),
            "b": object(),
            "d": object(),
            "retain": object(),
        }
        source = {"prompts": object(), "general": object(), "trainY": object()}
        forks = np.array([1, 2, 0, 3, 2, 3, 0, 1])

        def plan(catalog, history):
            first = catalog[:, 0, 0]
            second = history[:, :4] + [0, 2, 2, 0]
            return {
                "first": first,
                "second": second,
                "oracle": object(),
                "mass": object(),
            }

        panel = d._panel(train, forks, a, h, source, plan)
        self.assertEqual(
            set(panel),
            {
                "trainA",
                "trainH",
                "trainY",
                "trainFirst",
                "trainSecond",
                "a",
                "h",
                "first",
                "second",
                "prompts",
                "general",
            },
        )
        for key, ref in (
            ("trainA", train["a"]),
            ("trainH", train["h"]),
            ("a", a),
            ("h", h),
            ("prompts", source["prompts"]),
            ("general", source["general"]),
        ):
            self.assertIs(panel[key], ref)
        expected = np.stack([train["y"][i, fork] for i, fork in enumerate(forks)])
        np.testing.assert_array_equal(panel["trainY"], expected)
        np.testing.assert_array_equal(panel["trainFirst"], np.ones(8))
        np.testing.assert_array_equal(panel["first"], np.zeros(3))
        np.testing.assert_array_equal(
            panel["trainSecond"], np.tile([0, 2, 2, 0], (8, 1))
        )
        np.testing.assert_array_equal(panel["second"], np.tile([1, 3, 3, 1], (3, 1)))

    def test_bad_tree(self):
        for row in (
            [1, 2, 3, 4],
            [1, 2, 0, 3],
            [1, 2],
            [1, 2, 3, -1],
            [1.0, 2.0, 3.0, 1.0],
        ):

            def plan(a, h, row=row):
                return {"first": np.array([0]), "second": np.array([row])}

            with self.assertRaises(ValueError):
                d._tree(plan, np.zeros((1, 4, 8), int), np.zeros((1, 8), int))

    def test_run_ids(self):
        for n, label in enumerate(
            ("data", "qwen", "gemma", "policy", "score", "verify"), 8383
        ):
            self.assertEqual(
                d.file(n, label).name,
                f"rtm-autoresearch-{n}-prefix-repair-memodaypair-{label}.json",
            )
        for n, label in ((8382, "verify"), (8383, "policy"), (8389, "data")):
            with self.assertRaises(ValueError):
                d.file(n, label)
