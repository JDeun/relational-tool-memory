"""R2924 checks for the no-harm feasibility diagnostic."""

import unittest

import rtm_carry_online_current_confirmed_limits as test


class Reach(unittest.TestCase):
    def test_separate_relaxations(self):
        rows = {
            f"{i}/fault": {"span": [0.0, 1.0], "means": dict.fromkeys(test.STAGES, 0.0)}
            for i in range(20)
        }
        rows["0/fault"]["means"].update(both=-0.1, wrong=-0.1)
        rows["1/fault"]["means"].update(both=-0.1, later=-0.1)
        rows["0/fault"]["span"] = [0.2, 0.3]
        self.assertEqual(test.summarize(rows)["intersection"], [0.2, 0.3])
        rows["1/fault"]["span"] = [0.4, 1.0]
        rows["2/all"] = {"span": None, "means": dict.fromkeys(test.STAGES, -1.0)}
        out = test.summarize(rows)
        self.assertIsNone(out["intersection"])
        self.assertEqual(
            out["impossible"],
            {
                "both": ["0/fault", "1/fault"],
                "wrong": ["0/fault"],
                "later": ["1/fault"],
                "active": [],
            },
        )

    def test_nonnegative_upper(self):
        rows = {
            f"{i}/change": {"span": None, "means": dict.fromkeys(test.STAGES, -1.0)}
            for i in range(20)
        }
        with self.assertRaises(AssertionError):
            test.summarize(rows)


if __name__ == "__main__":
    unittest.main()
