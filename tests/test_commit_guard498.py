import unittest

from rtm_commit_guard498 import erased, run_one
from rtm_migration_tutor498 import OBS, fit
from rtm_order_dp498 import PAIRS


class Stub:
    def choose(self, node, stage, left, w, valid, lang, method):
        return "", ["", "", [3, 2, 1]]


class TestGuard(unittest.TestCase):
    def test_erase(self):
        initial = tuple(range(1, 17))
        w = tuple(int(a == "D" and b in "CS") for a, b in PAIRS)
        self.assertEqual(
            erased(initial, w),
            tuple(
                v if b in "CS" else 0 for v, (_, b) in zip(initial, PAIRS, strict=True)
            ),
        )

    def test_intercept(self):
        world = (16, 0, OBS[1], 6, True, "SS")
        raw = run_one(world, fit([]), Stub(), "internal", "ko")
        safe = run_one(world, fit([]), Stub(), "guard", "ko")
        self.assertFalse(raw["db"][0]["success"])
        self.assertTrue(raw["db"][0]["committed"])
        self.assertTrue(all(x["success"] for x in safe["db"]))
        self.assertEqual([x[3] for x in safe["moves"]], list("RMRM"))

    def test_exhaustive_safety(self):
        for modes in PAIRS:
            for cap in (5, 6, 7, 8):
                world = (22, 1, OBS[0], cap, False, modes)
                for method in ["guard", "forget", "base", "safe", "reset"]:
                    raw = run_one(world, fit([]), Stub(), method, "en")
                    for result in raw["db"]:
                        self.assertEqual(result["committed"], result["success"])
                        self.assertTrue(result["preserved"])
                    if cap == 5:
                        self.assertFalse(
                            len(raw["db"]) == 2 and all(x["success"] for x in raw["db"])
                        )
