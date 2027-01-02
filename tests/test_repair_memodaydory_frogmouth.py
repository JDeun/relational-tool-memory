import unittest

import rtm_repair_memodaydory_frogmouth as r


class TestFrogmouth(unittest.TestCase):
    def test_both_worlds_and_both_controls_strict(self):
        def case(net):
            return {"record_256": {"net": net}, "old": {"net": 3}, "equal": {"net": 5}}

        self.assertTrue(r.passes(256, case(6), case(7)))
        self.assertFalse(r.passes(256, case(5), case(7)))
        self.assertFalse(r.passes(256, case(6), case(4)))

    def test_wiring_identity_and_leave_one_tool_out(self):
        def row(fixed, lost, identified):
            gap = {"delta": fixed - lost, "best_delta": min(fixed, 2)}
            return {
                "record_64": {
                    "keep_sum": 0.25,
                    "correct": 10 + fixed - lost,
                    "price": 0.5,
                    "fixed": fixed,
                    "lost": lost,
                    "identified": identified,
                    "old": gap,
                    "equal": gap,
                }
            }

        block = r.summarize([row(4, 1, 1), row(1, 3, 0)])["record_64"]
        self.assertEqual(block["identification_rate"], 0.5)
        self.assertEqual(block["old"]["min_leave_one_out"], -1)
        self.assertEqual(
            block["by_wiring"][1], {"identified": 0, "fixed": 1, "lost": 3}
        )
        self.assertEqual(block["by_world"][0], [0.25, 13, 0.5])
