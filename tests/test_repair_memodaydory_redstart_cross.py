import unittest

import rtm_repair_memodaydory_redstart_cross as c


class Conditional(unittest.TestCase):
    def test_matched(self):
        pred = {
            k: {
                "action": [[[0, 0], [0, 0]] for _ in range(4)],
                "bits": [[[[0, 0], [0, 0]], [[0, 0], [0, 0]]] for _ in range(4)],
            }
            for k in c.ARMS
        }
        pred["internal"]["bits"][3][0][0] = [1, 1]
        pred["context"]["action"][3][1] = [1, 1]
        probes = {"signal": [[[0, 0, 0, 0], [0, 0, 0, 0]]]}
        truth = {"actual": [[1, 0]]}
        r = c.cross(pred, probes, truth)
        self.assertEqual(r.keys(), c.FLAGS)
        self.assertTrue(r["internal_vs_context_ending_same_better"])
        self.assertTrue(r["internal_vs_context_ending_different_equal"])
        self.assertFalse(r["internal_vs_offNext_all_different_nonempty"])
        pred["offNext"]["action"][0][0] = [3, 3]
        with self.assertRaises(ValueError):
            c.cross(pred, probes, truth)
