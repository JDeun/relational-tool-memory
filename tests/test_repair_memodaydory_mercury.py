import unittest

import rtm_repair_memodaydory_mercury as m


class TestMercury(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(m.versions((1, 0, 1)), [1, 0, 1, 0])
        self.assertEqual(m.versions((0, 0, 0)), [0, 1, 0, 1])

    def test_copy(self):
        tree = ("R", 0, ("F", ("R", 0, 1), 0))
        route = m.execute(tree, 1, (0, 1, 0))
        self.assertEqual(route, m.Route("RFR", (1, 0, 1), 1))

    def test_index(self):
        tree = ("F", 0, ("R", ("F", 1, 0), 1))
        route = m.execute(tree, 0, (1, 0, 0))
        self.assertEqual(route, m.Route("FRF", (1, 0, 0), 1))
        m.verify(route, tree, 0, (1, 0, 0))
        with self.assertRaises(ArithmeticError):
            m.verify(route, tree, 0, (1, 1, 0))

    def test_branch_change(self):
        trees = [("R", ("F", 0, 1), ("R", 0, ("F", 1, 0))), ("F", 0, 1)]
        masks, untouched, summary = m.route_panel(trees, (0, 0, 0), (1, 0, 0))
        self.assertEqual(untouched.tolist(), [False, True])
        self.assertEqual(masks.tolist(), [[True, True], [False, True]] * 2)
        self.assertEqual(summary["switch"], 1)
        self.assertEqual(summary["different_requests"], 1)
        self.assertEqual(summary["stages"]["corrected"]["F"], 2)

    def test_unrequested(self):
        masks, _, summary = m.route_panel([0, 1, ("F", 0, 1)], (1, 0, 1), (0, 1, 0))
        self.assertEqual(summary["no_regular"], 3)
        self.assertEqual(masks.tolist(), [[False, True, False]] * 4)

    def test_merge(self):
        aggregate = {}
        for v in (2, 5):
            m.merge(
                aggregate,
                {"stored": v, "change": {"rows": v, "answers": 1, "max_abs": v}},
            )
        self.assertEqual(
            aggregate, {"stored": 5, "change": {"rows": 7, "answers": 2, "max_abs": 5}}
        )
