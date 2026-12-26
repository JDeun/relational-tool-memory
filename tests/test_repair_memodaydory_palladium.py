import unittest

import rtm_repair_memodaydory_palladium as p
import torch


class DeferredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p.g.f.u.setup()
        cls.stack = p.g.prepare(211, 4)
        cls.rows = p.l.grid()[:4]
        cls.gate = p.l.initial(211, True)
        cls.late = p.l.initial(211, False)

    def path(self, selected, mode="matrix"):
        return p.defer(
            self.stack,
            self.rows,
            self.gate,
            self.late,
            lambda _: torch.tensor(selected, dtype=torch.bool),
            mode,
        )

    def test_skip_all(self):
        path = self.path([0] * 4)
        self.assertEqual(path.result.costs["project"], 4)
        self.assertEqual(path.result.costs["mlp"], 0)
        self.assertEqual(path.result.costs["output"], 4)
        self.assertEqual(
            path.result.costs["retained_bytes"], 32 * path.result.costs["tap_per_row"]
        )
        self.assertEqual(
            path.result.costs["temporary_elements"], self.stack.prev[0].state.numel()
        )

    def test_select_all(self):
        path = self.path([1] * 4, "direct")
        self.assertEqual(path.result.costs["project"], 12)
        self.assertEqual(path.result.costs["retained_bytes"], 0)
        self.assertEqual(path.result.costs["temporary_elements"], 0)
        _, n, extra = p.restore(self.stack, path, torch.ones(4, dtype=torch.bool))
        self.assertEqual((n, len(extra)), (0, 0))

    def test_restore_part(self):
        path = self.path([1, 1, 0, 0])
        before = path.result.stored
        after, n, extra = p.restore(self.stack, path, torch.arange(4) % 2 == 0)
        self.assertEqual((n, extra["mlp"], extra["project"]), (1, 2, 2))
        self.assertEqual(p.cache_diff(before, after)["rows"], 1)
        self.assertEqual(
            p.cache_diff(p.subset(before, [0, 1, 3]), p.subset(after, [0, 1, 3]))[
                "rows"
            ],
            0,
        )

    def test_control(self):
        def choose(_):
            return torch.tensor([False, True, False, True])

        full = p.l.run(self.stack, self.rows, 0, self.gate, self.late, choose)
        for mode in ("matrix", "direct"):
            trial = p.verify(
                self.stack, self.rows, self.gate, self.late, choose, full, mode
            )
            self.assertEqual([c["restored"] for c in trial["cases"]], [0, 2, 2])
            self.assertEqual(
                trial["cases"][2]["total"]["project"], full.costs["project"]
            )
            self.assertEqual(trial["cases"][1]["token5"]["stale"]["output"]["rows"], 2)

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            self.path([1, 1])
