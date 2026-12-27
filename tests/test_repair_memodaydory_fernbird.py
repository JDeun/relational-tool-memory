"""Hand examples for the shared-error intervention model."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fernbird as f


class SharedError(unittest.TestCase):
    def test_pair_observation(self):
        rows = f.likelihood(1, ("10", True))
        self.assertEqual([r[0] for r in rows], [1, 7, 7, 49])
        self.assertEqual([r[1] for r in rows], [8, 0, 0, 56])
        self.assertEqual(f.likelihood(1, ("10", False))[0][:2], (8, 8))

    def test_Y_never_identifies_copying(self):
        self.assertEqual(len(f.indistinguishable(1, (f.BASE,))), 12)
        self.assertEqual(
            f.indistinguishable(1, f.ACTIONS[::2]), [(0, 1), (2, 3), (4, 5), (6, 7)]
        )
        self.assertEqual(f.indistinguishable(1, f.ACTIONS), [])
        self.assertEqual(len(f.indistinguishable(1, f.ACTIONS[:2])), 4)

    def test_uniform_predictions_and_modes(self):
        hits, answers = f.predict(1, f.PRIOR)
        self.assertEqual(Q(hits, 256 * 8), Q(57, 64))
        self.assertEqual(answers, (0, 1) * 4)
        values = f.metrics(f.terminal(1, f.PRIOR, 0), 256 * 8)
        self.assertEqual(values["copy"], Q(1, 2))
        self.assertEqual(values["hypothesis"], Q(1, 8))

    def test_replay_keeps_report_and_excludes_copy(self):
        observed = ((f.BASE, 0), (f.BASE, 1), (("10", True), 1))
        w = f.direct(1, observed)
        self.assertEqual(w[1::2], (0,) * 4)
        self.assertTrue(f.restore(1, observed, w)[0])
        memory = f.Memory(1)
        old = memory.set("tool", observed)
        new = memory.correct("tool")
        self.assertEqual(new[0][1:], old[0][1:])
        self.assertEqual(memory.correct("tool"), old)

    def test_known_copier_needs_no_probe(self):
        w = (0, 1, 0, 0, 0, 0, 0, 0)
        plan = f.search(2, w, 1, "adaptive")
        self.assertEqual(plan.sequence, ())
        self.assertEqual(plan.value, 256 * 64)

    def test_second_probe_cost(self):
        w = (0, 1, 0, 0, 0, 0, 0, 0)
        action = ("01", True)
        children = [f.terminal(2, f.update(2, w, action, y), 0) for y in range(4)]
        outcome = f.combine(w, action, 1, children)
        self.assertEqual(f.metrics(outcome, 256 * 64)["cost"], Q(2, 64))


if __name__ == "__main__":
    unittest.main()
