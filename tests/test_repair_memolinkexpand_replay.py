"""Synthetic 32-hypothesis replay and forced contradiction checks."""

import unittest

import numpy as np
from rtm_repair_memolinkexpand_filter import infer
from rtm_repair_memolinkexpand_replay import _condition, replay


def fixture():
    prob = np.random.default_rng(225).dirichlet(np.ones(4), size=8192)
    prob[:32] = 0.25
    source = np.arange(8192) // 8 % 4
    code = np.arange(8192) % 8
    bits = np.column_stack(
        (source // 2, source % 2, code // 4, code // 2 % 2, code % 2)
    )

    def reveal(step, probe):
        return np.take_along_axis(bits, probe, axis=1)

    return prob, infer(prob, reveal)


class LinkExpansionReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob, cls.h = fixture()

    def test_full_rule_probes_and_input_symmetry(self):
        current, future, novel = replay(self.prob, self.h)
        np.testing.assert_array_equal(self.h["probe"][0, 4], [0, 1, 2])
        np.testing.assert_array_equal(self.h["probe"][0, 13], [2, 3, 4])
        np.testing.assert_array_equal(self.h["posterior"][:8, 13], np.eye(8))
        np.testing.assert_array_equal(
            future[:8, 13],
            [
                [0, 0, 0],
                [0, 0, 3],
                [2, 1, 0],
                [2, 1, 3],
                [1, 2, 0],
                [1, 2, 3],
                [3, 3, 0],
                [3, 3, 3],
            ],
        )
        np.testing.assert_array_equal(current[:8, 13], [0, 0, 0, 0, 0, 0, 0, 3])
        np.testing.assert_array_equal(novel[:8, 13], [0, 1, 1, 0, 1, 0, 1, 1])
        # The original-only greedy policy never pays for a test it
        # considers deterministic while a lower-index source probe remains.
        self.assertFalse(novel[:, 3].any())

    def test_forced_uniform_restart_keeps_all_observations(self):
        # Force two positive singleton interventions (only rules 6 and
        # 7 remain) and a positive high source bit. Original rules have
        # no support, but the filtered source distribution must persist.
        source = np.repeat(np.array([[0.1, 0.2, 0.3, 0.4]]), 8, axis=1)
        feasible = np.zeros((1, 4, 8), dtype=bool)
        feasible[:, 2:, 6:] = True
        mass, novel = _condition(source, feasible.reshape(1, 32), 3)
        expected = np.zeros((4, 8))
        expected[2, 6:] = 3 / 14
        expected[3, 6:] = 4 / 14
        np.testing.assert_array_equal(novel, True)
        np.testing.assert_allclose(mass.reshape(4, 8), expected)

    def test_reject_corrupted_probe_answer_and_predictions(self):
        for name, index, error in (
            ("probe", (0, 0, 0), AssertionError),
            ("answer", (0, 13, 0), ValueError),
            ("novel", (0, 0), AssertionError),
            ("current", (3, 1), AssertionError),
            ("future", (2, 3, 1), AssertionError),
        ):
            bad = self.h[name].copy()
            bad[index] = 0 if bad[index] else 1
            with self.subTest(name=name), self.assertRaises(error):
                replay(self.prob, {**self.h, name: bad})
        bad = self.h["posterior"].copy()
        bad[0, 0] = np.full(8, 1 / 8)
        with self.assertRaisesRegex(AssertionError, "posterior"):
            replay(self.prob, {**self.h, "posterior": bad})

    def test_reject_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "prob"):
            replay(self.prob / 2, self.h)
        with self.assertRaisesRegex(ValueError, "novel"):
            replay(self.prob, {**self.h, "novel": self.h["novel"].astype(int)})
        with self.assertRaisesRegex(ValueError, "future"):
            replay(self.prob, {**self.h, "future": self.h["future"][:, :, :2]})
