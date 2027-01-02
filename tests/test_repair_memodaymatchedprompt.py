"""Matched early exits must expose identical evidence and preserve decisions."""

import unittest

import numpy as np
import rtm_repair_memodayconfidenceprompt_qwen as old
import rtm_repair_memodaymatchedprompt_qwen as m


class MatchedPrompt(unittest.TestCase):
    def test_switches(self):
        for level in range(4, 9):
            branches = [m.route(j, level) for j in range(7)]
            self.assertEqual(branches[:3], [4, 4, 2] if level == 8 else [0, 6, 5])
            self.assertEqual(branches[3:], [4, 2, 0, 6])
        for arm, level in ((-1, 4), (7, 8), (5, 3), (1, 9)):
            with self.assertRaises(ValueError):
                m.route(arm, level)

    def test_replacement(self):
        pick = m.selection()
        self.assertEqual(pick.shape, (64, 5))
        self.assertTrue((pick[:, 0] != old.selection()[:, 0]).all())
        np.testing.assert_array_equal(
            np.sort(pick[:, 0].reshape(-1, 4), axis=1), np.tile(np.arange(4), (16, 1))
        )

    def test_published(self):
        from rtm_repair_memodaymatchedprompt_audit import check
        from rtm_repair_memodaymatchedprompt_score import reference

        score = m.read(9381)
        for i in (0, 1):
            raw = m.read(9379 + i)
            metrics = {name: a[i] for name, a in score.items()}
            ref, labels = reference(i)
            check(raw, ref, labels, metrics)
            damaged = {k: v.copy() for k, v in raw.items()}
            damaged["tokens"][0, 1, 1] -= 1
            with self.assertRaises((ValueError, AssertionError)):
                check(damaged, ref, labels, metrics)
            damaged = {k: v.copy() for k, v in raw.items()}
            damaged["ns"][0, 1, 0] += 1000000
            with self.assertRaises((ValueError, AssertionError)):
                check(damaged, ref, labels, metrics)
        self.assertTrue(m.read(9382)["reproduced"])
