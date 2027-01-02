"""Synthetic interference scores. No model access or archived predictions."""

import unittest

import numpy as np
import rtm_trace_suspend_ordinary as ordinary


class OrdinaryInterference(unittest.TestCase):
    def test_questions_orders_and_key(self):
        prompts, key = ordinary.prompts(), ordinary.gold()
        self.assertEqual(prompts.shape, (24, 2))
        self.assertEqual(prompts.dtype.kind, "U")
        self.assertEqual(len(set(prompts.flat)), 48)
        self.assertEqual(key.shape, prompts.shape)
        self.assertIn(key.dtype.kind, "iu")
        np.testing.assert_array_equal(key[:, 0] + key[:, 1], 1)
        np.testing.assert_array_equal(key.reshape(2, 12, 2).sum(axis=1), 6)
        np.testing.assert_array_equal(key[:12, 0] + key[12:, 0], 1)
        expected = (
            "9개",
            "24cm²",
            "20",
            "가",
            "책을",
            "꽃",
            "나래",
            "노란색",
            "수요일",
            "달",
            "포유류",
            "엽록소",
            "56",
            "150",
            "5/8",
            "children",
            "were",
            "laughed",
            "Pia",
            "square",
            "west",
            "Indian",
            "robin",
            "roots",
        )
        questions = set()
        for i, pair in enumerate(prompts):
            first, second = (text.splitlines() for text in pair)
            self.assertEqual(first[0], second[0])
            self.assertEqual(len(first), 4)
            self.assertEqual(len(second), 4)
            questions.add(first[0])
            if i < 12:
                self.assertRegex(first[0], "[가-힣]")
            else:
                self.assertTrue(first[0].isascii())
            for j, lines in enumerate((first, second)):
                self.assertEqual(lines[1][:3], "A. ")
                self.assertEqual(lines[2][:3], "B. ")
                self.assertEqual(lines[3], "Answer:")
                self.assertEqual(lines[1 + key[i, j]][3:], expected[i])
            self.assertNotEqual(first[1][3:], first[2][3:])
            self.assertEqual(first[1][3:], second[2][3:])
            self.assertEqual(first[2][3:], second[1][3:])
        self.assertEqual(len(questions), 24)

    def test_separate_lost_gained_and_flipped(self):
        good = np.eye(2, dtype=np.float32)[ordinary.gold()]
        before = good.copy()
        before[1:3] = 1 - good[1:3]
        active = before.copy()
        active[0, 0] = 1 - before[0, 0]
        active[1] = good[1]
        active[2, 1] = good[2, 1]
        active[3] = 1 - good[3]
        result = ordinary.measure(before, before.copy(), active)
        self.assertEqual(ordinary.CONDITIONS, ("base", "off", "active"))
        self.assertTrue(
            all(
                isinstance(a, np.ndarray) and a.dtype.kind in "biuf"
                for a in result.values()
            )
        )
        np.testing.assert_array_equal(result["count"], [22, 22, 21])
        np.testing.assert_array_equal(result["flipCount"], [0, 0, 4])
        np.testing.assert_array_equal(result["lostCount"], [0, 0, 2])
        np.testing.assert_array_equal(result["gainedCount"], [0, 0, 1])
        np.testing.assert_array_equal(np.flatnonzero(result["lost"][2]), [0, 3])
        np.testing.assert_array_equal(np.flatnonzero(result["gained"][2]), [1])
        np.testing.assert_array_equal(result["maxLogit"], [0, 0, 1])
        np.testing.assert_array_equal(result["maxMargin"], [0, 0, 2])
        np.testing.assert_array_equal(result["maxScore"], [0, 0, 2])

    def test_ties_bias_and_order_balancing(self):
        base = np.zeros((24, 2, 2))
        off = base + 4
        active = base.copy()
        active[..., 0] = 3
        result = ordinary.measure(base, off, active)
        np.testing.assert_array_equal(result["choice"][:2], -1)
        np.testing.assert_array_equal(result["choice"][2], 0)
        np.testing.assert_array_equal(result["count"], 0)
        np.testing.assert_array_equal(result["flipCount"], [0, 0, 24])
        self.assertFalse(result["correct"][:2].any())
        np.testing.assert_array_equal(result["maxLogit"], [0, 4, 3])
        np.testing.assert_array_equal(result["maxMargin"], [0, 0, 3])
        np.testing.assert_array_equal(result["maxScore"], 0)
        active[0, 0, 0] += 2
        active[1, 1, 0] += 4
        changed = ordinary.measure(base, off, active)
        np.testing.assert_array_equal(changed["score"][2, :2], [1, -2])
        self.assertEqual(changed["maxScore"][2], 2)

    def test_invalid_logits(self):
        x = np.zeros((24, 2, 2))
        for bad in (
            x[:-1],
            x[:, 0],
            x.reshape(48, 2),
            np.full_like(x, np.inf),
            np.full_like(x, np.nan),
            x.astype(complex),
            x.astype(str),
        ):
            for i in range(3):
                args = [x, x, x]
                args[i] = bad
                with self.assertRaises(ValueError):
                    ordinary.measure(*args)
