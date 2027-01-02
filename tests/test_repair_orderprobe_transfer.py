"""Protocol tests for labels, residual scaling and the direct upper bound."""

import unittest

import numpy as np
import rtm_repair_orderprobe_accuracy as accuracy
import rtm_repair_orderprobe_expanded as wide
import rtm_repair_orderprobe_gate as probe
import rtm_repair_orderprobe_strength as sweep


class OrderTransferTests(unittest.TestCase):
    def test_input_and_train_only_offsets(self):
        data = probe.data
        text = data.canonical()
        packet = data.io.load(data.DEST, data.PINS[6655])
        np.testing.assert_array_equal(np.sort(text), np.sort(packet["question"]))
        rng = np.random.default_rng(5)
        logits = rng.normal(size=(2, len(text), 2, 2))
        _, center, score = probe.predict(text, logits)
        changed = text.astype(object)
        changed[40] = "unseen"
        logits[:, 40] += np.array([[2.0, -1.0], [0.0, 1.0]])
        _, again, repeated = probe.predict(changed, logits)
        np.testing.assert_array_equal(center, again)
        rows = np.arange(len(text)) != 40
        np.testing.assert_array_equal(score[:, :, rows], repeated[:, :, rows])
        self.assertTrue(np.all(score[:, 0, 40] != repeated[:, 0, 40]))

    def test_fresh_criterion_requires_both_intents(self):
        scores = np.tile([1.0, -1.0], (2, 3, 34))
        scores[:, 2] = 0
        on = np.tile(np.repeat([True, False], 48), (2, 3, 1))
        scores[0, 0, 36:40:2] = -1
        out = accuracy.grade(scores, on, np.full(2, 0.70))
        np.testing.assert_array_equal(out["passed"][:, 0], [False, True])
        np.testing.assert_array_equal(out["both"][:, 0], [14, 16])

    def test_mixing_is_not_margin_interpolation(self):
        base = np.array([-1.0, -2.0, 0.0])
        active = np.array([3.0, 1.0, 1.0])
        table = sweep.choices(base, active)
        np.testing.assert_array_equal(table[0], np.sign(base))
        np.testing.assert_array_equal(table[20], np.sign(active))
        np.testing.assert_array_equal(table[10], [1, -1, 1])

    def test_cost_and_reward_have_the_same_weights(self):
        menu = np.array([[0.4, 0], [0.6, 0.05], [0.8, 0.25], [0.62, 0.18]])
        answer = wide.solve(menu, 0.1)
        self.assertAlmostEqual(answer[0], 0.65)
        self.assertAlmostEqual(answer[-1], 0.65)
        self.assertAlmostEqual(answer[-2], 0.1)
        self.assertEqual(tuple(answer[1:3]), (1, 2))
