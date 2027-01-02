"""Synthetic echo decisions with coincident days and distinct reader preferences."""

import unittest

import numpy as np
from rtm_repair_memodayecho_rule import check
from rtm_repair_memodayveto_layer import features, predict


def _capture():
    rng = np.random.default_rng(479)
    n = 8
    slots = rng.normal(size=(2, n, 4, 11))
    slots[0, :, :, :2] = slots[1, :, :, :2]
    signal = rng.random(n)
    weights = rng.normal(size=(3, 3, 3, 15))
    weights[:, :, 1, 5:] = 0
    weights[:, :, 2, 1:5] = 0
    weights[0, 0] = 0
    weights[0, 1, :, 0] = [-100, 100, -100]
    weights[0, 2, :, 0] = [100, -100, 100]
    echo = np.arange(n) % 2 == 0
    logits = np.zeros((3, n, 22, 4))
    decisions = np.empty((3, 4, n, 4), bool)
    scores = np.empty((3, 4, n, 3))
    for seed in range(3):
        for path, start in enumerate((0, 6, 12, 19)):
            two, three = rng.normal(size=(2, n, 4))
            two[:4] = [2, 0, 0, 0]
            three[:2] = [1, 0, 0, 0]
            three[2:4] = [0, 1, 0, 0]
            x = features(two, three, slots[1], slots[0], signal)
            scores[seed, path] = predict(x, weights[seed, path if path < 3 else 0])
            logits[seed, :, start + 1] = three
            logits[seed, :, start + 2] = two
            for row in range(n):
                old = bool(scores[seed, path, row, 0] >= 0)
                conf = bool(scores[seed, path, row, 1] >= 0)
                if np.argmax(two[row]) == np.argmax(three[row]):
                    old = conf = True
                take = [old, old, True, conf]
                if echo[row]:
                    take[0] = take[2] = False
                decisions[seed, path, row] = take
                for i, third in enumerate(take):
                    if i and path == 3:
                        continue
                    col = start if i == 0 else start + 2 + i
                    logits[seed, row, col] = three[row] if third else two[row]
    raw = {
        "logits": np.tile(logits, (1, 1024, 1, 1)),
        "slots": np.tile(slots, (1, 1024, 1, 1)).reshape(2, 128, 64, 4, 11),
        "scores": np.tile(scores, (1, 1, 1024, 1)),
        "decision": np.tile(decisions, (1, 1, 1024, 1)),
        "restoredDecision": np.tile(decisions[:, 0], (1, 1024, 1)),
    }
    return raw, weights, np.tile(signal, 1024), np.tile(echo, 1024)


class DayEchoRuleTest(unittest.TestCase):
    def test_replay_and_echo_priority_over_agreement(self):
        raw, w, s, e = _capture()
        d = raw["decision"]
        np.testing.assert_array_equal(d[0, 1, 0], [False, True, False, True])
        np.testing.assert_array_equal(d[0, 1, 1], True)
        np.testing.assert_array_equal(d[0, 1, 3], [False, False, True, True])
        np.testing.assert_array_equal(d[0, 2, 2], [False, True, False, False])
        np.testing.assert_array_equal(d[0, 3, 3], True)
        self.assertLess(check(raw, w, s, e), 1e-10)

    def test_restoration_including_equal_day_and_unread_controls(self):
        raw, w, s, e = _capture()
        for i in range(4):
            raw["restoredDecision"][1, 0, i] ^= True
            with self.assertRaisesRegex(AssertionError, "Unrestored decision"):
                check(raw, w, s, e)
            raw["restoredDecision"][1, 0, i] ^= True
        for value in (
            raw["restoredDecision"].astype(int),
            raw["restoredDecision"][:, :-1],
        ):
            with self.assertRaises(ValueError):
                check({**raw, "restoredDecision": value}, w, s, e)

    def test_logits_score_decisions_and_masks(self):
        raw, w, s, e = _capture()
        for key, idx, change in (
            ("logits", (0, 0, 0, 0), 0.004),
            ("scores", (0, 0, 2, 1), -1e-11),
            ("scores", (0, 1, 2, 2), 0.1),
            ("decision", (0, 3, 0, 0), True),
        ):
            value = raw[key][idx]
            raw[key][idx] = value + change
            with self.assertRaises(AssertionError):
                check(raw, w, s, e)
            raw[key][idx] = value
        with self.assertRaises(AssertionError):
            check(raw, w, s, ~e)
        for bad in (e.astype(int), e[None]):
            with self.assertRaises(ValueError):
                check(raw, w, s, bad)


if __name__ == "__main__":
    unittest.main()
