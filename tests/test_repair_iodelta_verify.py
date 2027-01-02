"""Independent IO policy tests on paired synthetic inputs and residual captures."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_iodelta_verify as audit
from rtm_repair_roletrust_policy import fit


def fixture():
    data = {}
    rng = np.random.default_rng(73)
    for prefix, letter in (("history", "A"), ("calibration", "B"), ("", "C")):
        index = rng.permutation(list(np.ndindex(8, 2, 2, 2)))
        prompts = []
        for g, lang, side, variant in index:
            x = f"{letter}{g}-{lang}-{variant}"
            y = "xyz" if side else x + "!"
            tail = f"Request: `{x}` becomes `{y}`.\nQuestion?\nAnswer:"
            prompts.append(["A. X\nB. Y\n" + tail, "A. Y\nB. X\n" + tail])
        data[prefix or "prompt"] = np.asarray(prompts)
        data[prefix + "Index" if prefix else "index"] = index
    return data


def capture(data, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(8, 64, 2, 2))
    logits[3] = logits[5] = logits[1]
    local = data["index"][:, 0] == 4
    logits[4] = logits[1 + local.astype(int), np.arange(64)]
    signal = rng.uniform(-1, 1, size=(64, 3))
    scores = np.repeat(signal[None], 8, axis=0)
    scores[[2, 7]] *= -1
    scores[4, local] *= -1
    return {
        "logits": logits,
        "score": scores,
        "calibrationLogits": rng.normal(size=(2, 64, 2, 2)),
        "calibrationScore": np.repeat(rng.uniform(-1, 1, (1, 64, 3)), 2, axis=0),
        "ordinaryFirst": np.arange(6),
        "ordinaryLast": np.arange(6),
        "ordinaryError": np.zeros(6),
    }


class IOAudit(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.train = self.data["calibrationIndex"]
        self.index = self.data["index"]
        self.h = audit.characters(self.data)
        self.raw = capture(self.data, 13)

    def readers(self, raw):
        return audit.readers(raw, self.train, self.index[:, 0], *self.h)

    def test_visible_characters(self):
        # ² counts as a digit and the repeated 'b' contributes only once.
        want = np.array([6, 5, 4, 2, 1, 1, 1])
        np.testing.assert_allclose(
            audit.character("abbc²z", "ab²dz"), want / np.linalg.norm(want)
        )
        for score, index in zip(self.h, (self.train, self.index), strict=True):
            np.testing.assert_allclose(score, 1 - 2 * index[:, 2], atol=1e-12)
        # Labels on target tickets are irrelevant. With collapsed history
        # centers the character-only reader must abstain.
        self.index[:, 2] = 1 - self.index[:, 2]
        np.testing.assert_array_equal(audit.characters(self.data)[1], self.h[1])
        self.data["history"][:] = self.data["history"][0]
        np.testing.assert_array_equal(audit.characters(self.data), 0)
        self.data["prompt"][1, 1] = self.data["prompt"][0, 0]
        with self.assertRaisesRegex(ValueError, "order"):
            audit.characters(self.data)

    def test_method_order_and_fits(self):
        votes, passed, errors = self.readers(self.raw)
        self.assertTrue(passed)
        np.testing.assert_array_equal(errors, 0)
        signs = np.array([1, -1])
        a, y = self.raw["calibrationLogits"] @ signs @ signs
        s, o, w = self.raw["calibrationScore"][1].T
        h = self.h[0]
        calibration = [
            (y, s, o, w, h),
            (a, s, o, w, h),
            (a, s, o, w, h, a * abs(s), s * abs(a)),
        ]
        test = self.raw["logits"] @ signs @ signs
        for g in range(8):
            use = self.train[:, 0] != g
            keep = self.index[:, 0] == g
            beta = [
                fit(np.column_stack(x)[use], 1 - 2 * self.train[use, 2])
                for x in calibration
            ]
            for mode in (0, 1):
                a, y = test[0], test[1 + mode]
                s, o, w = self.raw["score"][1 + mode].T
                h = self.h[1] * (1 - 2 * mode)
                values = np.stack(
                    [
                        np.column_stack([y, s, o, w, h]) @ beta[0],
                        np.column_stack([a, s, o, w, h]) @ beta[1],
                        np.column_stack([a, s, o, w, h, a * abs(s), s * abs(a)])
                        @ beta[2],
                        a,
                        s,
                        o,
                        w,
                        h,
                        y,
                        test[6 + mode],
                    ]
                )
                np.testing.assert_array_equal(
                    votes[mode][:, keep], audit.vote(values[:, keep])
                )
        self.raw["calibrationLogits"][:, self.train[:, 0] == 5] *= -10
        mask = self.index[:, 0] == 5
        np.testing.assert_array_equal(
            self.readers(self.raw)[0][..., mask], votes[..., mask]
        )

    def test_correction(self):
        for stage in (3, 4, 5):
            for g in (4, 7):
                raw = capture(self.data, stage + 14)
                t = np.flatnonzero(self.index[:, 0] == g)[0]
                raw["logits"][stage, t, 0, 0] += 0.003
                self.assertFalse(self.readers(raw)[1])
        self.raw["ordinaryLast"][0] += 1
        self.assertFalse(self.readers(self.raw)[1])

    def test_matched_tickets_and_omissions(self):
        targets = 1 - 2 * self.index[:, 2]
        choices = np.zeros((2, 2, 10, 64), dtype=np.int8)
        choices[:, 0, [0, 8]] = targets
        choices[:, 1, [0, 8]] = -targets
        choices[:, :, 9] = -targets
        result = audit.expected(choices, self.index, self.data["prompt"])
        np.testing.assert_allclose(result["delta"], [[0.45, 0.90, 0.45]] * 2)
        np.testing.assert_allclose(result["leave"], np.tile(result["delta"], (8, 1, 1)))
        np.testing.assert_allclose(
            result["rate"][1, 1, :, 0, 8, 0], [0.95, 0.86, 0.68, 0.5, 0.05]
        )
        choices[0, 0, 8, 0] = 0
        result = audit.expected(choices, self.index, self.data["prompt"])
        self.assertEqual(result["paired"][0, 8], 31 / 32)
        self.assertEqual(result["paired"][1, 8], 1)
        self.assertEqual(result["paired"][1, 3], 0)
        np.testing.assert_allclose(
            result["leave"][self.index[0, 0], 0], [0.45, 0.9, 0.45]
        )
        self.index[0, 2] = 1 - self.index[0, 2]
        with self.assertRaisesRegex(ValueError, "pair"):
            audit.paired(choices[:, 0], self.index, self.data["prompt"])

    def test_verification(self):
        captures = [self.raw, capture(self.data, 81)]
        choice = np.stack([self.readers(x)[0] for x in captures])
        policy = {"choice": choice, "passed": np.ones(2, bool)}
        score = audit.expected(choice, self.index, self.data["prompt"])
        physical = self.enterContext(
            patch.object(audit.check, "physical", return_value=np.zeros(7))
        )

        def run():
            return audit.verify(self.data, captures, policy, score)

        result = run()
        self.assertEqual(physical.call_count, 2)
        self.assertEqual(result["geometryError"].shape, (2, 7))
        self.assertEqual(result["checked"], 160000)
        self.assertEqual(result["decisions"], 2560)
        self.assertEqual(result["pairs"], 640)
        for key in ("choice", "rate", "paired", "delta", "leave"):
            values = (policy if key == "choice" else score)[key]
            old = values.flat[0]
            values.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            values.flat[0] = old
        physical.side_effect = ValueError("Invalid geometry")
        with self.assertRaisesRegex(ValueError, "geometry"):
            run()
