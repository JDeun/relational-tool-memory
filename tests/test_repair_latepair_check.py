"""Synthetic controls for the late-only intervention bank."""

import unittest

import numpy as np
from rtm_repair_latepair_check import check
from rtm_repair_querybank_verify import audit
from rtm_repair_widefusion_check import extra
from test_repair_querybank_physical import _fixture


def _synthetic():
    data, base = _fixture()
    data["beta"] = np.linspace(-0.85, 1.25, 20)
    base["ordinaryError"] = np.zeros(24)
    base["ordinaryFirst"] = base["ordinaryLast"] = np.arange(24)
    base["logits"][0, :, 1, 0] -= np.linspace(-4, 4, 128)
    # An identity support Gram matrix makes the agreement terms zero.
    # Compute the learned score from the four raw channels and their signs.
    rows = list(range(20)) + [7, 8, 9, 10] * 5 + [18, 19, 18, 19]
    raw = {k: x[rows] if x.shape[:1] == (20,) else x.copy() for k, x in base.items()}
    x = raw["read"]
    y = np.concatenate([x, np.sign(x)], axis=-1) @ data["beta"][:8]
    raw["drop"] = 2 / (1 + np.exp(-y)) - 1
    for key in ("early", "delta", "dot"):
        raw[key][20:] = 0
    for i in range(20, 44):
        d = raw["drop"][i, :, None] * np.array([1, -1])
        u = raw["strength"][i, :, None] * np.array([1, -1])
        a = raw["agree"][i, ..., 0]
        e = raw["episode"][i, ..., 0]
        ed = a * (1 - abs(d))
        raw["late"][i, ..., 0] = (u - e, d, d + ed, d - ed, a, u + e, d + ed)[
            (i - 20) // 4 if i < 40 else 5 + (i - 40) // 2
        ]
    raw["lateDot"][20:] = raw["late"][20:] / 50
    raw["lateDelta"][20:] = abs(raw["lateDot"][20:])
    logits = raw["logits"]
    logits[20:40] = np.random.default_rng(7191).normal(size=logits[20:40].shape)
    local = data["index"][:, 0] == 2
    for idx, clean, reverse in ((40, 6, 15), (42, 28, 29)):
        logits[idx : idx + 2] = logits[clean]
        logits[idx, local] = logits[reverse, local]
    return data, base, raw


class LatePairReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.base, cls.raw = _synthetic()

    def test_full_cpu_capture_on_nontrivial_support(self):
        from rtm_repair_latepair_run import capture
        from test_repair_reliant_run import Net, tok

        rng = np.random.default_rng(719101)
        support = rng.normal(size=(16, 4, 4, 7))
        query = rng.normal(size=(128, 4, 7))
        slots = self.data["route"] @ np.array([2, 1])
        data = self.data | {
            "gram": support @ support.swapaxes(-1, -2),
            "cross": np.einsum("tcd,tcid->tci", query, support[slots]),
        }
        raw = capture(Net(), tok, [1, 2], data, "cpu")
        for key in ("ordinaryError", "ordinaryFirst", "ordinaryLast"):
            raw[key] = self.base[key]
        votes = check(data, raw)
        self.assertEqual(votes.shape, (4, 68, 128))
        for channel, stage in enumerate((20, 24, 28, 32, 36), 44):
            logits = raw["logits"][stage : stage + 4].astype(float)
            diff = logits @ np.array([1, -1]) @ np.array([1, -1])
            np.testing.assert_array_equal(
                votes[:, channel], np.where(abs(diff) <= 1e-12, 0, np.sign(diff))
            )

    def test_all_readers(self):
        bank = check(self.data, self.raw)
        self.assertEqual(bank.shape, (4, 68, 128))
        self.assertEqual(bank.dtype, np.int8)
        np.testing.assert_array_equal(bank[:, :25], audit(self.data, self.base)[1])
        np.testing.assert_array_equal(bank[:, 25:44], extra(self.data, self.base)[3])
        x = self.raw["logits"].astype(float)
        margins = (x[..., 0, 0] - x[..., 0, 1]) - (x[..., 1, 0] - x[..., 1, 1])
        a = self.raw["agree"][7:11, :, :, 0] @ np.array([0.5, -0.5])
        d = self.raw["drop"][7:11]
        e = a * (1 - abs(d))
        scores = [*margins[20:40].reshape(5, 4, 128), d + e, e]
        for base, term in (
            (margins[0], d + e),
            (margins[0], e),
            (margins[0] + 16 * d, e),
        ):
            for gain in (1, 4, 16, 64):
                scores.append(base + gain * term)
        scores.append(a)
        scores.extend(margins[0] + gain * a for gain in (1, 4, 16, 64))
        result = np.stack(scores, axis=1)
        np.testing.assert_array_equal(
            bank[:, 44:], np.where(abs(result) <= 1e-12, 0, np.sign(result))
        )

    def test_detect_each_changed_signal(self):
        for i in range(20, 44):
            late = self.raw["late"].copy()
            late[i, 32, 1, 0] += 1e-4
            # Internally consistent diagnostics must still be checked against
            # the registered rule and not merely against one another.
            with self.subTest(stage=i), self.assertRaises(ValueError):
                check(
                    self.data,
                    self.raw
                    | {"late": late, "lateDot": late / 50, "lateDelta": abs(late / 50)},
                )

    def test_reject_corrupted_captures(self):
        for key, idx, change in (
            ("drop", (2, 0), 0.1),
            ("drop", (27, 1), 0.05),
            ("drop", (42, 32), 0.05),
            ("labels", (21, 10, 1, 0), 1),
            ("marker", (22, 0, 1, 0), 1),
            ("early", (24, 0, 0, 0), 1e-8),
            ("caseDot", (26, 32, 0, 0), 1e-12),
            ("lateDot", (28, 0, 1, 0), 2e-6),
            ("lateDelta", (30, 2, 0, 0), 2e-6),
            ("part", (31, 35, 0, 0), 0.01),
            ("episode", (38, 32, 0, 0), 0.1),
            ("strength", (41, 3), 0.05),
            ("read", (42, 33, 0), 0.05),
            ("weight", (23, 6, 0), 0.1),
            ("logits", (40, 32), 0.004),
            ("logits", (41, 0), 0.003),
            ("logits", (42, 0), 0.01),
            ("logits", (43, 33), 0.01),
            ("ordinaryFirst", (0,), 1),
            ("ordinaryError", (5,), 0.005),
        ):
            bad = self.raw[key].copy()
            bad[idx] += change
            with self.subTest(key=key, idx=idx), self.assertRaises(ValueError):
                check(self.data, self.raw | {key: bad})

    def test_restore_choice_even_at_small_logit_error(self):
        logits = self.raw["logits"].copy()
        logits[[28, 42, 43], 0] = 0
        logits[43, 0, 1, 0] = 1e-5
        with self.assertRaises(ValueError):
            check(self.data, self.raw | {"logits": logits})
