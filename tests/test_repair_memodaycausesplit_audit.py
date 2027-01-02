"""Label-free synthetic checks of the source-free path and filtered interventions."""

import unittest

import numpy as np
from rtm_repair_memodaycausesplit_audit import check
from rtm_repair_memodayreflect_linear import predict
from test_repair_memodaycausewrite_audit import example as writer


def example():
    prev, train, head = writer()
    rng = np.random.default_rng(9629)
    prev["prob"] = rng.random((16, 16))
    prev["prob"][0, 0] = 0.5
    raw = {k: prev[k].copy() for k in ("x", "z", "prob")}
    raw["mask"] = raw["prob"] >= 0.5
    x, z = (raw[k].astype(float).mean(0) for k in ("x", "z"))
    lang = np.arange(64) % 2
    sx, sz = (head[k + "_sd"][lang, None] for k in ("avgX", "avgZ"))
    ctx = (x - head["avgX_loc"][lang, None]) / sx
    changes, moved, common = [], [], []
    for i in range(3):
        a, b, c = [np.tanh(ctx @ train["C"][i, j]) @ train["U"][i, j] for j in range(3)]
        delta = a * sx
        changes.append(delta)
        state = (z + np.tanh(delta)).astype(np.float32)
        moved.append(state)
        common.append(
            np.stack(
                [
                    predict(value, head, key)
                    for value, key in (
                        (state, "avgZ"),
                        (x + sx * b, "avgX"),
                        (z + sz * c, "avgZ"),
                        (x, "avgX"),
                        (z, "avgZ"),
                        (z + delta, "avgZ"),
                    )
                ]
            )
        )
    raw["change"] = np.array(changes, np.float32)
    raw["moved"] = np.array(moved, np.float32)
    raw["common"] = np.array(common, np.float32).reshape(3, 6, 16, 16)
    scores = np.zeros((24, 3, 3, 16, 16), np.float32)
    scores[0, :, ::2] = np.where(
        raw["mask"], prev["pred"][:, 0, ::2], raw["common"][:, 0, None]
    )
    raw["physical"] = scores[0, :, ::2].copy()
    return raw, prev, train, head, scores


class CommonAudit(unittest.TestCase):
    def test_control_and_live_replay(self):
        args = example()
        a, b = check(*args)
        self.assertEqual(a.shape, (6,))
        self.assertEqual(b.shape, (3,))
        self.assertEqual(a.dtype, np.float64)
        self.assertEqual(b.dtype, np.float64)
        self.assertLess(a.max(), 1e-5)
        np.testing.assert_array_equal(b, 0)
        for key in "ABV":
            args[2][key].fill(0)
        np.testing.assert_array_equal(check(*args)[0], a)

    def test_changed_inputs(self):
        for key in ("x", "z", "prob"):
            args = example()
            args[0][key].flat[0] += 1e-5
            with self.assertRaises(AssertionError):
                check(*args)
        args = example()
        args[0]["prob"][0, 0] -= 1e-12
        with self.assertRaises(AssertionError):
            check(*args)

    def test_incorrect_direction_or_common_score(self):
        for key in ("change", "moved", "common"):
            args = example()
            args[0][key].flat[0] += 0.01
            with self.assertRaises(AssertionError):
                check(*args)
        for i in range(3):
            args = example()
            args[2]["U"][2, i].fill(0)
            with self.assertRaises(AssertionError):
                check(*args)

    def test_live_perturbation(self):
        args = example()
        args[0]["physical"][0, 0, 0, 0] += 0.001
        with self.assertRaises(AssertionError):
            check(*args)
        raw, prev, train, head, scores = example()
        raw["physical"][0, 0, 0, 0] = -1e-6
        prev["pred"][0, 0, 0, 0, 0] = scores[0, 0, 0, 0, 0] = 1e-6
        with self.assertRaises(AssertionError):
            check(raw, prev, train, head, scores)

    def test_invalid_inputs(self):
        args = example()
        args[0]["prob"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            check(*args)
        args = example()
        with self.assertRaises(ValueError):
            check(*args[:-1], args[-1][:2])
