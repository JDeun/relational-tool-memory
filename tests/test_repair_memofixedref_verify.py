"""Synthetic anchor, double-error and independent-tie checks for R7782."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memofixedref_verify as audit


def _fixture():
    edit = np.zeros((64, 2, 2, 10))
    edit[:, 0, :, 3] = [0.75, -0.375]
    edit[:, 1, :, 3] = [0.25, -0.375]
    edit[:4] *= -1
    edit[4:8, 0] = 0
    coef = np.zeros(10)
    coef[3] = 2
    d = {"edit": edit, "coef": coef}
    side = np.empty((4, 1024, 2))
    reference = np.zeros((2, 4, 1024, 37), np.int8)
    direct = np.empty_like(side)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for i, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left, right = 1 - 2 * (a ^ lf), 1 - 2 * (b ^ rf)
            side[w, i::8] = [left, right]
            reference[:, w, i::8, 0] = left * right * (1 - 2 * rev)
            direct[w, i::8] = [left * (1, 0.75)[a], right * (0.5, 0.75)[b]]
    direct[:, :64] *= -1
    direct[:, 64:128, 0] = 0

    raw, model = [], []
    kernels = np.zeros((2, 2, 3, 3))
    margins = np.zeros((2, 4, 1024, 2, 8))
    u = np.arctanh(0.5) / 16
    for m, s in enumerate((1, -1)):
        # New evidence occupies (left 0, right 1), old evidence (1, 0).
        # The asymmetric kernel catches transposed anchor placements.
        kernels[m, 0, 0, 1] = 4 * s
        kernels[m, 0, 1, 0] = -2 * s
        signals = np.zeros((4, 1024, 2, 6))
        signals[..., 0, 3] = side[..., 0] * u
        signals[..., 1, 4] = side[..., 1] * u
        context = np.zeros((4, 3, 1024, 2, 3))
        context[:, 0, :, :, 0:2] = signals[..., 3:5][..., ::-1]
        raw.append({"signals": signals, "contextSignal": context})
        a = np.zeros((4, 2, 2, 4, 1024, 2), np.float32)
        neutral = np.zeros((4, 2, 4, 1024, 2), np.float32)
        neutral[:, :, :2, :, 1] = 7
        neutral[:, :, 2:, :, 1] = -3
        new = s * side
        old = side * [1, -1]
        a[:, 0, :, 0, :, 0] = 4 * new.transpose(0, 2, 1)
        a[:, 1, :, 2, :, 0] = -4 * old.transpose(0, 2, 1)
        model.append({"anchored": a, "neutral": neutral})
        margins[m, ..., 0] = new
        margins[m, ..., 1] = old
        margins[m, ..., 2] = side * u
        margins[m, ..., 3] = side * u
        margins[m, ..., 4] = side * s * 0.25
        margins[m, ..., 5] = -side * s * 0.125
        margins[m, ..., 6] = direct
    z = {"margins": margins, "vote": np.sign(margins).astype(np.int8)}
    ref = {"kernel": kernels, "vote": reference}
    correct = [1, 1, 0, 1]
    wrong = [0, 0, 1, 1]
    split = [0.5, 0, 0, 0]
    ties = [0.5, 0.25, 0.25, 0.5]
    groups = np.tile(
        np.array(
            [
                [correct, split, correct, correct, correct, wrong, correct, ties],
                [wrong, split, correct, correct, wrong, correct, correct, ties],
            ]
        )[:, None],
        (1, 16, 1, 1),
    )
    groups[:, 0, 6] = wrong
    groups[:, 1, 6] = [0.75, 0.5, 0, 0.5]
    y = {
        "groups": groups,
        "overall": groups.mean(1),
        "agreement": np.array([[1.0, 0, 1, 1, 1, 1, 15 / 16, 0]] * 2),
    }
    return d, raw, ref, model, z, y


class MemoFixedRefVerify(unittest.TestCase):
    def test_all_eight_and_error_cancellation(self):
        d, raw, ref, model, z, y = _fixture()
        audit.verify(d, raw, ref, model, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, ref, model, z, dict(y, agreement=1 - y["agreement"]))
        z["vote"][1, 2, 17, 0, 4] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, ref, model, z, y)

    def test_final_answer_reversal_is_only_for_agreement(self):
        d, raw, ref, model, _, _ = _fixture()
        output = audit.decisions(d, raw, ref, model)
        v = output["vote"]
        np.testing.assert_array_equal(v[:, :, ::2], v[:, :, 1::2])
        # Changing joint method 0 affects every comparison but not accuracy.
        ref["vote"][..., 0] = 0
        y = audit.recount(v, ref["vote"])
        np.testing.assert_array_equal(
            y["agreement"], [[0, 0, 0, 0, 0, 0, 1 / 16, 1.0]] * 2
        )
        np.testing.assert_array_equal(y["overall"][:, 7], [[0.5, 0.25, 0.25, 0.5]] * 2)

    def test_opposite_tool_and_zero_reference_controls(self):
        d, raw, ref, model, _, _ = _fixture()
        raw[0]["frozen_internal_direction"] = np.arange(12.0).reshape(6, 2)
        model[0]["reference"] = np.zeros(2)
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw, ref, model)
        model[0]["reference"] = np.array([6.0, 6.75])
        audit.decisions(d, raw, ref, model)
        model[0]["anchored"][1, 0, 0, 0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw, ref, model)
        model[0]["anchored"][1, 0, 0, 0, 0, 0] -= 1
        model[1]["neutral"][0, 0, 1, 0, 0] = 1
        with self.assertRaises(ValueError):
            audit.decisions(d, raw, ref, model)

    def test_mocked_anchor_provenance_and_value(self):
        d, raw, ref, model, z, y = _fixture()
        anchor = {"anchor": np.full(3, 0.25)}
        source = (7771, 7772, 7773, 7774, 7777, 7778, 7779, 7780, 7781)
        table = dict(zip(source, (d, *raw, ref, anchor, *model, z, y), strict=True))

        def load(n, pin):
            self.assertEqual(pin, str(n))
            return table[n]

        shared = SimpleNamespace(
            file=lambda n, label: n,
            MODELS=("qwen", "gemma"),
            DEST=7771,
            REG="synthetic",
        )
        policy = SimpleNamespace(
            io=SimpleNamespace(load=load), PINS={n: str(n) for n in source}
        )
        fake = {
            "rtm_repair_memoeditmap_data": shared,
            "rtm_repair_memofixedref_data": shared,
            "rtm_repair_memofixedref_policy": policy,
        }
        with patch.dict("sys.modules", fake):
            meta, _ = audit.report()
            self.assertEqual(meta["sources"], list(map(str, source)))
            anchor["anchor"][1] = 0
            with self.assertRaises(AssertionError):
                audit.report()

    def test_float64_before_differencing_and_independent_ties(self):
        d, raw, ref, model, _, _ = _fixture()
        # Both worlds with left rule zero must receive the same local trace.
        a = model[0]["anchored"]
        a[:2, 0, 0, :, 0] = [[2**25, 1], [2**25, 0], [0, 0], [0, 0]]
        a[:2, 0, 0, :, 1] = [[3e-12, 0], [0, 0], [0, 0], [0, 0]]
        v = audit.decisions(d, raw, ref, model)["vote"]
        np.testing.assert_array_equal(v[0, 0, :2, 0, 0], [-1, 0])
        np.testing.assert_array_equal(v[0, 0, :2, 1, 0], [1, 1])


if __name__ == "__main__":
    unittest.main()
