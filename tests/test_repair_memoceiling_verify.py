"""Synthetic primal allocations for the R7652 dual and decision checks."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memoceiling_verify as audit


def _fixture():
    # Generate a candidate independently by sorting likelihood-ratio ties.
    h, l = mass = np.array([[54, 6, 6, 14], [42, 18, 18, 2]], np.int64)
    for _ in range(3):
        h, l = np.kron(h, mass[0]), np.kron(l, mass[1])
    ratios = {}
    for i, (p, q) in enumerate(zip(h, l, strict=True)):
        if 3 * p > q:
            ratios.setdefault(Fraction(int(p), int(q)), []).append(i)
    room = 80**4 // 4
    safe = np.zeros(256)
    for key in sorted(ratios, reverse=True):
        block = ratios[key]
        need = l[block].sum()
        safe[block] = min(room, need) / need
        room -= min(room, need)
    action = np.full((5, 256, 256, 4), 0.25)
    for k in range(5):
        high = (k * h + (4 - k) * l)[:, None] * h
        low = ((4 - k) * h + k * l)[:, None] * l
        action[k, :, :, 0] = np.where(3 * high == low, 0.25, 3 * high > low)
    action[..., 1] = np.where(3 * h == l, 0.25, 3 * h > l)
    action[..., 2] = safe
    restore = np.zeros((5, 2, 2, 4))
    total = np.zeros((5, 4))
    for k, old, cur in np.ndindex(5, 2, 2):
        weight = np.outer((h, l)[old], (h, l)[cur]) / 80**8
        a = (weight[..., None] * action[k]).sum((0, 1))
        r = restore[k, old, cur] = 0.825 - 0.05 * a if cur else 0.775 + 0.15 * a
        total[k] += r * (k if old == cur else 4 - k) / 8
    vote = np.zeros((2, 64, 8, 4, 17), np.int8)
    for context, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for world, (a, b) in enumerate(np.ndindex(2, 2)):
            answer = 1 - 2 * (lf ^ rf ^ a ^ b)
            vote[0, :, context, world, 0] = answer
            vote[1, :, context, world, 0] = -answer
    response = np.full((5, 4, 2, 17), 0.5)
    response[:, :, 0, 0] = total
    response[:, :, 1, 0] = 1 - total
    return (
        {"vote": vote},
        {"action": action},
        {
            "calls": np.full_like(restore, 1.25),
            "total": total,
            "restore": restore,
            "response": response,
        },
    )


class MemoCeilingVerify(unittest.TestCase):
    def test_primal_meets_both_ceilings(self):
        x, z, y = _fixture()
        out = audit.verify(x, z, y)
        np.testing.assert_allclose(out["restore"][..., 3], 0.8125)
        np.testing.assert_allclose(out["total"][2, 0], out["total"][2, 1])
        np.testing.assert_allclose(out["total"][:, 0], out["response"][:, 0, 0, 0])
        np.testing.assert_allclose(out["restore"][:, :, 1, 2], 0.8125)
        self.assertTrue((out["restore"][..., 2] >= 0.8125 - 1e-12).all())
        self.assertTrue((out["total"][:, 0] >= out["total"][:, 1] - 1e-12).all())
        with self.assertRaises(AssertionError):
            audit.verify(x, z, dict(y, response=np.full_like(y["response"], 0.5)))

    def test_exact_indifference_and_zero_price(self):
        choice, value = audit._bayes(np.array([1, 1, 1]), np.array([2, 3, 4]))
        np.testing.assert_array_equal(choice, [1, 0.25, 0])
        self.assertAlmostEqual(
            value, (37 + 2 * 31 + 31 + 3 * 33 + 31 + 4 * 33) / (40 * 12)
        )
        h = np.array([audit._UNIT * 9 // 10, audit._UNIT // 10])
        l = h[::-1]
        choice, value = audit._dual(h, l)
        np.testing.assert_array_equal(choice, [1, 0])
        self.assertAlmostEqual(value, 0.8 + (3 * 0.9 - 0.1) / 40)

    def test_reject_changed_rule_despite_equal_mean(self):
        x, z, y = _fixture()
        protected = z["action"][0, 0, :, 2]
        partial = np.flatnonzero((protected > 0) & (protected < 1))
        i, j = partial[:2]
        delta = min(protected[i], 1 - protected[i]) / 2
        z["action"][:, :, i, 2] += delta
        z["action"][:, :, j, 2] -= delta
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)

    def test_past_is_unavailable_to_recent_control(self):
        x, z, y = _fixture()
        z["action"][0, 5, 8, 1] = 0.125
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)
        z["action"][0, 5, 8, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(x, z, y)

    def test_constant_actions_restore_per_environment(self):
        a = np.zeros((5, 256, 256, 4))
        a[..., 1] = 1
        a[..., 2] = 0.25
        y = audit._evaluate(a, audit._histories(), np.full((2, 17), 0.5))
        np.testing.assert_allclose(y["restore"][0, 0, 0], [0.775, 0.925, 0.8125, 0.775])
        np.testing.assert_allclose(y["restore"][0, 0, 1], [0.825, 0.775, 0.8125, 0.825])
        np.testing.assert_allclose(y["calls"], 1.25)
        np.testing.assert_allclose(y["response"], 0.5)


if __name__ == "__main__":
    unittest.main()
