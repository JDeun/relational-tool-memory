"""CPU regression checks for the bounded historical copy prior."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaycopybound_theory as m
from rtm_repair_memodaycopybound_kernel import candidate
from rtm_repair_memodaycopyprior_kernel import estimate


class CopyBound(unittest.TestCase):
    def test_normalization_and_impossible_replies(self):
        paths = [m.words(bits) for bits in product("01", repeat=8)]
        mixed = np.array([any(w in ("01", "10") for w in row) for row in paths])
        self.assertTrue(mixed.any())
        for k in (0, 1, 4, 7, 8):
            self.assertAlmostEqual(m.historical(k).sum(), 1)
            joint = m.law(paths, k)
            self.assertAlmostEqual(joint[:, 0].sum(), 1)
            self.assertTrue((joint >= 0).all())
            self.assertTrue((joint[:, 1:] <= joint[:, :1]).all())
            self.assertAlmostEqual(joint[:, -1].sum(), 13 / 64)
            if k == 8:
                np.testing.assert_array_equal(joint[mixed], 0)
        with self.assertRaises(ArithmeticError):
            m.law(paths[:-1], 0)

    def test_selected_step_and_bernstein_guard(self):
        saved = m.read(9468)
        coef = saved["bernstein"]
        self.assertEqual(coef.shape, (33, 5))
        step = int(saved["step"])
        allowed = [j for j in range(33) if max(coef[j]) <= 0.00075]
        self.assertEqual(step, min(allowed, key=lambda j: (saved["expected"][j], j)))
        for i in range(65):
            basis = m.basis(i / 64)
            self.assertAlmostEqual(sum(basis), 1)
            self.assertTrue((basis >= 0).all())
            self.assertLessEqual(coef[step] @ basis, 0.00075)
            if i % 16 == 0:
                risk = saved["risk"][:, i // 16]
                np.testing.assert_allclose(coef @ basis, risk - risk[0], atol=1e-14)
        # Identical joint masses at all rates make all 33 choices equivalent.
        flat = np.array([[1.0] + [0.25] * 9])
        self.assertEqual(int(m.choose(dict.fromkeys(range(9), flat))["step"]), 0)

    def test_limits_and_transcript_order(self):
        history = np.ones((32, 2), np.int8)
        history[:3, 0] = -1
        old = np.ones(32, np.int8)
        site = np.array([1, 7, 9, 3, 1, 7, 9, 3])
        copy = np.arange(8) // 4
        reply = np.array([1, -1, -1, 1, 1, 1, -1, -1])
        args = (history, old, site, copy, reply)
        baseline = estimate(*args)
        for step, reader in ((0, 2), (32, 4)):
            np.testing.assert_allclose(
                candidate(*args, step), baseline[reader], rtol=0, atol=1e-14
            )
        for bad in (-1, 33):
            with self.assertRaises(ValueError):
                candidate(*args, bad)
        perm = [2, 6, 0, 1, 5, 3, 7, 4]
        other = candidate(history[::-1], old, site[perm], copy[perm], reply[perm], 17)
        np.testing.assert_array_equal(other, candidate(*args, 17))
        with self.assertRaises(ValueError):
            candidate(history, old, site, 1 - copy, reply, 17)

    def test_saved_reader_order(self):
        bank, raw = m.read(9469), m.read(9470)
        actual = raw["candidateProb"]
        decisions = m.read(9471)["decision"]
        np.testing.assert_array_equal(decisions, np.packbits(actual > 0.5, axis=-1))
        flip = (bank["old"][:, None] != bank["truth"])[:, None]
        loss = m.read(9472)["loss"]
        self.assertEqual(loss.shape, (1024, 5, 6))
        for j in range(6):
            p = actual[..., 1, :] if j == 5 else raw["prob"][..., 1, j, :]
            np.testing.assert_allclose(loss[..., j], ((p - flip) ** 2).mean((2, 3)))

    def test_saved_verification(self):
        self.assertTrue(m.read(9473)["reproduced"])
