"""Toy primal fits for checking the independent deletion and revision audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_revise_fitcheck import verify


def primal(x, q, response):
    target = np.where(response, 1.0, -1.0)
    weights = np.linalg.solve(np.eye(x.shape[1]) + x.T @ x, x.T @ target)
    return q @ weights.astype(np.float32).astype(np.float64)


def produce(x, q, yes, group, kind):
    z, o = [], []

    def append(labels, rows):
        answers = labels[rows]
        z.append(primal(x[0][rows], q[0], answers[:, 0] ^ answers[:, 1]))
        width = x[1].shape[-1]
        result = primal(
            x[1][rows].reshape(-1, width),
            q[1].reshape(-1, width),
            answers.flatten(),
        )
        o.append(result.reshape(-1, 2))

    append(yes, slice(None))
    for g in sorted(set(group)):
        append(yes, group != g)
        for code in range(16):
            labels = yes.copy()
            bits = [bit == "1" for bit in f"{code:04b}"[::-1]]
            labels[(group == g) & (kind == 0)] = bits[:2]
            labels[(group == g) & (kind == 1)] = bits[2:]
            append(labels, slice(None))
    return np.stack(z), np.stack(o)


def toy(count=3):
    rng = np.random.default_rng(7319)

    def design(n):
        x, h = rng.normal(size=(n, 7)), rng.normal(size=(n, 2, 9))
        x[:, -1] = h[:, :, -1] = 1.0
        return x, h

    group = np.tile(np.array([79, 3, 15], dtype=np.int64)[:count], 4)
    kind = np.repeat(np.array([1, 0, 1, 0], dtype=np.int64), count)
    yes = np.stack((group == 3, (group == 79) ^ (kind == 1)), axis=1)
    return design(len(group)), design(5), yes, group, kind


class ReviseFitCheck(unittest.TestCase):
    def test_full_deleted_and_every_code(self):
        for count in (1, 3):
            with self.subTest(count=count):
                args = toy(count)
                z, o = produce(*args)
                if count == 1:
                    self.assertFalse(z[1].any() or o[1].any())
                snapshots = [a.copy() for a in (*args[0], *args[1], *args[2:], z, o)]
                self.assertIs(verify(*args, z, o), True)
                for a, b in zip(
                    (*args[0], *args[1], *args[2:], z, o), snapshots, strict=True
                ):
                    np.testing.assert_array_equal(a, b)

    def test_variant_order_and_score_corruption(self):
        args = toy()
        z, o = produce(*args)
        for i in (0, 1, 2, 17, 18, 33, 35, 51):
            for score in (z, o):
                with self.subTest(variant=i, rank=score.ndim):
                    before = score[i, -1].copy()
                    score[i, -1] += 3e-6
                    with self.assertRaisesRegex(ValueError, f"variant {i},"):
                        verify(*args, z, o)
                    score[i, -1] = before
        with self.assertRaises(ValueError):
            verify(*args, z, o[:, :, ::-1])
        z[[1, 18]] = z[[18, 1]]
        with self.assertRaises(ValueError):
            verify(*args, z, o)

    def test_sign_and_inclusive_threshold_override_numeric_tolerance(self):
        args = toy()
        q = args[1]
        z, o = produce(*args)
        q[0][1] *= (0.25 - 1e-7) / z[0, 1]
        q[1][2, 1] *= (-0.25 + 1e-7) / o[0, 2, 1]
        q[0][0] = q[1][0] = 0.0
        z, o = produce(*args)
        self.assertIs(verify(*args, z, o), True)
        for score, loc, value in (
            (z, (0, 0), 1e-12),
            (o, (0, 0, 1), -1e-12),
            (z, (0, 1), 0.25),
            (o, (0, 2, 1), -0.25),
        ):
            original = score[loc]
            self.assertLess(abs(original - value), 2e-6)
            score[loc] = value
            with self.assertRaises(ValueError):
                verify(*args, z, o)
            score[loc] = original
        z[0, 1] -= 1e-6
        self.assertIs(verify(*args, z, o), True)

    def test_malformed_inputs(self):
        args = toy()
        x, q, yes, group, kind = args
        z, o = produce(*args)
        inconsistent = yes.copy()
        inconsistent[0, 0] ^= True
        unbalanced = kind.copy()
        unbalanced[0] = 0
        for index, value in (
            (0, list(x)),
            (0, (x[0], x[1][:, :1])),
            (0, (x[0], x[1].astype(np.float32))),
            (0, (x[0] * np.nan, x[1])),
            (1, (q[0][:, :-1], q[1])),
            (1, (q[0], q[1][..., :-1])),
            (1, (q[0][:0], q[1][:0])),
            (2, yes.astype(np.int64)),
            (2, inconsistent),
            (3, group.astype(np.int32)),
            (3, group[:, None]),
            (3, np.zeros_like(group)),
            (4, kind + 1),
            (4, unbalanced),
            (5, z[:-1]),
            (5, z.astype(np.float32)),
            (6, o[..., :1]),
            (6, np.full_like(o, np.inf)),
        ):
            with self.subTest(index=index), self.assertRaises(ValueError):
                bad = [*args, z, o]
                bad[index] = value
                verify(*bad)
