"""Analytic fixed-context rechecks without model data."""

import unittest

import numpy as np
import rtm_repair_memofixedmix_verify as check


def blank():
    return {
        "base": np.zeros((2, 3, 64, 2, 2, 2, 15), np.int8),
        "flip": np.zeros((2, 3, 64, 2, 2, 2, 2, 3, 15), np.int8),
    }


def difference(e, q):
    # Convolve audit differences instead of summing over count pairs.
    law = [1]
    for _ in range(12):
        law = np.convolve(law, [(1 - e) * q, e * q + (1 - e) * (1 - q), e * (1 - q)])
    return law


class FixedMixVerification(unittest.TestCase):
    def test_one_informative_slot(self):
        x = blank()
        groups = np.full((2, 16, 4, 15), 0.5)
        changed = np.zeros_like(groups)
        for slot, versions in enumerate(np.indices((2, 2))):
            # In just one field, reader 0 keeps the selected record.
            # Reader 1 ties and reader 2 reverses the record even on no flip.
            field = 1 + slot
            tools = slice(4 * field, 4 * field + 4)
            base = x["base"][slot, :, tools]
            base[:] = (1 - 2 * versions)[..., None]
            base[..., 1] = 0
            base[..., 2] *= -1
            flip = x["flip"][slot, :, tools]
            flip[:] = base[..., None, None, :]
            # Readers 3..5 accept only one audit bin each and 6 always accepts.
            for w in range(3):
                flip[..., slot, w, 3 + w] *= -1
            flip[..., slot, :, 6] *= -1
            groups[slot, field] = 0.79
            groups[slot, field, :, 1:3] = (0.5, 0.21)
            changed[slot, field, :, 1:3] = 1
            for u, q in enumerate((0, 0.10, 0.25, 0.45)):
                # Only half of calls address the informative slot. The two
                # original sources have the same five marginal error rates.
                for e in (0.25, 0.10, 0.45, 0.05, 0.20):
                    d = difference(e, q)
                    p = np.array([d[:12].sum(), d[12], d[13:].sum(), 1]) / 10
                    groups[slot, field, u, 3:7] += p * (e - q)
                    changed[slot, field, u, 3:7] += p * (e + q - 2 * e * q)
        check.verify(
            x, {"groups": groups, "summary": groups.mean((1, 2)), "changed": changed}
        )

    def test_profile_and_single_order(self):
        x = blank()
        # One of eight rows in field 3 reads the recent value in profile 0.
        x["base"][0, 0, 13, 1, :, :, 14] = [1, -1]
        x["flip"][:] = x["base"][..., None, None, :]
        groups = np.full((2, 16, 4, 15), 0.5)
        changed = np.zeros_like(groups)
        for e, f in (
            (0.25, 0.10),
            (0.10, 0.25),
            (0.45, 0.05),
            (0.05, 0.45),
            (0.20, 0.20),
        ):
            p = difference(e, f)[14:].sum() / 40
            groups[0, 3, :, 14] += p * (0.5 - f)
            changed[0, 3, :, 14] += p
        check.verify(
            x, {"groups": groups, "summary": groups.mean((1, 2)), "changed": changed}
        )

    def test_invalid_votes_and_disagreement(self):
        x = blank()
        groups = np.full((2, 16, 4, 15), 0.5)
        changed = np.zeros_like(groups)
        changed[0, 0, 0, 1] = 0.2
        with self.assertRaises(AssertionError):
            check.verify(
                x,
                {"groups": groups, "summary": groups.mean((1, 2)), "changed": changed},
            )
        x["base"].flat[0] = 2
        with self.assertRaises(ValueError):
            check._scores(x)
        x["base"].flat[0] = 0
        x["flip"] = x["flip"][..., :2, :]
        with self.assertRaises(ValueError):
            check._scores(x)
