"""Independent fixtures for calibrated audit rules without using model outputs."""

import unittest

import numpy as np
import rtm_repair_memowitnesscal_verify as p


def panel():
    return {
        "action": np.zeros((13, 13, 13, 2, 3, 5), dtype=np.int8),
        "witness": np.zeros((64, 2, 2, 2, 2), dtype=np.int8),
        "endpoints": np.zeros((2, 3, 64, 2, 2, 2, 2, 2, 8), dtype=np.int8),
    }


class CalibratedAudit(unittest.TestCase):
    def test_audit_and_witness(self):
        x = panel()
        a = x["action"]
        a[..., 1] = 1
        # Refresh on a nonzero first audit or a positive witness, respectively.
        a[1:, ..., 2] = 1
        a[..., 2, 3] = 1
        a[:, :, 0, ..., 4] = 1
        for h in (0, 1):
            x["witness"][:, :, h, :, 0] = 2 * h - 1
            y = x["endpoints"][:, :, :, :, h, :, :, :, 1]
            y[:] = 1 - 2 * h
            y[..., 0, 1] = 2 * h - 1
        # Reader 1 only follows the first record, changed by half the checks.
        # Reader 0 is a permanent tie so its disagreement is always zero.
        rates = np.array([0.25, 0.1, 0.45, 0.05, 0.2])[:, None]
        q = np.array([0, 0.1, 0.25, 0.45])
        gains = (rates - q) / 2
        changes = (rates * (1 - q) + (1 - rates) * q) / 2
        take = np.stack(
            np.broadcast_arrays(0, 1, 1 - (1 - rates) ** 12, 0.5, (1 - q) ** 12),
            axis=-1,
        )
        groups = np.full((2, 16, 4, 8, 5), 0.5)
        diff = np.zeros_like(groups)
        groups[:, :, :, 1] = 0.79 + (take * gains[..., None]).mean(0)
        diff[:, :, :, 1] = (take * changes[..., None]).mean(0)
        expected = {"groups": groups, "summary": groups.mean((1, 2)), "changed": diff}
        p.verify(x, expected)
        expected["changed"][1, 2, 3, 1, 1] += 0.001
        with self.assertRaises(AssertionError):
            p.verify(x, expected)

    def test_complementary_rules_and_ties(self):
        x = panel()
        # Only one out of eight rows in field 3, with a tie at the fresh
        # endpoint. Rule zero accepts and rule one rejects on the recent slot.
        x["endpoints"][0, :, 12, 0, :, :, :, 0, 5] = 1
        a = x["action"].astype(bool)
        x["action"] = a
        a[:, :, :, 1, :, 0] = True
        a[:, :, :, 1, :, 2] = True
        result = p._scores(x)
        np.testing.assert_allclose(result["groups"], 0.5, rtol=0, atol=1e-12)
        q = np.array([0, 0.1, 0.25, 0.45])
        change = (0.21 * (1 - q) + 0.79 * q) / 16
        expected = np.zeros_like(result["changed"])
        expected[0, 3, :, 5, :] = change[:, None] * [0, 1, 0, 1, 1]
        np.testing.assert_allclose(result["changed"], expected, rtol=0, atol=1e-12)

    def test_profile_and_slot(self):
        from rtm_repair_memofixedmix_integrate import integrate

        x = panel()
        rng = np.random.default_rng(8010)
        x["endpoints"][:] = rng.integers(-1, 2, size=x["endpoints"].shape)
        v = x["endpoints"]
        v[..., 1, 0, :] = v[..., 0, 0, :]
        i, j, k = np.indices((13, 13, 13))
        for slot, obs in enumerate((i, j)):
            x["action"][:, :, :, slot, :, 1] = (obs > k)[..., None]
        expected = p._scores(x)
        # Fold each reader's retain and audit-only votes into a two-method
        # fixed-context fixture with the R7998 recheck rules.
        for reader in (0, 7):
            base = np.repeat(v[..., 0, 0, reader, None], 2, axis=-1)
            flip = np.repeat(v[..., 0, reader, None, None], 6, axis=-1).reshape(
                *base.shape[:-1], 2, 3, 2
            )
            flip[..., 2, 1] = v[..., 1, reader]
            ref = integrate(base, flip)
            for key in ("groups", "changed"):
                np.testing.assert_allclose(
                    expected[key][..., reader, :2], ref[key], atol=1e-12, rtol=0
                )

    def test_invalid_inputs(self):
        for key in ("action", "witness", "endpoints"):
            x = panel()
            x[key].flat[0] = 2
            with self.assertRaises(ValueError):
                p._scores(x)
            x[key] = x[key][1:]
            with self.assertRaises(ValueError):
                p._scores(x)
