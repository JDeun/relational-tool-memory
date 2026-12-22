"""Analytic full-profile peer evidence and conflict-only reversal controls."""

import unittest

import numpy as np
from rtm_repair_memopeerfix_audit import audit


def _fixture():
    rng = np.random.default_rng(31)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    q, main, partner = state // 4, state // 2 % 2, state % 2
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ main, b, b ^ partner, q), axis=-1)
    # Only three records concern quantity. All other records match half
    # the probe labels but never support either complete quantity profile.
    train = main[:128].copy()
    train[:2] = q[:2]
    train[2] = 1 - q[2]
    choice = np.arange(128) % 8
    e0, e1, e2 = np.eye(3)
    tilted = 0.5 * e0 + np.sqrt(0.75) * e1
    # Antipodal pairs ensure a zero training mean after unit normalization.
    selected = np.array([e0, e1, tilted])
    index = np.arange(128) % 2
    emb = np.vstack((selected, -selected, np.tile([e2, -e2], (61, 1)), selected[index]))
    emb *= rng.uniform(0.1, 7, size=(256, 1))
    cosine = np.array([0.5, np.sqrt(0.75)])[index]
    clean = np.column_stack((np.exp(-16 * cosine), np.ones(128)))
    x = _expected(index, clean, choice)
    return emb, bits, train, choice, x


def _expected(index, clean, choice):
    support = np.stack((clean, clean[:, ::-1]))
    permit = support[..., 1] - support[..., 0] > 1e-12
    stored = np.stack((choice >= 4, choice < 4))
    mismatch = stored[..., None] != np.arange(2)
    reverse = np.stack(
        (mismatch & permit[..., None], mismatch, np.zeros_like(mismatch)), axis=-1
    )
    return {
        "index": index.astype(np.int64),
        "support": support,
        "permit": permit,
        "reverse": reverse,
    }


class PeerFixAuditTest(unittest.TestCase):
    def test_exclusion_and_permission_for_conflicting_report_only(self):
        args = _fixture()
        expected = args[-1]
        out = audit(*args)
        self.assertEqual(set(out), set(expected))
        self.assertTrue(out["permit"][0].all())
        self.assertFalse(out["permit"][1].any())
        self.assertFalse(out["reverse"][..., 2].any())
        np.testing.assert_array_equal(out["reverse"][..., 1].sum(axis=-1), 1)
        # Changing only the requested probe toggles the quantity answer but
        # never changes retrieval, relative peer support or permission.
        choice = args[3] ^ 4
        flipped = {**expected, "reverse": expected["reverse"][:, :, ::-1]}
        audit(*args[:3], choice, flipped)

    def test_equal_support_and_first_record_in_a_tie(self):
        emb, bits, train, choice, _ = _fixture()
        emb.fill(0)
        x = _expected(np.zeros(128), np.ones((128, 2)), choice)
        out = audit(emb, bits, train, choice, x)
        self.assertFalse(out["permit"].any())
        self.assertFalse(out["reverse"][..., 0].any())

    def test_first_near_maximum_and_support_tolerance(self):
        emb, bits, train, choice, _ = _fixture()
        emb[128:] = emb[1] = [1, 0, 0]
        emb[4] = -emb[1]
        emb[0] = [np.cos(1e-6), np.sin(1e-6), 0]
        emb[3] = -emb[0]
        for angle, permit_flip in ((2e-7, False), (6e-7, True)):
            emb[2] = [np.cos(angle), np.sin(angle), 0]
            emb[5] = -emb[2]
            clean = np.tile([1, np.exp(16 * (np.cos(angle) - 1))], (128, 1))
            x = _expected(np.zeros(128), clean, choice)
            out = audit(emb, bits, train, choice, x)
            np.testing.assert_array_equal(out["permit"][1], permit_flip)

    def test_no_peers_of_either_sign(self):
        emb, bits, train, choice, _ = _fixture()
        train[1:3] = bits[1:3, :, 0] ^ bits[1:3, :, 1]
        emb[128:] = emb[0]
        x = _expected(np.zeros(128), np.zeros((128, 2)), choice)
        self.assertFalse(audit(emb, bits, train, choice, x)["permit"].any())

    def test_reject_corrupt_report_and_malformed_inputs(self):
        args = _fixture()
        for key, array in args[-1].items():
            bad = array.copy()
            if bad.dtype.kind == "b":
                bad.flat[0] = not bad.flat[0]
            else:
                bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(*args[:-1], {**args[-1], key: bad})
        for i, bad in enumerate((args[0][:-1], args[1] * 0, args[2] + 2, args[3] + 8)):
            altered = list(args)
            altered[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                audit(*altered)
