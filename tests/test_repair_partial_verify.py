"""Synthetic checks of the flat 625-route audit. No library calls or archives."""

import unittest

import numpy as np
import rtm_repair_partial_filter as dense
import rtm_repair_partial_verify as audit


class PartialReplay(unittest.TestCase):
    def test_prior_and_unrelated_codes(self):
        pi, marginal, independent = audit._prior()
        np.testing.assert_allclose(pi, dense.prior(), rtol=0, atol=1e-15)
        np.testing.assert_allclose(marginal.sum(-1), 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose(independent.sum(), 1, rtol=0, atol=1e-15)
        table = audit._codes().reshape(16, 625, 2, 4)
        np.testing.assert_array_equal(table.sum(-1), 1)
        np.testing.assert_array_equal(table[:, -1], 0.25)
        idx = np.ravel_multi_index((0, 0, 4, 3), (5,) * 4)
        np.testing.assert_array_equal(table[9, idx, 0], [0, 0, 0, 1])
        np.testing.assert_array_equal(table[9, idx, 1], [0, 0.5, 0, 0.5])

    def test_dense_agreement_and_no_future_reply(self):
        rng = np.random.default_rng(128)
        seen = rng.integers(2, size=(2, 3, 48, 4), dtype=np.int8)
        flip = rng.integers(-1, 4, size=(5, *seen.shape[:-1]), dtype=np.int8)
        reply = rng.integers(2, size=flip.shape, dtype=np.int8)
        actual, final = audit.replay(seen, flip, reply)
        expected, last = dense.replay(seen, flip, reply)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(final, last, rtol=0, atol=1e-12)
        altered = reply.copy()
        altered[..., 42] ^= 1
        bad, invalid = audit.replay(seen, flip, altered)
        np.testing.assert_array_equal(bad[..., :43, :], actual[..., :43, :])
        self.assertTrue((abs(final - invalid).max(axis=(1, 2, 3, 4)) > 1e-6).all())
        self.assertTrue((bad[..., 43:, :] != actual[..., 43:, :]).any())

    def test_receipts_use_the_requested_cell_only(self):
        rng = np.random.default_rng(45)
        w = audit.src.schedule(901)
        shape = (6, 12, 96, 4)
        x = rng.integers(2, size=shape, dtype=np.int8)
        fresh = rng.integers(2, size=shape, dtype=np.int8)
        book = np.arange(192).reshape(6, 4, 4, 2).astype(str)
        variant = rng.integers(4, size=shape[:-1], dtype=np.int8)
        family = np.arange(6)[:, None, None, None]
        w.update(
            source=x,
            seen=x.copy(),
            fresh=fresh,
            book=book,
            variant=variant,
            pastRaw=book[family, variant[..., None], [0, 1, 0, 1], x],
        )
        flip = rng.integers(-1, 4, size=(3, 5, 6, 12, 96), dtype=np.int8)
        intervened = x ^ (flip[..., None] == np.arange(4))
        routed = audit.src.world.apply(intervened, w["route"], fresh)
        reply = np.stack([routed[..., t, t % 4] for t in range(96)], -1)
        raw = book[family[..., 0], variant, 2 + np.arange(96) % 2, reply]
        u = {"flip": flip, "reply": reply, "raw": raw}
        key = audit._receipts(w, u)
        baseline = audit.src.world.apply(x, w["route"], fresh)
        np.testing.assert_array_equal(key, baseline.reshape(*key.shape, 2) @ [2, 1])
        raw[2, 3, 0, 4, 42] = "bad"
        with self.assertRaises(AssertionError):
            audit._receipts(w, u)


if __name__ == "__main__":
    unittest.main()
