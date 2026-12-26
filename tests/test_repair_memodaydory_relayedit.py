"""Selected synthetic trajectories for selective writes in one GDP head."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_relayedit import predict


@unittest.skipIf(torch is None, "requires torch")
class RelayEdit(unittest.TestCase):
    def read(self, *examples):
        rows = np.asarray(examples, dtype=np.int64)
        before = rows.copy()
        output = predict(rows)
        scores = output["scores"]
        self.assertEqual(scores.shape, (7, len(rows), 2))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(output["restored"].dtype, np.float64)
        np.testing.assert_array_equal(output["restored"], scores[0])
        np.testing.assert_array_equal(rows, before)
        np.testing.assert_allclose(scores[4], scores[6], rtol=0, atol=1e-9)
        return scores

    def test_agreement_and_low_trust(self):
        base, always, raw, once, repeat, rule, _ = self.read(
            (-1, 1, 0, 1, 0, 0, 0, 2),
            (-1, 1, 1, 1, 0, 0, 0, 2),
            (-1, 1, 1, -1, 0, 0, 0, 2),
            (1, -1, 0, 1, 2, 2, 4, 7),
            (1, -1, 0, -1, 1, 1, 1, 3),
        )
        for arm in (raw, once, repeat):
            np.testing.assert_array_equal(arm[[0, 2, 3, 4]], base[[0, 2, 3, 4]])
        np.testing.assert_array_equal(always[[2, 3]], base[[2, 3]])
        np.testing.assert_allclose(always[0], repeat[1], rtol=0, atol=1e-12)
        self.assertLess(base[0, 0], 0)
        self.assertGreater(always[0, 0], 0)
        np.testing.assert_array_equal(
            rule, [[-1, 1], [1, 1], [-1, 1], [1, -1], [1, -1]]
        )

    def test_protection_before_later_updates(self):
        base, always, raw, once, repeat, _, _ = self.read(
            (-1, -1, 1, 1, 0, 0, 0, 0),
            (-1, -1, 1, 1, 1, 0, 0, 4),
            (-1, -1, 1, 1, 2, 0, 0, 7),
        )
        np.testing.assert_allclose(always, repeat, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            base, -0.0125 / np.sqrt(2.000002), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(once, repeat, atol=1e-12, rtol=0)
        np.testing.assert_allclose(repeat[:, 1], base[:, 1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(raw[0], once[0], atol=1e-12, rtol=0)
        # A raw write along a leaks exactly the overlap fraction into b.
        np.testing.assert_allclose(
            raw[:, 1] - base[:, 1],
            (raw[:, 0] - base[:, 0]) * np.array([0.0, 0.5, 0.875]),
            atol=1e-12,
            rtol=0,
        )
        self.assertTrue((repeat[:, 0] > base[:, 0]).all())

    def test_orthogonal_neighbors_leak_after_diagonal_update(self):
        base, _, raw, once, repeat, _, _ = self.read(
            (-1, 1, 1, 1, 0, 0, 0, 2),
            (-1, 1, 1, 1, 0, 0, 1, 2),
            (-1, 1, 1, 1, 0, 0, 4, 2),
        )
        np.testing.assert_allclose(raw, once, atol=1e-12, rtol=0)
        np.testing.assert_allclose(repeat[:, 1], base[:, 1], atol=1e-12, rtol=0)
        self.assertFalse(np.isclose(base[2, 1], base[0, 1]))
        effect = repeat[0, 0] - base[0, 0]
        self.assertGreater(effect, 0)
        # The normalized 45-degree key has equal coordinates. On every
        # projected step only the a component survives for the next update.
        loss = 0.25 / (1 + 1e-6)
        self.assertAlmostEqual(
            once[1, 1] - base[1, 1], -effect * 0.98 * loss, places=11
        )
        for i, length in enumerate((0, 1, 4)):
            self.assertAlmostEqual(
                repeat[i, 0] - base[i, 0],
                effect * (0.98 * (1 - loss)) ** length,
                places=11,
            )
        self.assertGreater(abs(once[2, 1] - base[2, 1]), 1e-5)

    def test_later_closed_form_and_sign_reversal(self):
        examples = [
            (1, -1, 1, -1, 2, 1, 4, 5),
            (-1, -1, 1, 1, 1, 2, 1, 7),
            (1, 1, 1, -1, 0, 0, 4, 4),
        ]
        reversed_rows = [
            (-a, -b, trust, -obs, *rest) for a, b, trust, obs, *rest in examples
        ]
        scores = self.read(*examples, *reversed_rows)
        np.testing.assert_allclose(scores[:, :3], -scores[:, 3:], atol=1e-12, rtol=0)
        np.testing.assert_allclose(scores[4, :, 1], scores[0, :, 1], atol=1e-12, rtol=0)
        # Reordering and reducing the batch cannot change a trajectory.
        np.testing.assert_allclose(
            self.read(examples[1]), scores[:, 1:2], atol=1e-12, rtol=0
        )

    def test_malformed_inputs(self):
        row = np.array([[-1, 1, 1, 1, 0, 0, 1, 5]], np.int64)
        for bad in (row[:0], row.ravel(), row[:, :-1], row.astype(float)):
            with self.assertRaises(ValueError):
                predict(bad)
        for j, value in enumerate((0, 2, -1, 0, 3, -1, 2, 8)):
            bad = row.copy()
            bad[0, j] = value
            with self.subTest(field=j), self.assertRaises(ValueError):
                predict(bad)
