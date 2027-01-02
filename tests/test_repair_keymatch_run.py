import unittest

import numpy as np
import rtm_repair_keymatch_run as run
import rtm_repair_keymatch_verify as verify
import torch


class NativeRetrieval(unittest.TestCase):
    def test_geometry_and_invariance(self):
        rng = np.random.default_rng(481)
        q = rng.normal(size=(96, 3, 7))
        old = rng.normal(size=q.shape)
        ids = np.tile(np.arange(4), (48, 1))
        keys = old[2 * ids.repeat(2, axis=0) + (np.arange(96) % 2)[:, None]]
        p = rng.random((96, 4))
        w, r = run.retrieve(*(torch.from_numpy(x) for x in (q, keys, p)))
        expected = verify.affinities(q, old, ids)
        np.testing.assert_allclose(w, expected, atol=1e-13)
        np.testing.assert_allclose(r, (expected * p[..., None]).sum(1), atol=1e-13)
        perm = [2, 0, 3, 1]
        o, m = run.retrieve(
            *(torch.from_numpy(x) for x in (q, keys[:, perm], p[:, perm]))
        )
        torch.testing.assert_close(o, w[:, perm])
        torch.testing.assert_close(m, r)
        z, t = run.retrieve(*(torch.from_numpy(x) for x in (q + 3, keys + 3, 1 - p)))
        torch.testing.assert_close(z, w)
        torch.testing.assert_close(t, 1 - r)

    def test_neutral_and_wrong_keys(self):
        q = torch.ones(2, 2, 1)
        keys = torch.tensor([0.0, 0.0, 1.0, 1.0])[None, :, None, None].expand(
            2, 4, 2, 1
        )
        w, r = run.retrieve(q, keys, torch.full((2, 4), 0.5))
        torch.testing.assert_close(r, torch.full_like(r, 0.5))
        self.assertTrue((w[:, 2] > w[:, 0]).all())
        with self.assertRaises(ValueError):
            run.retrieve(q, keys[:, :2], torch.ones(2, 2))

    def test_occurrences(self):
        a = np.tile(np.arange(48), (2, 16, 15))
        chosen = run.src.occurrences(a)
        self.assertEqual(chosen.shape, (2, 16, 48))
        np.testing.assert_array_equal(
            np.take_along_axis(a, chosen, axis=-1), a[..., :48]
        )
        self.assertTrue((np.diff(chosen // 48, axis=-1) == 0).all())
        with self.assertRaises(AssertionError):
            run.src.occurrences(a * 0)
