import unittest

import numpy as np
import rtm_repair_retime_run as run
import test_repair_crossbody_run as fixture
import torch


class RetimeRun(unittest.TestCase):
    def test_both_forecasts_share_prompts_and_reproduce_margins(self):
        slot, b, _, g, w, heads, other, _ = fixture.CrossbodyRunTest.inputs()
        rng = torch.Generator().manual_seed(6695)
        features = torch.randn(48, 2, 7, dtype=torch.double, generator=rng)
        features[:, 1, 6] = features[:, 0, 6]
        hist = torch.randn(2, 256, 48, 2, 2, dtype=torch.double, generator=rng)
        hist[1, :10] = hist[0, :10]
        v, _ = run.paired(
            slot, features, b, hist, g, [(w, heads), (-w, heads)], [other, -other]
        )
        self.assertEqual(v.shape, (2, 2, 7, 48, 4, 2, 32))
        np.testing.assert_allclose(v[:, :, 1], v[:, :, 4], rtol=0, atol=2e-6)
        for h in (0, 6):
            np.testing.assert_array_equal(v[:, 0, h], v[:, 1, h])
        self.assertGreater(abs(v[:, 0, 1] - v[:, 1, 1]).max(), 0.01)
        for k in (0, 1):
            expected = run.cross.prior.encode(features, hist[k], b, True)
            y = run.cross.prior.fit.direct(heads[0], expected, b).numpy()
            np.testing.assert_array_equal(v[0, k, 2].reshape(48, 256).T, y)
        np.testing.assert_array_equal(
            v[:, 0, :, :, 0, 0, :10], v[:, 1, :, :, 0, 0, :10]
        )
