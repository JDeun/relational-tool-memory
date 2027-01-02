"""Synthetic contracts for the direct priors. No generated stream required."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_revive_direct as direct


def training():
    h = np.zeros((30, 4, 4), dtype=np.int64)
    h[:, 0, :] = 15
    h[15:, 2, :] = 15
    h[15:, 3, :] = 9
    y = np.zeros((30, 4), dtype=np.int64)
    y[15:] = 15
    likelihood = np.zeros((30, 8))
    likelihood[:15, 0] = 1
    likelihood[15:, 1] = 1
    likelihood[:, 7] = 16**-4
    return h, y, likelihood


class DirectTests(unittest.TestCase):
    def test_planes_require_a_shared_mask(self):
        h = np.zeros((3, 4, 4), dtype=int)
        h[:, 0, :] = 15
        h[0, 2, :] = 3
        h[1, 2, :] = [3, 2, 3, 2]
        h[2, 0, :] = 1
        h[2, 2, :] = 1
        _, _, ok, prob = direct._mix(direct._planes(h), 0, 1, 2)
        np.testing.assert_array_equal(ok, [True, False, True])
        np.testing.assert_allclose(prob, [1 / 16, 0, 1 / 2])

    def test_direct_fit_and_backoff(self):
        h, y, lik = training()
        with patch("rtm_revive_stream.likelihood", return_value=lik) as compute:
            state = direct.fit(h, y)
            compute.assert_called_once()
        self.assertEqual(tuple(state), direct.KEYS)
        self.assertEqual(list(direct.cost(state).values()), [8, 8, 8, 256, 1008])
        saved = {k: v.copy() for k, v in state.items()}
        pred = direct.infer(state, h[[0, 15]])
        self.assertEqual(tuple(pred), direct.KEYS)
        for name, prior in pred.items():
            self.assertEqual(prior.shape, (2, 8))
            self.assertEqual(prior.dtype, np.float64)
            np.testing.assert_allclose(prior.sum(axis=1), 1)
            self.assertTrue((prior >= 0).all())
            np.testing.assert_array_equal(state[name], saved[name])
        np.testing.assert_array_equal(pred["whole"][:, 4:7], 0)
        self.assertTrue((pred["pooled"] > 0).all())
        for name in ("adaptive", "logistic"):
            self.assertGreater(pred[name][0, 0], pred[name][1, 0])
            self.assertGreater(pred[name][1, 1], pred[name][0, 1])
        # All-equal histories are absent in the training fixture.
        absent = direct.infer(state, np.zeros((1, 4, 4), dtype=int))
        np.testing.assert_allclose(absent["adaptive"], absent["pooled"])

    def test_eval_rows_do_not_share_state(self):
        h, y, lik = training()
        with patch("rtm_revive_stream.likelihood", return_value=lik):
            state = direct.fit(h, y)
        with patch("rtm_revive_stream.likelihood", side_effect=AssertionError):
            batch = direct.infer(state, h[[15, 0, 15]])
            single = direct.infer(state, h[:1])
        for name in direct.KEYS:
            np.testing.assert_allclose(batch[name][1], single[name][0], atol=1e-13)
            np.testing.assert_allclose(batch[name][0], batch[name][2])

    def test_reject_invalid_or_incomplete_records(self):
        h, y, lik = training()
        with self.assertRaises(ValueError):
            direct.infer({}, h[:, :3])
        with self.assertRaises(ValueError):
            direct.fit(h, y[:-1])
        with self.assertRaises(ValueError):
            direct.infer({}, h + 1)
        lik[:, 7] = 0
        with (
            patch("rtm_revive_stream.likelihood", return_value=lik),
            self.assertRaises(ValueError),
        ):
            direct.fit(h, y)
