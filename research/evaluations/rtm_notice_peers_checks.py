"""No self confirmation, no repeated prefix and no lookahead for shared reliability."""

import unittest

import numpy as np
import rtm_notice_peers as peers


class PeerChecks(unittest.TestCase):
    def test_no_self_confirmation(self):
        rng = np.random.default_rng(80002)
        early = rng.random((16, 8, 4, 8))
        final = rng.random((16, 8, 4))
        base = peers.beliefs(early, final)
        early[:, :, 1] = 1 - early[:, :, 1]
        revised = peers.beliefs(early, final)
        for key in base:
            np.testing.assert_array_equal(base[key][:, :, 1], revised[key][:, :, 1])
        np.testing.assert_array_equal(base["history"], revised["history"])
        self.assertTrue(np.any(base["both"][:, :, 2] != revised["both"][:, :, 2]))

    def test_no_double_counting(self):
        final = np.random.default_rng(80003).random((4, 8, 4))
        early = np.repeat(final[..., None], 8, axis=3)
        pred = peers.beliefs(early, final)
        for x in pred.values():
            np.testing.assert_allclose(x, np.repeat(x[..., :1], 8, axis=-1), rtol=0, atol=1e-12)
        final[:, 4:] = 0
        changed = peers.beliefs(early, final)
        for k in pred:
            np.testing.assert_array_equal(pred[k][:, :5], changed[k][:, :5])

    def test_agreement(self):
        rng = np.random.default_rng(80202)
        early = rng.random((8, 8, 4, 8))
        final = rng.random((8, 8, 4))
        row = peers.beliefs(early, final, tempered=True, conditional=True)
        mask = peers.agree(row["history"], row["peers"])
        np.testing.assert_array_equal(row["both"], np.where(mask, row["half"], row["quarter"]))
        self.assertFalse(mask[:, 0].any())
        self.assertTrue(mask[:, 1:].any())
        self.assertFalse(peers.agree(0.5 + 1e-13, 0.8))
        self.assertFalse(peers.agree(0.8, 0.2))
        self.assertTrue(peers.agree(0.1, 0.3))
        self.assertTrue(peers.agree(0.7, 0.6))
        reference = peers.beliefs(early, final, tempered=True)
        np.testing.assert_array_equal(row["quarter"], reference["both"])
        np.testing.assert_array_equal(row["full"], reference["full"])

    def test_history_uninformative(self):
        rng = np.random.default_rng(80004)
        early = rng.random((16, 8, 4, 8))
        final = np.full(early.shape[:-1], 0.5)
        pred = peers.beliefs(early, final)
        np.testing.assert_allclose(pred["both"], pred["peers"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(pred["history"], 0.5, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
