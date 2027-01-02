import unittest

import numpy as np
from rtm_repair_memodaycausefact_policy import cross
from rtm_repair_memodaycausefact_score import count, effects
from rtm_repair_memodaycausefact_verify import verify


class Crossed(unittest.TestCase):
    def test_joins(self):
        rng = np.random.default_rng(9637)
        n = 6
        shape = (n, 2, 2, 4, 32)
        scores = rng.normal(size=(2, 2, 24, 3, 3, 16, 16)).astype(np.float32)
        labels = rng.integers(2, size=(16, 16, 2)).astype(bool)
        old = rng.choice([-1, 1], size=(n, 32))
        truth = rng.choice([-1, 1], size=(n, 2, 32))
        site = np.broadcast_to([0, 1, 2, 3, 4, 2, 3, 4], (n, 2, 2, 4, 5, 8))
        reply = np.broadcast_to([1, -1, 1, -1, -1, 1, 1, -1], site.shape)
        bank = {"old": old, "truth": truth, "site": site, "reply": reply}
        ticks = np.tile(
            rng.integers(3, size=(n, 2, 2, 2, 32), dtype=np.uint8), (1, 1, 1, 2, 1)
        )
        prior = np.broadcast_to(1 + old[:, None, None, None], shape).astype(np.uint8)
        cause = np.broadcast_to(ticks[..., :1], shape)
        mask = site[..., 4, :, None] == np.arange(32)
        k = mask.sum(-2)
        groups = k * (k + 1) // 2 + (
            mask & (reply[..., 4, :, None] != old[:, None, None, None, None, :])
        ).sum(-2)
        policy = {"ticks": ticks, "prior": prior, "cause": cause}
        out = count(scores, cross(ticks, prior, cause), groups, truth, labels)
        out["mean"] = out["context"].sum(-1).mean(-1)
        out["effect"], out["ci"] = effects(out["context"])
        verify(scores, bank, policy, labels, out)
        out["switch"].flat[0] += 1
        with self.assertRaises(AssertionError):
            verify(scores, bank, policy, labels, out)
