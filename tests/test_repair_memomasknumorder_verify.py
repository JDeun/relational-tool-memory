"""Synthetic R7908 actions and direct replay in each possible source order."""

import unittest

import numpy as np
import rtm_repair_memomasknumorder_verify as verifier
import test_repair_memopreciseaudit_verify as prior


def _example():
    x = prior._policy()
    action = np.zeros((5, 4, 7, 3, 2))
    action[:, :, :6] = x["action"]
    for i, (a, b) in enumerate(x["rates"]):
        joint = np.outer(prior._law(a), prior._law(b))
        swap = np.triu(joint, 1).sum() + np.trace(joint) / 2
        action[i, :, 6, 0] = [1 - swap, swap]
    x["action"] = action
    rng = np.random.default_rng(7908)
    v = rng.integers(-1, 2, (2, 64, 2, 2, 2, 19), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)
    v[..., 3] = 1 - 2 * np.arange(2)[:, None]
    v[..., 18] = 0
    g = np.zeros((2, 16, 5, 4, 19, 7))
    a, b = x["rates"].T[:, :, None]
    c = x["error"]
    for j, t, h, k, w in np.ndindex(2, 2, 2, 2, 2):
        mass = (
            0.25
            * (a if h != t else 1 - a)
            * (b if k != t else 1 - b)
            * (c if w != t else 1 - c)
        )
        for slot, obs in enumerate(((h, k), (w, k), (h, w))):
            for flip in range(2):
                left, right = obs[::-1] if flip else obs
                vote = v[:, :, j ^ flip, left, right]
                hit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
                value = hit.reshape(2, 16, 4, 19).mean(2)
                prob = mass[..., None] * action[..., slot, flip]
                g += value[:, :, None, None, :, None] * prob[:, :, None, :]
    return {"vote": v}, x, {"groups": g, "summary": g.mean((1, 2, 3))}


class TestMaskNumOrder(unittest.TestCase):
    def test_replay(self):
        z, x, y = _example()
        result = verifier.verify(z, x, y)
        g = result["groups"]
        np.testing.assert_allclose(g[..., 18, :], 0.5)
        # Neither the order-only action nor its scores use the third source.
        np.testing.assert_allclose(np.ptp(g[..., 6], axis=3), 0, atol=1e-12)
        np.testing.assert_allclose(g[:, :, 4, :, :, 6], g[:, :, 4, :, :, 2])
        np.testing.assert_allclose(x["action"][4, :, 6, 0], 0.5)
        self.assertGreater(g[0, 0, 3, 1, 0, 6], g[0, 0, 3, 1, 0, 2])
        self.assertLess(g[0, 0, 3, 1, 3, 6], g[0, 0, 3, 1, 3, 2])

    def test_six_policies(self):
        z, x, y = _example()
        # Keep the new seventh action and remove the first. Recomputing
        # from only the number of actions would give the wrong scores.
        six = {**x, "action": x["action"][:, :, 1:]}
        result = verifier._scores(z, six)
        for k in y:
            np.testing.assert_allclose(result[k], y[k][..., 1:], atol=1e-12, rtol=0)

    def test_corruption(self):
        z, x, y = _example()
        corrupted = x["action"].copy()
        corrupted[1, 2, 6, 0] = [1, 0]
        with self.assertRaisesRegex(AssertionError, "action"):
            verifier.verify(z, {**x, "action": corrupted}, y)
        y["groups"][1, 15, 2, 3, 18, 6] += 0.01
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(z, x, y)
