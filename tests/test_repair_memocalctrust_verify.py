"""R7830. Compare conditional integer rewards with explicit error branches."""

import unittest

import numpy as np
import rtm_repair_memocalctrust_verify as v


def _inputs():
    rng = np.random.default_rng(7830)
    count = rng.integers(0, 5, (64, 2, 4, 3, 2))
    count[rng.random((64, 2, 4)) < 0.5] = 0
    count[::4, :, 3] = count[::4, :, 2]
    votes = rng.integers(-1, 2, (2, 64, 2, 4, 9), dtype=np.int8)
    votes[:, ::4, 1, 0] = votes[:, ::4, 0, 0]
    votes[:, ::4, :, 3] = votes[:, ::4, :, 2]
    return {"support": np.stack((count, count[..., ::-1]), axis=3)}, {"vote": votes}


def _oracle(d, z):
    route = np.zeros((64, 2, 2, 3, 3, 7), dtype=np.int8)
    rewards = np.zeros((2, 64, 3, 3, 9, 7))
    for i, change in enumerate((0, 0.25, 0.5)):
        for j, quality in enumerate((0.6, 0.8, 1.0)):
            best = int(quality >= 1 - change)
            worst = int(quality <= 1 - change)
            for actual, wrong, failed in np.ndindex(2, 2, 2):
                mass = (
                    (change if wrong else 1 - change)
                    * (1 - quality if failed else quality)
                    / 2
                )
                h, p = actual ^ wrong, actual ^ failed
                both = 3 if wrong ^ failed else 2
                common = d["support"][:, p, both, 0].sum((1, 2)) > 0
                chosen = route[:, h, p, i, j]
                chosen[:] = [best, 2, 0, 1, best, 1, worst]
                chosen[common] = [2, 2, 0, 1, best, 2, 2]
                for idx, (version, history) in enumerate(((h, 0), (p, 1), (p, both))):
                    vote = z["vote"][:, :, version, history]
                    score = (vote == (1 - 2 * actual)) + 0.5 * (vote == 0)
                    rewards[:, :, i, j] += (
                        mass * score[..., None] * (chosen[:, None, :] == idx)
                    )
    overall = rewards.mean(1)
    return {"route": route}, {
        "groups": np.stack([rewards[:, j : j + 4].mean(1) for j in range(0, 64, 4)], 1),
        "overall": overall,
        "summary": overall.mean((1, 2)),
    }


class TestConditionalTrust(unittest.TestCase):
    def test_enumeration(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        result = v.verify(d, z, x, y)
        for k in y:
            np.testing.assert_allclose(result[k], y[k], atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            result["overall"][:, 2, :, :, 2], 0.5, atol=0, rtol=0
        )

    def test_ties_recent_and_common(self):
        d, z = _inputs()
        z["vote"][:] = 0
        d["support"][:] = 0
        x, y = _oracle(d, z)
        np.testing.assert_array_equal(v.verify(d, z, x, y)["groups"], 0.5)
        np.testing.assert_array_equal(x["route"][0, 0, 1, 0, 2], [1, 2, 0, 1, 1, 1, 1])
        d["support"][1, 0, 3, 0, 2, 1] = 1
        d["support"][1, 0, 3, 1, 2, 0] = 1
        routes = v._route(d["support"])
        np.testing.assert_array_equal(routes[1, 1, 0, 0, 0], [2, 2, 0, 1, 0, 2, 2])
        np.testing.assert_array_equal(routes[1, 0, 1, 0, 0], [0, 2, 0, 1, 0, 1, 1])

    def test_control_probabilities(self):
        d, z = _inputs()
        z["vote"][:] = np.array([1, -1])[:, None, None]
        z["vote"][:, ::4, :, 0] = 0
        x, y = _oracle(d, z)
        overall = v.verify(d, z, x, y)["overall"]
        np.testing.assert_allclose(overall[0, :, 0, 0, 2], [7 / 8, 11 / 16, 0.5])
        np.testing.assert_allclose(overall[1, 1, :, 0, 3], [0.6, 0.8, 1.0])

    def test_reject_corruption(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, dict(y, summary=y["summary"] + 0.01))
        x["route"][3, 1, 0, 0, 2, 4] = 0
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, y)
        d["support"][0, 0, 0, 0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            v._route(d["support"])
