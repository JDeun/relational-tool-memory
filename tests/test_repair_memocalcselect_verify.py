"""R7839. Synthetic anchor selection and explicit truth/error enumeration."""

import unittest

import numpy as np
import rtm_repair_memocalcselect_verify as v


def _inputs():
    rng = np.random.default_rng(7839)
    c = rng.integers(0, 5, (64, 2, 4, 3, 2))
    c[rng.random((64, 2, 4)) < 0.3] = 0
    c[::4, 1, 0] = c[::4, 0, 0]
    for h, p in np.ndindex(2, 2):
        section = c[:, p, 2 + (h != p)]
        section[:] = np.minimum(section, np.minimum(c[:, h, 0], c[:, p, 1]))
    c[::4, :, 3] = c[::4, :, 2]
    votes = rng.integers(-1, 2, (2, 64, 2, 4, 9), dtype=np.int8)
    votes[:, ::4, 1, 0] = votes[:, ::4, 0, 0]
    votes[:, ::4, :, 3] = votes[:, ::4, :, 2]
    return (
        {"support": np.stack((c, c[..., ::-1]), 3)},
        {"vote": votes},
        {"accept": rng.random((2, 2, 5, 8))},
    )


def _route(data):
    counts = data["support"][:, :, :, 0].sum(-2)
    out = np.zeros((64, 2, 2, 2, 8), dtype=np.int8)
    for h, p, anchor in np.ndindex(2, 2, 2):
        prior = counts[:, p if anchor else h, anchor]
        joint = counts[:, p, 3 if h != p else 2]
        b, a = prior.sum(-1), joint.sum(-1)
        delta = abs(joint[:, 0] - joint[:, 1]) * np.maximum(1, b) - abs(
            prior[:, 0] - prior[:, 1]
        ) * np.maximum(1, a)
        r = out[:, h, p, anchor]
        r[:] = [anchor, anchor, anchor, 2, 1, 0, anchor, anchor]
        r[delta > 0, 0] = 2
        r[a > 0, 2] = 2
        r[(a > 0) & (a < b), 6] = 2
        r[(a > 0) & (delta >= 0), 7] = 2
    return out


def _oracle(d, z, a):
    routes = _route(d)
    votes = z["vote"]

    def at(drift, q, take):
        total = np.zeros((2, 64, 9, 8))
        for truth, wrong, failed, fresh in np.ndindex(2, 2, 2, 2):
            h, p = truth ^ wrong, truth ^ failed
            mass = 0.5 * (drift if wrong else 1 - drift) * (1 - q if failed else q)
            mass *= take if fresh else 1 - take
            for j, (version, event) in enumerate(((h, 0), (p, 1), (p, 2 + (h != p)))):
                vote = votes[:, :, version, event]
                hit = (vote == 1 - 2 * truth) + 0.5 * (vote == 0)
                total += mass * hit[..., None] * (routes[:, h, p, fresh, None, :] == j)
        return total.reshape(2, 16, 4, 9, 8).mean(2)

    known = np.zeros((2, 16, 3, 3, 9, 8))
    unknown = np.zeros((2, 2, 16, 2, 5, 9, 8))
    for i, j in np.ndindex(3, 3):
        q = (0.6, 0.8, 1.0)[j]
        known[:, :, i, j] = at(i / 4, q, q >= 1 - i / 4)
    for r, i, j in np.ndindex(2, 2, 5):
        unknown[r, :, :, i, j] = at(i / 4, (11 + 2 * j) / 20, a["accept"][r, i, j, 0])
    groups = (known.mean((2, 3)) + unknown.mean((0, 3, 4))) / 2
    return {"route": routes}, {
        "known": known,
        "unknown": unknown,
        "groups": groups,
        "overall": groups.mean(1),
    }


class TestSelect(unittest.TestCase):
    def test_enumeration(self):
        d, z, a = _inputs()
        x, y = _oracle(d, z, a)
        metrics = v.verify(d, z, a, x, y)
        for k in y:
            np.testing.assert_allclose(metrics[k], y[k], atol=1e-14, rtol=0)
        known = metrics["known"]
        np.testing.assert_array_equal(known[:, :, 0, 2, :, 1], known[:, :, 0, 2, :, 4])
        np.testing.assert_array_equal(known[:, :, 0, 1, :, 1], known[:, :, 0, 1, :, 5])

    def test_reduction_with_unchanged_clarity(self):
        d, _, _ = _inputs()
        c = np.zeros_like(d["support"])
        c[1, 0, 0, 0, 0] = [4, 2]
        c[1, 1, 1, 0, 0] = [4, 4]
        c[1, 1, 3, 0, 0] = [2, 1]
        c[:, :, :, 1] = c[:, :, :, 0, :, ::-1]
        r = v._route(c)
        np.testing.assert_array_equal(r[1, 0, 1, 0], [0, 0, 2, 2, 1, 0, 2, 2])
        np.testing.assert_array_equal(r[1, 0, 1, 1], [2, 1, 2, 2, 1, 0, 2, 2])
        np.testing.assert_array_equal(r[1, 1, 1, 1], [1, 1, 1, 2, 1, 0, 1, 1])
        self.assertGreater(v._clarity((2**60, 1)), v._clarity((2**59, 1)))

    def test_disabled_anchors(self):
        d, z, a = _inputs()
        a["accept"][0, ..., 0] = 0
        a["accept"][1, ..., 0] = 1
        _, y = v.reconstruct(d, z, a)
        np.testing.assert_allclose(y["unknown"][0, ..., 1], y["unknown"][0, ..., 5])
        np.testing.assert_allclose(y["unknown"][1, ..., 1], y["unknown"][1, ..., 4])
        z["vote"][:] = 0
        _, y = v.reconstruct(d, z, a)
        np.testing.assert_array_equal(y["overall"], 0.5)

    def test_corruption(self):
        d, z, a = _inputs()
        x, y = _oracle(d, z, a)
        with self.assertRaises(AssertionError):
            v.verify(d, z, a, x, dict(y, known=y["known"] + 0.05))
        x["route"][4, 0, 0, 1, 3] = 0
        with self.assertRaises(AssertionError):
            v.verify(d, z, a, x, y)
        a["accept"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            v.reconstruct(d, z, a)
