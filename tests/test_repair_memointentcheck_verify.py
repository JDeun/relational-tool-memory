"""R7797. Synthetic allocation tests with independent signed-moment arithmetic."""

import unittest

import numpy as np
import rtm_repair_memointentcheck_verify as v


def _inputs():
    ref = {"vote": np.zeros((2, 4, 1024, 37), np.int8)}
    d = {"vote": np.zeros((2, 4, 1024, 2, 8), np.int8)}
    m = {
        "vote": np.zeros((2, 64, 2, 2, 6), np.int8),
        "margins": np.zeros((2, 64, 2, 2, 6)),
    }
    return ref, d, m


def _targets():
    first = np.outer([1, 1, -1, -1], np.tile([1, 1, 1, 1, -1, -1, -1, -1], 128))
    second = np.outer([1, -1, 1, -1], np.tile([1, 1, -1, -1], 256))
    joint = first * second * np.tile([1, -1], 512)
    return first, second, joint


def _oracle(ref, d, m):
    first, second, joint = _targets()

    def orient(x, t):
        return (x * t[..., None]).reshape(2, 4, 64, 2, 8, 2).mean((1, 4))

    a = orient(d["vote"][:, :, :, 0, [0, 4]], first)
    b = orient(d["vote"][:, :, :, 1, [0, 4]], second)
    c = orient(ref["vote"][..., [0, 18]], joint)
    out = np.zeros((2, 64, 2, 3, 6, 5, 2, 4))
    priorities = np.empty((2, 64, 2, 2, 2, 6), np.int8)
    nxt = [i + 1 if i % 4 != 3 else i - 3 for i in range(64)]
    for q, r in np.ndindex(2, 2):
        left = abs(m["margins"][:, :, :, q])
        right = abs(m["margins"][:, nxt][:, :, :, r])
        order = np.sign(right - left)
        priorities[:, :, :, q, r] = order
        for j, drift in enumerate((1.0, 0.5, 0.0)):
            x = m["vote"][:, :, :, q] * (1 - 2 * q) * drift
            y = m["vote"][:, nxt][:, :, :, r] * (1 - 2 * r) * drift

            def points(u, w):
                result = np.empty((2, 64, 2, 6, 2, 4))
                u, w = np.asarray(u)[..., None], np.asarray(w)[..., None]
                result[..., 0] = 0.5 + (u + w) / 4
                result[..., 1] = (1 + u) * (1 + w) / 4
                result[..., 2] = 0.5 + (a[:, :, :, None] * u + b[:, :, :, None] * w) / 4
                result[..., 3] = 0.5 + c[:, :, :, None] * u * w / 2
                return result

            lcheck = points(1, y)
            rcheck = points(x, 1)
            random = (lcheck + rcheck) / 2
            small = np.where(
                order[..., None, None] > 0,
                lcheck,
                np.where(order[..., None, None] < 0, rcheck, random),
            )
            big = lcheck + rcheck - small
            out[:, :, :, j] += (
                np.stack((points(x, y), random, small, big, points(1, 1)), axis=4) / 4
            )
    groups = out.reshape(2, 16, 4, 2, 3, 6, 5, 2, 4).mean((2, 3))
    return {"order": priorities}, {"groups": groups, "overall": groups.mean(1)}


class TestIntentCheckVerify(unittest.TestCase):
    def test_signed_reference_all_backends_and_languages(self):
        ref, d, m = _inputs()
        rng = np.random.default_rng(7797)
        for panel in (ref, d):
            panel["vote"][:] = rng.integers(-1, 2, size=panel["vote"].shape)
        m["margins"][:] = rng.integers(-3, 4, size=m["margins"].shape)
        m["vote"][:] = np.sign(m["margins"])
        z, y = _oracle(ref, d, m)
        result = v.verify(ref, d, m, z, y)
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])

    def test_perfect_and_reversed_outputs(self):
        ref, d, m = _inputs()
        first, second, joint = _targets()
        for own, combined, mult in ((0, 0, 1), (4, 18, -1)):
            d["vote"][:, :, :, 0, own] = first * mult
            d["vote"][:, :, :, 1, own] = second * mult
            ref["vote"][..., combined] = joint * mult
        m["vote"][:] = np.array([1, -1])[:, None]
        m["margins"][:] = m["vote"]
        order, y = v.reconstruct(ref, d, m)
        np.testing.assert_array_equal(order, 0)
        overall = y["overall"]
        np.testing.assert_array_equal(overall[0, 0, 0, 0, 0], [1, 1, 1, 1])
        np.testing.assert_array_equal(
            overall[0, 1, 0, 0, 0], [0.75, 0.5625, 0.75, 0.625]
        )
        np.testing.assert_array_equal(
            overall[0, 1, 0, 1, 1], [0.875, 0.75, 0.125, 0.25]
        )
        np.testing.assert_array_equal(overall[:, 2, :, 1:4, :, 0], 0.75)
        np.testing.assert_array_equal(overall[:, 2, :, 1:4, :, 3], 0.5)
        np.testing.assert_array_equal(overall[:, :, 0, 4, 1, 2:], 0.0)

    def test_tied_intent_and_family_wrap(self):
        ref, d, m = _inputs()
        _, y = v.reconstruct(ref, d, m)
        np.testing.assert_array_equal(
            y["overall"][0, 0, 0, 0, 0], [0.5, 0.25, 0.5, 0.5]
        )
        np.testing.assert_array_equal(
            y["overall"][0, 0, 0, 2, 0], [0.75, 0.5, 0.5, 0.5]
        )
        m["margins"][0, 3, 0, 1, 0] = 1.0
        m["margins"][0, 0, 0, 0, 0] = np.nextafter(1.0, 2.0)
        m["margins"][0, 4, 0, 0, 0] = 0.5
        order, _ = v.reconstruct(ref, d, m)
        np.testing.assert_array_equal(order[0, 3, 0, 1, :, 0], [1, -1])
        np.testing.assert_array_equal(order[0, 3, 1], 0)

    def test_invalid_scores_or_layout(self):
        ref, d, m = _inputs()
        order, y = v.reconstruct(ref, d, m)
        z = {"order": order}
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, z, dict(y, overall=y["overall"] + 0.01))
        order[0, 3, 0, 1, 1, 3] = -1
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, z, y)
        with self.assertRaises(ValueError):
            v.reconstruct(ref, {"vote": d["vote"][..., 1:]}, m)
        m["margins"][0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            v.reconstruct(ref, d, m)
