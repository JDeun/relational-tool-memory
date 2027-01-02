"""R7800. Independent signed moments, display ties and peer invariance."""

import unittest

import numpy as np
import rtm_repair_memointentcheck_verify as prior_verify
import rtm_repair_memointentvalue_verify as v
from test_repair_memointentcheck_verify import _inputs, _targets


def _setup():
    ref, d, m = _inputs()
    rng = np.random.default_rng(7800)
    ref["vote"][:] = rng.integers(-1, 2, size=ref["vote"].shape)
    side = d["vote"]
    for w in range(4):
        if w % 2 == 0:
            side[:, w : w + 2, :, 0] = rng.integers(-1, 2, size=(2, 1, 1024, 8))
        if w < 2:
            side[:, w::2, :, 1] = rng.integers(-1, 2, size=(2, 1, 1024, 8))
    m["margins"][:] = rng.integers(-6, 7, size=m["margins"].shape)
    m["vote"][:] = np.sign(m["margins"])
    return ref, d, m


def _oracle(ref, d, m):
    first, second, joint = _targets()
    side = d["vote"]
    aa, bb, cc = [np.empty((2, 64, 2, 8, 1, 1, 2)) for _ in range(3)]
    impact = np.empty_like(aa)
    for b, (col, combined) in enumerate(((0, 0), (4, 18))):
        a = side[:, :, :, 0, col]
        h = side[:, :, :, 1, col]
        c = ref["vote"][:, :, :, combined]
        for scores, votes, target in ((aa, a, first), (bb, h, second), (cc, c, joint)):
            scores[..., 0, 0, b] = (votes * target).mean(1).reshape(2, 64, 2, 8)
        impact[..., 0, 0, b] = (
            (a[:, 1] != a[:, 3]).astype(float) - (h[:, 2] != h[:, 3])
        ).reshape(2, 64, 2, 8)

    prior = np.empty((2, 64, 2, 2, 2, 6), np.int8)
    order = np.empty((2, 64, 2, 2, 2, 8, 3, 3, 2), np.int8)
    result = np.zeros((2, 64, 3, 3, 3, 2, 4))
    nxt = np.array([k + 1 if k % 4 != 3 else k - 3 for k in range(64)])
    for q, r in np.ndindex(2, 2):
        x = abs(m["margins"][:, :, :, q])
        y = abs(m["margins"][:, nxt][:, :, :, r])
        prior[:, :, :, q, r] = np.sign(y - x)
        small = np.sign(y - x)[:, :, :, None, :3, None, None]
        choice = order[:, :, :, q, r]
        choice[..., 0:1, :] = small
        choice[..., 1:2, :] = impact
        choice[..., 2:3, :] = np.where(impact, impact, small)
        p = 0.5 + 0.5 * choice
        for i, weight in enumerate((1.0, 0.5, 0.0)):
            l = (1 - 2 * q) * weight * m["vote"][:, :, :, q, None, :3, None, None]
            right = (
                (1 - 2 * r)
                * weight
                * m["vote"][:, nxt][:, :, :, r, None, :3, None, None]
            )
            a = p + (1 - p) * l
            b = 1 - p + p * right
            pair = p * right + (1 - p) * l
            aligned = np.stack(
                (
                    0.5 + (a + b) / 4,
                    (1 + pair) / 2,
                    0.5 + (a * aa + b * bb) / 4,
                    0.5 + cc * pair / 2,
                ),
                axis=-1,
            )
            result[:, :, i] += aligned.mean((2, 3)) / 4
    groups = result.reshape(2, 16, 4, 3, 3, 3, 2, 4).mean(2)
    return (
        {"order": prior},
        {"order": order},
        {"groups": groups, "overall": groups.mean(1)},
    )


class TestIntentValueVerify(unittest.TestCase):
    def test_signed_oracle_and_prior_policy(self):
        ref, d, m = _setup()
        prior, z, y = _oracle(ref, d, m)
        result = v.verify(ref, d, m, prior, z, y)
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])
        _, previous = prior_verify.reconstruct(ref, d, m)
        np.testing.assert_array_equal(
            result["groups"][:, :, :, :, 0], previous["groups"][:, :, :, :3, 2]
        )

    def test_display_specific_tie_transition_and_reverse_backend(self):
        ref, d, m = _inputs()
        m["margins"][0, 0, 0, 0, 0] = 2.0
        m["margins"][0, 1, 0, 0, 0] = 1.0
        m["vote"][:] = np.sign(m["margins"])
        d["vote"][0, :2, 0, 0, 0] = 1
        d["vote"][0, ::2, 0, 1, 4] = -1
        d["vote"][0, ::2, 1, 1, 0] = 1
        d["vote"][0, :2, 1, 0, 0] = -1
        prior = {"order": prior_verify._observed(m)[0]}
        order, y = v.reconstruct(ref, d, m, prior)
        np.testing.assert_array_equal(
            order[0, 0, 0, 0, 0, 0, 0], [[-1, -1], [1, -1], [1, -1]]
        )
        np.testing.assert_array_equal(order[0, 0, 0, 0, 0, 1, 0, :, 0], [-1, 0, -1])
        np.testing.assert_array_equal(order[0, 0, 0, 0, 0, 2, 0, :, 0], [-1, 0, -1])
        np.testing.assert_array_equal(y["groups"][:, :, 2, ..., 0], 0.75)
        np.testing.assert_array_equal(y["groups"][:, :, 2, ..., 1], 0.5)
        np.testing.assert_array_equal(y["groups"][:, :, 2, ..., 3], 0.5)

    def test_reject_peer_dependence_and_bad_orders(self):
        ref, d, m = _inputs()
        prior = {"order": prior_verify._observed(m)[0]}
        order, y = v.reconstruct(ref, d, m, prior)
        z = {"order": order}
        d["vote"][0, 1, 1, 0, 4] = 1
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, prior, z, y)
        d["vote"][0, 1, 1, 0, 4] = 0
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, prior, z, dict(y, groups=y["groups"] + 0.01))
        order[0, 0, 0, 0, 0, 0, 0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, prior, z, y)
        prior["order"][0, 0, 0, 0, 0, 1] = 1
        with self.assertRaises(AssertionError):
            v.reconstruct(ref, d, m, prior)
