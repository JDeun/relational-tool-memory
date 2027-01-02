"""R7803. Synthetic threshold, independent sign and noisy observation tests."""

import unittest

import numpy as np
import rtm_repair_memointentcheck_verify as previous
import rtm_repair_memointentnoise_verify as v
from test_repair_memointentcheck_verify import _inputs, _targets


def _oracle(ref, d, m, prior):
    first, second, joint = _targets()

    def orient(votes, target):
        return (
            (votes * target[..., None])
            .reshape(2, 4, 64, 2, 8, 2)
            .mean((1, 4))[:, :, :, None, None, :]
        )

    a = orient(d["vote"][:, :, :, 0, [0, 4]], first)
    b = orient(d["vote"][:, :, :, 1, [0, 4]], second)
    c = orient(ref["vote"][..., [0, 18]], joint)
    accept = np.empty((2, 64, 2, 2, 3, 2, 5, 6), bool)
    groups = np.empty((2, 16, 2, 5, 3, 6, 2, 5))
    nxt = [i + 1 if i % 4 != 3 else i - 3 for i in range(64)]
    size = np.clip(abs(m["margins"][..., :3]), 0.0, 1.0)
    for i, strength in enumerate((1.0, 0.5)):
        for j, reliability in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            test = accept[..., i, j, :]
            test[..., 0] = size * strength <= reliability
            test[..., 1] = True
            test[..., 2] = False
            test[..., 3] = size <= reliability
            test[..., 4] = size * strength <= 0.9 - 0.2 * j + 1e-15
            test[..., 5] = j >= 2
            out = np.zeros((2, 64, 2, 3, 6, 2, 5))
            for q, r in np.ndindex(2, 2):
                x = strength * (1 - 2 * q) * m["vote"][:, :, :, q, :3, None]
                y = strength * (1 - 2 * r) * m["vote"][:, nxt][:, :, :, r, :3, None]
                choose = (1 + prior["order"][:, :, :, q, r, :3, None]) / 2
                for prob, gate, check_left in (
                    (choose, test[:, :, :, q], True),
                    (1 - choose, test[:, nxt][:, :, :, r], False),
                ):
                    u = np.where(gate, reliability, x) if check_left else x
                    w = y if check_left else np.where(gate, reliability, y)
                    p = prob[..., None] / 4
                    u, w = u[..., None], w[..., None]
                    out[..., 0] += p * (0.5 + (u + w) / 4)
                    out[..., 1] += p * (1 + u) * (1 + w) / 4
                    out[..., 2] += p * (0.5 + (a * u + b * w) / 4)
                    out[..., 3] += p * (0.5 + c * u * w / 2)
                    out[..., 4] += p * gate[..., None]
            groups[:, :, i, j] = out.reshape(2, 16, 4, 2, 3, 6, 2, 5).mean((2, 3))
    return {"accept": accept}, {
        "groups": groups,
        "overall": groups.mean(1),
        "summary": groups.mean((1, 2, 3)),
    }


class TestIntentNoiseVerify(unittest.TestCase):
    def test_all_policies_against_conditional_signs(self):
        ref, d, m = _inputs()
        rng = np.random.default_rng(7803)
        for x in ref, d:
            x["vote"][:] = rng.integers(-1, 2, size=x["vote"].shape)
        m["margins"][:] = rng.integers(-17, 18, size=m["margins"].shape) / 13
        m["vote"][:] = np.sign(m["margins"])
        prior = {"order": previous._observed(m)[0]}
        z, y = _oracle(ref, d, m, prior)
        actual = v.verify(ref, d, m, prior, z, y)
        for k in y:
            np.testing.assert_allclose(actual[k], y[k], atol=1e-14, rtol=0)
        _, old = previous.reconstruct(ref, d, m)
        for j in range(5):
            np.testing.assert_array_equal(
                actual["groups"][:, :, :, j, :, 2, :, :4],
                old["groups"][:, :, :2, :3, 0],
            )

    def test_boundary_clipping_and_reversed_reporting(self):
        _, _, m = _inputs()
        m["margins"][0, 0, 0, 0, :3] = [-0.1, 0.6, 4.0]
        accept = v._accept(m["margins"])[0, 0, 0, 0]
        self.assertTrue(accept[0, 0, 0, 0])
        self.assertTrue(accept[1, 1, 1, 0])
        self.assertFalse(accept[1, 1, 1, 3])
        self.assertTrue(accept[1, 0, 0, 4])
        self.assertFalse(accept[1, 0, 4, 4])
        np.testing.assert_array_equal(
            accept[2, 1, :, 0], [False, False, True, True, True]
        )
        np.testing.assert_array_equal(
            accept[2, 1, :, 4], [True, True, True, False, False]
        )
        np.testing.assert_array_equal(accept[2, 0, :, 0], False)
        np.testing.assert_array_equal(
            accept[2, 0, :, 5], [False, False, True, True, True]
        )

    def test_one_noisy_replacement_perfect_old_records(self):
        ref, d, m = _inputs()
        first, second, joint = _targets()
        d["vote"][..., 0, 0] = first
        d["vote"][..., 1, 0] = second
        ref["vote"][..., 0] = joint
        m["vote"][:] = np.array([1, -1])[:, None]
        m["margins"][:] = m["vote"]
        prior = {"order": previous._observed(m)[0]}
        _, y = v.reconstruct(ref, d, m, prior)
        out = y["overall"][0]
        np.testing.assert_array_equal(out[0, 0, 0, 0, 0], [1, 1, 1, 1, 0])
        np.testing.assert_allclose(out[0, 0, 0, 1, 0], [0.775, 0.55, 0.775, 0.55, 1])
        np.testing.assert_allclose(out[1, 3, 0, 0, 0], [0.8, 0.6375, 0.8, 0.675, 1])
        np.testing.assert_allclose(out[1, 3, 0, 3, 0], [0.75, 0.5625, 0.75, 0.625, 0])
        np.testing.assert_allclose(out[1, 3, 0, 4, 0], [0.75, 0.5625, 0.75, 0.625, 0])

    def test_reject_changed_acceptance_and_summary(self):
        ref, d, m = _inputs()
        prior = {"order": previous._observed(m)[0]}
        accept, y = v.reconstruct(ref, d, m, prior)
        z = {"accept": accept}
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, prior, z, dict(y, summary=y["summary"] + 0.001))
        accept[0, 0, 0, 0, 0, 0, 0, 2] = True
        with self.assertRaises(AssertionError):
            v.verify(ref, d, m, prior, z, y)
