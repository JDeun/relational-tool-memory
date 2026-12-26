"""Synthetic controls for record changes and conditional effects in R7959."""

import unittest

import numpy as np
import rtm_repair_memoseparateeffect_verify as v


def _example():
    # Only the first record of the first 32 tools has a collision.
    runs = np.zeros((64, 3, 3), int)
    runs[:, :, 2] = 1
    runs[:32, 0, 2] = 0
    eligible = np.ones((64, 2, 2), bool)
    eligible[:32, 0, 0] = False
    eligible[:32, 1, 1] = False
    d = {"runs": runs}
    votes = np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8)
    for h in range(2):
        # All votes depend on the first slot only. Correcting that slot
        # always gains a point for model 0, and costs half for model 1.
        votes[0, :, :, :, h, :, 0] = ((1 - 2 * h) * eligible[:, :, 0])[:, :, None]
        votes[1, :, :, :, h, :, 0] = (h * eligible[:, :, 0])[:, :, None]
    first = eligible[:, :, 0].astype(float)
    second = eligible[:, :, 1].astype(float)
    # Respectively choose first, random, second, a colliding record when
    # possible, and an identifying record when possible.
    select = np.stack(
        (
            np.ones_like(first),
            np.full_like(first, 0.5),
            np.zeros_like(first),
            (0.5 + 0.5 * (second - first)),
            (0.5 + 0.5 * (first - second)),
        ),
        -1,
    )
    tickets = np.broadcast_to(
        (2 * select).astype(np.int8)[None, None, :, :, None, None, :],
        (2, 169, 64, 2, 2, 2, 5),
    )
    i, j = np.indices((13, 13)).reshape(2, -1)
    a = {
        "choice": tickets,
        "profile": np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1)),
        "rates": np.array(
            [[0.25, 0.1], [0.1, 0.25], [0.45, 0.05], [0.05, 0.45], [0.2, 0.2]]
        ),
    }
    # The average source error rate is .21 in both positions. Selection
    # here is fixed per tool/order and independent of audits and versions.
    changed = 0.21 * (select * first[..., None] + (1 - select) * second[..., None])
    useful = 0.21 * select * first[..., None]
    stats = np.zeros((2, 3, 5, 4))
    for g, part in enumerate((slice(None), slice(32), slice(32, None))):
        stats[:, g, :, 0] = changed[part].mean((0, 1))
        stats[0, g, :, 1] = useful[part].mean((0, 1))
        stats[1, g, :, 2] = 0.5 * useful[part].mean((0, 1))
    c, g, l, _ = np.moveaxis(stats, -1, 0)
    effect = np.divide(g - l, c, out=np.zeros_like(c), where=c > 0)
    stats[..., 3] = effect
    opportunity = (c[..., 0] - c[..., 1]) * (effect[..., 0] + effect[..., 1]) / 2
    quality = (effect[..., 0] - effect[..., 1]) * (c[..., 0] + c[..., 1]) / 2
    return (
        d,
        {"vote": votes},
        a,
        {"eligible": eligible},
        {"stats": stats, "terms": np.stack((opportunity, quality), axis=-1)},
    )


class Effect(unittest.TestCase):
    def test_half_credit_and_zero_denominator(self):
        d, z, a, x, y = _example()
        result = v.verify(d, z, a, x, y)
        stats = result["stats"]
        np.testing.assert_allclose(stats[:, 1, 3], 0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(stats[:, 2, 0, 3], [1, -0.5])
        np.testing.assert_allclose(stats[:, 0, :, :3], stats[:, 1:, :, :3].mean(1))
        np.testing.assert_allclose(
            result["terms"].sum(-1),
            np.array([[0.07875, 0.0525, 0.105], [-0.039375, -0.02625, -0.0525]]),
            rtol=0,
            atol=1e-13,
        )

    def test_nonzero_opportunity(self):
        d, z, a, x, _ = _example()
        # Direct all calls to an identifying slot when one exists.
        tickets = a["choice"].copy()
        tickets[..., 0] = tickets[..., 4]
        rows = v._totals(d, z, {**a, "choice": tickets}, x["eligible"])
        result = v._decompose(rows, x["eligible"])
        terms = result["terms"]
        self.assertGreater(terms[0, 1, 0], 0)
        self.assertLess(terms[1, 1, 0], 0)
        np.testing.assert_allclose(terms[:, 1, 1], 0, atol=1e-12)

    def test_audit_conditioning(self):
        d, z, a, x, _ = _example()
        # Select old only when its audit record is perfect. The expected
        # gain is weighted by the old error rate times its chance of
        # twelve successive correct audit responses, not a product of means.
        tickets = a["choice"].copy()
        tickets[..., 0] = 0
        tickets[:, :13, ..., 0] = 2
        rows = v._totals(d, z, {**a, "choice": tickets}, x["eligible"])
        s = v._decompose(rows, x["eligible"])["stats"]
        e = a["rates"][:, 0]
        gain = np.mean(e * (1 - e) ** 12)
        np.testing.assert_allclose(
            s[0, :, 0, 1], gain * np.array([0.75, 0.5, 1]), rtol=0, atol=1e-13
        )

    def test_collision_and_corruption(self):
        d, z, a, x, y = _example()
        with self.assertRaisesRegex(AssertionError, "eligible"):
            v.verify(d, z, a, {"eligible": ~x["eligible"]}, y)
        with self.assertRaisesRegex(AssertionError, "terms"):
            v.verify(d, z, a, x, {**y, "terms": y["terms"] + 0.002})
        z["vote"][0, 0, 0, 0, 0, 0, 0] = 1
        with self.assertRaisesRegex(AssertionError, "collision vote"):
            v.verify(d, z, a, x, y)
