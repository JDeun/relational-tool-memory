"""R7854. Check the posterior and score all report-error branches explicitly."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memopickrisk_verify as v


def _inputs():
    rng = np.random.default_rng(7854)
    counts = rng.integers(0, 5, (64, 2, 2, 2, 3, 3, 2))
    counts[:6] = 0
    counts[1, ..., 0, 0, :] = [1, 0]
    counts[2, ..., 1, 0, :] = [0, 1]
    counts[3, ..., 0, 0, :] = [1, 0]
    counts[3, ..., 1, 0, :] = [0, 1]
    support = np.stack((counts, counts[..., ::-1]), axis=4)
    vote = rng.integers(-1, 2, (2, 64, 2, 2, 2, 11), dtype=np.int8)
    return {"support": support}, {"vote": vote}


def _law(n, q):
    return np.array([comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(n + 1)])


def _mix():
    q = np.linspace(0.5, 1, 21)
    old, new = _law(8, q), _law(4, q)
    shared = old[:, None] * new[None]
    change = old.mean(-1)[:, None, None] * new[None]
    weight = shared + change
    return (weight * q).sum(-1) / weight.sum(-1)


def _oracle(d, z):
    a, b = np.moveaxis(d["support"][..., 0, :2, :, :].sum(-2), -1, 0)
    s = abs(a - b) / np.maximum(a + b, 1)
    direct = np.sign(a - b)
    old = 1 - np.minimum(0.5, (1 + np.arange(13)) / 14)
    est = _mix()
    u, w = s.reshape(-1, 2).T
    pick = (2 * old - 1) * u[:, None, None, None] > (2 * est[:, :, None] - 1) * w[
        :, None, None, None
    ] + 1e-12
    no_strength = old > est[:, :, None] + 5e-13
    rates = np.empty((2, 64, 2, 2, 2, 2, 5, 4))
    out = np.zeros((2, 2, 64, 2, 5, 9))
    for regime, i, j in np.ndindex(2, 2, 5):
        q = (11 + 2 * j) / 20
        drift = i / 4
        weight = (
            _law(8, 1.5 - q if regime else q)[:, None, None]
            * _law(4, q)[None, :, None]
            * _law(12, drift)
        )
        rate = rates[regime, :, :, :, :, i, j]
        rate[..., 0] = (pick.reshape(-1, 585) @ weight.ravel()).reshape(64, 2, 2, 2)
        rate[..., 1] = (no_strength * weight).sum()
        rate[..., 2] = (0.5 * u > 0.8 * w + 1e-12).reshape(64, 2, 2, 2)
        rate[..., 3] = ((1 - 2 * drift) * u > (2 * q - 1) * w + 1e-12).reshape(
            64, 2, 2, 2
        )
        for k, truth, past_wrong, recent_wrong in np.ndindex(2, 2, 2, 2):
            h, t = truth ^ past_wrong, truth ^ recent_wrong
            mass = (
                0.25
                * (drift if past_wrong else 1 - drift)
                * (1 - q if recent_wrong else q)
            )
            use = rate[:, k, h, t]

            def reward(vote, truth=truth):
                return (vote == 1 - 2 * truth) + 0.5 * (vote == 0)

            main, first, last = [reward(z["vote"][:, :, k, h, t, m]) for m in (0, 5, 6)]
            d0, d1 = reward(direct[:, k, h, t]).T
            term = out[regime, :, :, i, j]
            term[..., :4] += mass * (
                use * first[..., None] + (1 - use) * main[..., None]
            )
            term[..., 4:7] += mass * np.stack((main, first, last), axis=-1)
            term[..., 7] += mass * (first * use[:, 0] + last * (1 - use[:, 0]))
            term[..., 8] += mass * (d0 * use[:, 0] + d1 * (1 - use[:, 0]))
    return {"strength": s, "older": rates}, {
        "groups": out.reshape(2, 2, 16, 4, 2, 5, 9).mean(3),
        "summary": out.mean((2, 3, 4)),
    }


class TestGateRisk(unittest.TestCase):
    def test_branches(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        result = v.verify(d, z, x, y)
        np.testing.assert_allclose(result["groups"], y["groups"], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(
            result["summary"][:, 0, 8], result["summary"][:, 1, 8]
        )
        np.testing.assert_allclose(
            result["groups"][0, ..., 2:7],
            result["groups"][1, ..., 2:7],
            rtol=0,
            atol=1e-14,
        )

    def test_missing_support_and_strict_ties(self):
        d, _ = _inputs()
        strength, _ = v._evidence(d)
        older = v._override(strength)
        np.testing.assert_array_equal(older[:, 0, ..., 0], 0)
        np.testing.assert_array_equal(older[:, 2, ..., 0], 0)
        np.testing.assert_allclose(older[:, 1, :, :, :, 0, :, 0], 1.0)
        np.testing.assert_array_equal(older[:, 3, ..., 1, 2, 3], 0)
        np.testing.assert_array_equal(older[:, 3, ..., 1, 1, 3], 1)
        np.testing.assert_array_equal(older[:, 3, ..., 2], 0)

    def test_tied_votes(self):
        d, z = _inputs()
        z["vote"].fill(0)
        d["support"].fill(0)
        x, y = _oracle(d, z)
        result = v.verify(d, z, x, y)
        np.testing.assert_array_equal(result["groups"], 0.5)

    def test_tampered_inputs(self):
        d, z = _inputs()
        x, y = _oracle(d, z)
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, dict(y, summary=y["summary"] + 0.001))
        x["older"][0, 0, 0, 0, 0, 0, 0, 0] += 0.0001
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, y)
        d["support"][0, 0, 0, 0, 0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            v._evidence(d)
