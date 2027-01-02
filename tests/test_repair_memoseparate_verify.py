"""Synthetic paired predictions, profile mixtures and individual slot removals."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memoseparate_verify as v
import test_repair_memoparallel_verify as fixture


def _score(votes, mix):
    # Enumerate two truths, two observed versions and both time orders.
    result = np.zeros((2, 64, 5, 17))
    for r, (e, f) in enumerate(fixture.RATES):
        for t, h, b, order in np.ndindex(2, 2, 2, 2):
            p = (e if h != t else 1 - e) * (f if b != t else 1 - f) / 4
            for profile in range(3):
                vote = votes[:, profile, :, order, h, b]
                credit = (vote == 1 - 2 * t) + (vote == 0) * 0.5
                result[:, :, r] += p * mix[r, profile] * credit
    return result.reshape(2, 16, 4, 5, 17).mean(2)


@lru_cache(maxsize=1)
def _example():
    d, traces, old, controls = fixture._example()
    rng = np.random.default_rng(7950)
    prior = {**old, "margins": old["margins"].copy()}
    for k in (0, 1, 5, 6):
        a = prior["margins"][..., k]
        a[:] = rng.normal(size=a.shape)
    prior["vote"] = np.sign(prior["margins"]).astype(np.int8)
    prior["vote"][np.abs(prior["margins"]) <= 1e-12] = 0
    raw = []
    for trace in traces:
        drop = rng.normal(size=(3, 64, 2, 2, 2, 2, 3, 2)).astype(np.float32)
        drop[2, ..., 0, :] = 0
        norms = rng.uniform(0, 2.5, (3, 1024, 3))
        raw.append({**trace, "dropLogits": drop, "channelNorm": norms})
    gaps = np.stack([r["dropLogits"] for r in raw]).astype(float) @ [1.0, -1.0]
    drops = (gaps[..., 0, :] - gaps[..., 1, :]) / 2
    neutral = np.repeat(old["margins"][:, 1:2, ..., :1], 3, axis=1)
    margins = np.concatenate(
        (old["margins"], neutral, prior["margins"][..., [0, 1, 5, 6]], drops),
        axis=-1,
    )
    votes = np.where(np.abs(margins) <= 1e-12, 0, np.sign(margins)).astype(np.int8)
    z = {**old, "margins": margins, "vote": votes}
    groups = _score(votes, old["mix"])
    y = {**controls, "groups": groups, "summary": groups.mean((1, 2))}
    return d, raw, prior, z, y


class SeparateReplay(unittest.TestCase):
    def test_all_scores(self):
        d, raw, prior, z, y = _example()
        metrics = v.verify(d, raw, prior, z, y)
        self.assertEqual(metrics["groups"].shape, (2, 16, 5, 17))
        np.testing.assert_allclose(metrics["groups"], y["groups"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(metrics["preserved"], [True, False])

    def test_channels_and_prior(self):
        d, raw, prior, z, y = _example()
        swapped = raw[0]["dropLogits"][..., [1, 0, 2], :]
        with self.assertRaisesRegex(AssertionError, "margins"):
            v.verify(d, [{**raw[0], "dropLogits": swapped}, raw[1]], prior, z, y)
        with self.assertRaisesRegex(ValueError, "channelNorm"):
            v.verify(
                d,
                [raw[0], {**raw[1], "channelNorm": raw[1]["channelNorm"] + 3}],
                prior,
                z,
                y,
            )
        altered = prior["margins"].copy()
        altered[..., 6] *= -1
        with self.assertRaisesRegex(AssertionError, "vote"):
            v.verify(d, raw, {**prior, "margins": altered}, z, y)
        with self.assertRaisesRegex(AssertionError, "frozen coef"):
            v.verify(d, raw, prior, {**z, "coef": z["coef"] + 1e-13}, y)

    def test_replay_is_sensitive_to_each_monitor(self):
        d, raw, prior, z, y = _example()
        for name in ("restored", "restoredCheck", "live"):
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                v.verify(
                    d, [{**raw[0], name: raw[0][name] + 0.01}, raw[1]], prior, z, y
                )
        with self.assertRaisesRegex(AssertionError, "trainMass"):
            v.verify({**d, "trainMass": d["trainMass"][..., ::-1]}, raw, prior, z, y)
        with self.assertRaisesRegex(AssertionError, "testKey"):
            v.verify({**d, "testKey": -d["testKey"]}, raw, prior, z, y)
        for name in ("kl", "changed", "groups", "summary"):
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                v.verify(d, raw, prior, z, {**y, name: y[name] + 1e-4})
