"""Synthetic R8286 tests without reading any captures or trial results."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memopair_support import infer, table
from rtm_repair_memopairall_value import value
from rtm_repair_memopairtop_policy import predict
from rtm_repair_memopairtop_verify import _questions, check


def _fixture():
    rng = np.random.default_rng(38384)
    sim = rng.uniform(-0.45, 0.45, (2, 128, 80))
    truth = table()[np.arange(80) % 8]
    group, kind = divmod(rng.permutation(128), 8)
    target = kind ^ 1
    rules = table()
    h, old, prev = {}, {}, {}
    win = np.zeros((2, 28, 128, 5), bool)
    noisy = np.zeros((2, 28, 128, 2), float)
    replies = np.empty((2, 28, 128), int)
    row = np.arange(128)
    for m in range(2):
        nearest = sim[m].argmax(axis=1)
        w = np.exp(16 * sim[m])
        w /= w.sum(1, keepdims=True)
        for i, pair in enumerate(combinations(range(8), 2)):
            damaged = np.tile(truth, (128, 1, 1))
            damaged[row[:, None], nearest[:, None], list(pair)] ^= 1
            pre = infer(sim[m], damaged)
            cur, past = pre["choice"], pre["pastChoice"]
            vals = value(sim[m], damaged, cur, past)
            top = predict(sim[m], damaged, cur)
            results = {
                "choice": cur,
                "pastChoice": past,
                "value": vals,
                "pastBetter": vals[:, 1] > vals[:, 0] + 1e-12,
                "audit": (pre["mask"].sum(1) > 1)
                & (np.sort(sim[m])[:, -1] - np.sort(sim[m])[:, -2] >= 1 / 16),
            }
            replies[m, i] = rules[target, top["choice"]]
            actual = rules[target, cur]
            historical = truth[nearest, past]
            for dest, source in (
                (old, results),
                (h, top),
                (prev, {"reply": actual, "observed": historical}),
            ):
                for k, v in source.items():
                    if k not in dest:
                        dest[k] = np.empty((2, 28, *v.shape), dtype=v.dtype)
                    dest[k][m, i] = v
            vote = np.where(rules[:, cur].T == actual[:, None], top["mass"], -1).argmax(
                1
            )
            mass = top["mass"].copy()
            close = pre["mask"]
            mass -= close * (w[row, nearest] / close.sum(1))[:, None]
            new = close & (rules[:, past].T == historical[:, None])
            mass += new * (w[row, nearest] / new.sum(1))[:, None]
            prior = mass.argmax(1)
            for j, dec in enumerate(
                (
                    top["best"][row, replies[m, i]],
                    vote,
                    prior,
                    np.where(results["audit"], prior, vote),
                    np.where(results["pastBetter"], prior, vote),
                )
            ):
                win[m, i, :, j] = dec == target
            for j, answer in enumerate((actual, replies[m, i])):
                dec = top["noisy"][:, j]
                noisy[m, i, :, j] = 0.9 * (dec[row, answer] == target) + 0.1 * (
                    dec[row, 1 - answer] == target
                )
    counts = win.sum((1, 2))
    prev["counts"] = np.zeros((2, 4, 11), int)
    prev["counts"][:, :, 4] = counts[:, 1:]
    prev["byWording"] = np.zeros((2, 128, 4, 11), int)
    prev["byWording"][..., 4] = win[..., 1:].sum(axis=1)
    words = win.mean(axis=1)
    diff = words[..., :1] - words[..., [1, 4]]
    delta = diff.mean(1)
    family = np.stack([diff[:, group % 8 == k].mean(1) for k in range(8)], 1)
    draw = np.random.default_rng(828404).integers(8, size=(4096, 8))
    interval = np.quantile(family[:, draw].mean(2), [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )
    z = {
        "reply": replies,
        "byWording": win[..., 0].sum(axis=1),
        "byMask": win[..., 0].sum(axis=2),
        "bound": np.sort(h["mass"], axis=-1)[..., -2:].sum(-1),
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": ((delta >= 0.01) & (interval[..., 0] > 0)).all(1),
        "noisyRate": noisy.mean((1, 2)),
    }
    return sim, truth, kind, group, old, prev, h, z


class TopVerifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = _fixture()

    def test_complete_synthetic_panel(self):
        results = check(*self.args)
        self.assertEqual(set(results), set(self.args[-1]))

    def test_exact_ties_and_noisy_dominance(self):
        mass = np.array([[0.125] * 8, [0.99, 0.01, 0, 0, 0, 0, 0, 0]])
        prior = np.array([7, 3])
        # For equal masses rules 0 and 1 split at state zero. A 99:1 prior
        # selects rule zero even with a noisy answer contradicting that rule.
        h = {
            "mass": mass,
            "choice": np.zeros(2, int),
            "best": np.array([[1, 0], [1, 0]]),
            "noisy": np.array([[[0, 1], [1, 0]], [[0, 0], [0, 0]]]),
        }
        _questions(mass, prior, h)
        h["noisy"][1, 1, 0] = 1
        with self.assertRaises(AssertionError):
            _questions(mass, prior, h)

    def test_reject_changed_policy_and_scores(self):
        for pos, key in (
            (4, "value"),
            (5, "observed"),
            (5, "reply"),
            (6, "best"),
            (6, "mass"),
            (6, "choice"),
            (7, "counts"),
            (7, "byMask"),
            (7, "byWording"),
            (7, "bound"),
            (7, "reply"),
            (7, "interval"),
            (7, "improved"),
            (7, "noisyRate"),
        ):
            args = list(self.args)
            bad = args[pos][key].copy()
            bad.flat[0] = not bad.flat[0] if bad.dtype == bool else bad.flat[0] + 1
            args[pos] = {**args[pos], key: bad}
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args)
