"""Reassess group and input support independently after an unannounced port remapping."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_flintbeachwren as gate
from rtm_repair_memodaydory_flintbeachwren import core, ranked, u

SEEDS = range(209701001, 209701005)
original = core.circuit0


def regime(seed, k):
    return (seed - 1 + 2 * k) % 4


def mapping(seed, k):
    group, feature = np.random.SeedSequence(seed + 31000).spawn(34)[32:]
    current = regime(seed, k)

    def roll(n, s, used):
        offset = int(np.random.default_rng(s).integers(1, n)) if used else 0
        return (np.arange(n) + offset) % n

    return roll(8, group, current & 1), roll(6, feature, current & 2)


def reroute(seed, k):
    R, F, M, law, ask, audit = original(seed, k)
    p, q = mapping(seed, k)
    display = np.empty_like(F)
    display[..., q] = F
    tags = np.empty_like(M)
    tags[:, p] = M
    inv = np.argsort(p)

    def query(bits, row):
        return ask(bits[:, q], row)

    def grade(values, prior, chosen, fresh):
        def remap(v):
            return int(inv[v]) if 0 <= v < 8 else v

        return audit(values, prior, remap(chosen), remap(fresh))

    return R, display, tags, law, query, grade


def beliefs(old):
    p = gate.prior_mass(old, "memory").reshape(37, 42)
    flat = np.full(p.shape, 1.0 / p.size)
    return np.stack(
        [
            w.ravel()
            for w in (
                p,
                np.broadcast_to(p.sum(1)[:, None] / 42, p.shape),
                np.broadcast_to(p.sum(0)[None, :] / 37, p.shape),
                flat,
            )
        ]
    )


def fit(model, mass):
    with patch.object(gate, "prior_mass", lambda *args: mass):
        return gate.fit(model, None)


def held_score(R, M, obs, masses):
    X, row, y = obs
    assert len(y) == 384
    g = u.p.context(R)[1][row]
    losses = np.zeros(len(masses))
    for i in (0, 1):
        validation = np.arange(len(y)) // 192 == i
        training = tuple(x[~validation] for x in obs)
        features = gate.Features(R, M, training)
        for j, mass in enumerate(masses):
            state = fit(features, mass)
            signal = gate.apply(X[validation], M[row[validation]], state)
            losses[j] += np.square(y[validation] - g[validation] * signal).sum()
    w = core.normalize(-losses / 1.68)
    return w, w @ masses


def trial(seed, k, trained, rate, n=256):
    saved = {}
    cache = {}
    past = core.past0

    def probe(s, t, old=False, regime=None):
        if old:
            out = original(s, t, old, regime)
            saved.update(R=out[0], M=out[2])
            return out
        return reroute(s, t)

    def remember(s, t):
        prior, events = past(s, t)
        saved["old"] = gate.history(saved["R"], saved["M"], events, prior)
        return prior, events

    def acquire(s, R, F, M, ask, prior, policy):
        return core.acquire(s, R, F, M, ask, prior, "uniform")

    def confidence(ids, coeff):
        p = np.bincount(ids // 42, weights=abs(coeff), minlength=37)[1:]
        if not p.any():
            p = np.zeros(37)
            p[-1] = 1.0
        return p

    def fixed(s, j, R, F, M, obs, prior):
        z, (ids, c) = gate.decode(R, F, M, obs, saved["old"])
        return z, confidence(ids, c), u.discover(R, M, obs), {}, {}

    def choose(s, j, R, F, M, obs, prior):
        small, _, fresh, alt, info = ranked.controller(True)(s, j, R, F, M, obs, prior)
        old = saved["old"]
        masses = beliefs(old)
        w, mass = held_score(R, M, obs, masses)
        h = gate.Features(R, M, obs)
        ids, c = fit(h, mass)
        z = gate.apply(F, M, (ids, c))
        dense = fit(gate.Features(R, M, obs, True), mass)
        np.testing.assert_array_equal(dense[0], ids)
        np.testing.assert_allclose(dense[1], c, atol=2.0e-12, rtol=0.0)
        alt.update(compact=small, directfit=gate.apply(F, M, dense))
        for key, p in zip(
            ("fixedmass", "tagmass", "bitmass", "ignore"), masses, strict=True
        ):
            alt[key] = gate.apply(F, M, fit(h, p))
        for key in ("shuffle", "four"):
            alt[key] = gate.apply(F, M, gate.fit(h, old, key))
        info["widths"] = [int(len(ids) == i) for i in range(5)] + [
            len(ids),
            int((ids // 42 == old[0]).sum()),
            int(np.isin(ids % 42, old[1]).sum()),
            len(ids) * len(M),
            len(M),
        ]
        info["belief"] = [int(np.rint(1.0e6 * x)) for x in w] + [
            int(w.argmax() == i) for i in range(4)
        ]
        return z, confidence(ids, c), fresh, alt, info

    def extra(target, groups, pred, kw, record):
        np.testing.assert_array_equal(pred["directfit"], pred["protected"])
        record["compare"].extend(
            [
                "compact",
                "ignore",
                "shuffle",
                "four",
                "pursuit",
                "paired",
                "fixedmass",
                "tagmass",
                "bitmass",
            ]
        )

    with patch.object(core, "circuit0", probe), patch.object(core, "past0", remember):
        comp = core.independent(
            trained, rate, seed, k, n, "fixedhist", cache, False, acquire, fixed
        )
        row = core.independent(
            trained, rate, seed, k, n, "adaptive", cache, True, acquire, choose, extra
        )
    assert row["scores"]["fixedhist"][0] == comp["scores"]["protected"][0]
    row["info"]["remap"] = [int(i == regime(seed, k)) for i in range(4)]
    return row


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
