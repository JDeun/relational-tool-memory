"""Run each width policy end to end and cross their final projections."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_flintbeachwren as gate
from rtm_repair_memodaydory_flintbeachwren import core, ranked, u
from rtm_repair_memodaydory_willowdawntern import stream

SEEDS = range(209901001, 209901005)
normal = core.circuit0


def fresh(seed, child):
    assert child >= 34
    return np.random.default_rng(
        np.random.SeedSequence(seed + 31000).spawn(child + 1)[child]
    )


def observations(seed, R, ask):
    rng = fresh(seed, 34)
    n = R.shape[1]
    held = np.zeros(2 * n, bool)
    a = rng.integers(2)
    for side in (0, 1):
        k = n // 4 + int((side == a) and n % 4 == 2)
        held[n * side + rng.permutation(n)[:k]] = True
    assert held.sum() * 4 == len(held)
    inputs = stream(seed, 10)
    bits = inputs.choice([False, True], size=(384, 6))
    rows = inputs.choice(np.flatnonzero(~held), 384)
    y = ask(bits, rows)
    gap = u.p.context(R)[1]
    return (
        (bits, rows, y),
        held,
        [
            int(held.sum()),
            len(held),
            len(np.unique(rows)),
            len(np.unique(rows[288:])),
            0,
            int(np.rint(gap[rows[288:]].sum() * 1e6)),
        ],
    )


def acquire(s, R, F, M, ask, prior, policy):
    return observations(s, R, ask)


def confidence(ids, c):
    p = np.bincount(ids // 42, weights=abs(c), minlength=37)[1:]
    if not p.any():
        p = np.zeros(37)
        p[-1] = 1.0
    return p


def widths(ids, old, M):
    return [int(len(ids) == i) for i in range(5)] + [
        len(ids),
        int((ids // 42 == old[0]).sum()),
        int(np.isin(ids % 42, old[1]).sum()),
        len(ids) * len(M),
        len(M),
    ]


def ordinary(R, F, M, obs, old, dense=False):
    return gate.decode(R, F, M, obs, old, dense)


def compare(
    seed,
    k,
    trained,
    rate,
    n,
    *,
    device=normal,
    controls=("uniform", "fourfree"),
    learn=ordinary,
    extend=None,
    after=None,
):
    cache = {}
    state = {}
    past = core.past0

    def probe(s, t, old=False, regime=None):
        obj = device(s, t, old, regime)
        if old:
            state.update(R=obj[0], M=obj[2])
        return obj

    def remember(s, t):
        prior, events = past(s, t)
        state["events"] = events
        state["old"] = gate.history(state["R"], state["M"], events, prior)
        return prior, events

    def fixed(style):
        def choose(s, j, R, F, M, obs, prior):
            z, (ids, c) = gate.decode(R, F, M, obs, state["old"], style=style)
            return z, confidence(ids, c), u.discover(R, M, obs), {}, {}

        return choose

    def main(s, j, R, F, M, obs, prior):
        small, _, fresh, alt, info = ranked.controller(True)(s, j, R, F, M, obs, prior)
        old = state["old"]
        z, (ids, c) = learn(R, F, M, obs, old)
        direct, (idx, b) = learn(R, F, M, obs, old, True)
        np.testing.assert_array_equal(ids, idx)
        np.testing.assert_allclose(c, b, atol=2.0e-12, rtol=0.0)
        np.testing.assert_allclose(direct, z, atol=2.0e-12, rtol=0.0)
        alt.update(directfit=direct, compact=small)
        for key in ("ignore", "shuffle", "four"):
            alt[key] = gate.decode(R, F, M, obs, old, style=key)[0]
        info["widths"] = widths(ids, old, M)
        state.update(R1=R, F1=F, M1=M, obs=obs, z=z, ids=ids, coef=c)
        if extend is not None:
            extend(state, alt, info)
        return z, confidence(ids, c), fresh, alt, info

    def extra(target, groups, pred, kw, record):
        np.testing.assert_array_equal(pred["directfit"], pred["protected"])
        for key in controls:
            assert kw["info"]["vs" + key][:2] == [384, 384]
        record["compare"].extend(
            ["compact", "ignore", "shuffle", "four", "pursuit", "paired"]
        )
        if after is not None:
            after(target, groups, pred, kw, record, state)

    with patch.object(core, "circuit0", probe), patch.object(core, "past0", remember):
        base = {}
        for key in controls:
            choose = (
                None
                if key == "uniform"
                else fixed(
                    {"fourfree": "four", "fixedhist": "memory", "nofree": "ignore"}[key]
                )
            )
            base[key] = core.independent(
                trained, rate, seed, k, n, key, cache, False, acquire, choose
            )
        row = core.independent(
            trained, rate, seed, k, n, "active", cache, True, acquire, main, extra
        )
        for key in controls:
            assert row["scores"][key][0] == base[key]["scores"]["protected"][0]
    return row


def trial(seed, k, trained, rate, n=256):
    return compare(seed, k, trained, rate, n)


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
