"""Disentangle row exposure from contrary evidence with independent labels."""

import json

import numpy as np
from rtm_repair_memodaydory_springleafauk import (
    agent,
    design,
    evidence,
    gate,
    mix,
    net,
    signs,
    solve,
)

SEEDS = range(218901001, 218901005)
BASE = ("fourfree", "alignfree", "nofaultfree")
ALT = (
    "aligned",
    "channel",
    "half",
    "allrows",
    "noslots",
    "oppslots",
    "nofault",
    "unseenbit",
    "neither",
)


def sample(s, F, obs, held, split=True):
    x, r, _ = obs
    used = np.bincount(r, minlength=len(held)) > 0
    dup = np.zeros(len(held), bool)
    np.logical_or.at(dup, r, (F.reshape(-1, 6)[r] == x).all(1))
    draw = net.fresh(s, 36)
    assert not (used & held).any()
    ids = draw.choice(np.flatnonzero(held), 32 if split else 64)
    if split:
        ids = np.r_[ids, draw.choice(np.flatnonzero(used & ~dup), 32)]
    assert not dup[ids].any()
    return ids


def features(f, a, b, X, Z, F, M, obs, pick):
    H, bad, v = design(f, a, b, X, Z, evidence(F, M, obs, pick))
    seen = np.bincount(obs[1], minlength=len(f)) > 0
    return np.column_stack([H, seen]), bad, v


def train(seed):
    rows = []
    cases = []
    for off in (40, 44):
        for k in range(8):
            s = seed + off + 100 * k
            state = net.prior(s, k)
            R, F, M, _, ask, _ = agent.device(s, k)
            obs, held, _ = net.observations(s, R, ask)
            X, Z, _, _ = net.describe(R, F, M, obs, state)
            j = sample(s, F, obs, held, off == 44)
            y = ask(F.reshape(-1, 6)[j], j)
            if off == 40:
                rows.append((X[j], Z[j], X[j, 1], y))
            else:
                f, pick = gate.decode(R, F, M, obs, state["old"], style="four")
                cases.append((f, X, Z, F, M, obs, pick, j, y))
    expert = net.optimize(
        seed, tuple(np.concatenate(col) for col in zip(*rows, strict=True)), "channel"
    )
    pieces = []
    counts = np.zeros(4, int)
    for f, X, Z, F, M, obs, pick, j, y in cases:
        b = net.forward(expert, X, Z)[0]
        H, wrong, v = features(f, Z[:, 1], b, X, Z, F, M, obs, pick)
        assert not H[j[:32], -1].any() and H[j[32:], -1].all()
        d = X[j, 1]
        mask = wrong[j]
        pieces.append(((H[j] * (d * v[j])[:, None])[mask], (y - d * f[j])[mask]))
        counts += [
            mask[:32].sum(),
            mask[32:].sum(),
            (mask & (H[j, 12] != 0)).sum(),
            len(j),
        ]
    U, r = (np.concatenate(col) for col in zip(*pieces, strict=True))

    def reduced(remove):
        keep = np.ones(U.shape[1], bool)
        keep[remove] = False
        w = np.zeros(U.shape[1])
        w[keep] = solve(U[:, keep], r)
        return w

    w = solve(U, r)
    return expert, w, reduced([12]), reduced([14]), reduced([12, 14]), counts


def forecast(R, F, M, obs, state, model, dense=False, mode="active"):
    X, Z, ids, p = net.describe(R, F, M, obs, state, dense)
    expert, w = model[:2]
    f, pick = gate.decode(
        R, F, M, obs, state["old"], dense, "ignore" if mode == "noslots" else "four"
    )
    if mode == "noslots":
        Z = net.erase(Z)
    if mode == "oppslots":
        Z = net.reverse(Z)
    b = net.forward(expert, X, Z, expand=dense)[0]
    H, wrong, v = features(f, Z[:, 1], b, X, Z, F, M, obs, pick)
    z, g = mix(f, H, wrong, v, w, dense)
    return z, ids, p, (X, Z, f, b, H, wrong, v, g)


def trial(s, k, t, r, model, n=256):
    def interpret(key, state, R, F, M, obs, dense=False):
        if key in ("alignfree", "static"):
            return agent.transfer(
                R, F, M, obs, state["old"], dense, stay=key == "static"
            )
        z, ids, p, data = forecast(R, F, M, obs, state, model, dense)
        if key == "nofaultfree":
            return mix(data[2], *data[4:7], model[2])[0], ids, p
        if not dense:
            state["data"] = data
        else:
            for a, b in zip(data, state["data"], strict=True):
                np.testing.assert_allclose(a, b, atol=2.0e-12, rtol=0.0)
        return z, ids, p

    def extend(state, alt, info):
        _X, Z, f, b, H, wrong, v, g = state["data"]
        z = state["z"]
        np.testing.assert_array_equal(f, alt["four"])
        np.testing.assert_array_equal(f[~wrong], z[~wrong])
        w = model[1]
        alt.update(
            aligned=Z[:, 1],
            channel=b,
            half=f + 0.5 * wrong * v,
            allrows=f + np.clip(H @ w, 0.0, 1.0) * v,
            nofault=mix(f, H, wrong, v, model[2])[0],
            unseenbit=mix(f, H, wrong, v, model[3])[0],
            neither=mix(f, H, wrong, v, model[4])[0],
        )
        for mode in ("noslots", "oppslots"):
            alt[mode] = forecast(
                state["R1"],
                state["F1"],
                state["M1"],
                state["obs"],
                state,
                model,
                mode=mode,
            )[0]
        info["rowswitch"] = [
            len(f),
            int(sum(wrong)),
            int(sum(g > 0)),
            int(sum(g == 1)),
            int(sum(signs(z) != signs(f))),
            round(g.sum() * 1e6),
            round(H[0, 13] * 1e6),
        ]
        info["exposure"] = [
            *model[5].tolist(),
            round(w[12] * 1.0e6),
            round(w[14] * 1.0e6),
            int(H[:, 14].sum()),
            int((H[:, 12] != 0).sum()),
            int(np.sum(abs(alt["nofault"] - z) > 1e-10)),
        ]

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(ALT)
        change = (pred["four"] != pred["protected"]).reshape(-1, 2).any(1)
        same = (pred["four"] == pred["aligned"]) & (pred["four"] == pred["channel"])
        pair = same.reshape(-1, 2).all(1)

        def correct(key):
            return (pred[key] == target).reshape(-1, 2).all(1)

        pre, post = correct("four"), correct("protected")
        kw["info"]["changedpairs"] = [
            int(x.sum())
            for flag in (pair, ~pair)
            for x in (flag, flag & change, flag & ~pre & post, flag & pre & ~post)
        ]

    return agent.compare(
        s, k, t, r, n, controls=BASE, interpret=interpret, extend=extend, after=after
    )


def study(seeds):
    return [net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
