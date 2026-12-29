"""A six-channel state changes the last intervention and subsequent joint decision."""

import json

import numpy as np
import rtm_repair_memodaydory_cloverdunlin as e
import rtm_repair_memodaydory_rosefenchat as a
from rtm_repair_memodaydory_dawnmarshrail import (
    CASES2,
    Params,
    Tool,
    c,
    replace_first,
    residual,
    train,
)
from rtm_repair_memodaydory_pearlcoot import change, strata
from rtm_repair_memodaydory_rimeheron import answer, hits

SEEDS = range(151301001, 151301005)
CASES = (*CASES2, Params(0.20, 0.75, np.array([0.35, 0.65]), 0.22))
N = 16384
TOL = 1.0e-14
ALPHA = np.array(c.MIX)


def coordinates(left, right, weight=0.5):
    # Unnormalized total, E[Cx], E[Cy], E[Cx Cy], all with the same evidence factor.
    l, p = left[..., :3], left[..., 3:]
    r, q = right[..., :3], right[..., 3:]

    def each(x, y):
        s = (x * y / ALPHA).sum(-1)
        return weight * s + (1 - weight) * x.sum(-1) * y.sum(-1)

    return each(l, r), each(p, r), each(l, q), each(p, q)


def normalized(v, weight=0.5):
    t, x, y, z = coordinates(v[:, 0], v[:, 1], weight)
    return x / t, y / t, z / t


def ending(plan, idx, obs, p):
    # Compute old observation and split it into the two possible replies.
    state = plan.read[idx]

    def apply(key):
        return np.einsum("...i,...ij->...j", state, plan.latest[key])

    both = apply(obs)
    no = apply(np.where(obs == 2, 2, 3 + obs))
    no[obs == 2] *= 1 - p.error
    return both, no, both - no


def utility(row, full=False):
    t, x, y, z = row
    if full:
        return a.expand(a.mass(x, y, z, t)).max(-1).sum(-1) / 192**2
    return 4 / 9 * t + a.surplus(*a.contrasts(x, y, z, t)) / 192**2


def values(end, weight=0.5, full=False):
    both, no, yes = end
    t = coordinates(both[:, 0], both[:, 1], weight)[0]
    scores = []
    for i in (0, 1):
        scores.append(
            sum(
                utility(coordinates(side[:, 0], side[:, 1], weight), full)
                for side in (
                    np.stack([r[:, 0], both[:, 1]], axis=1)
                    if i == 0
                    else np.stack([both[:, 0], r[:, 1]], axis=1)
                    for r in (no, yes)
                )
            )
            / t
        )
    return np.stack(scores, axis=1)


def choose(g, coin):
    diff = g[:, 1] - g[:, 0]
    return np.where(abs(diff) <= TOL, coin, diff > 0).astype(np.intp)


def prefix(t, plan, edit=False):
    return c.execute(t, plan._replace(gain=plan.gain[:5]), edit=edit)


def options(t, plan, idx, p, verify=True):
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    var = c.choose(plan.gain[5], idx, obs, coin, "best")
    end = ending(plan, idx, obs, p)
    g = values(end)
    decision = choose(g, coin)
    if verify:
        literal = values(end, full=True)
        np.testing.assert_allclose(literal, g, rtol=0, atol=2.0e-13)
        np.testing.assert_array_equal(choose(literal, coin), decision)
    tie = abs(g[:, 1] - g[:, 0]) <= TOL
    return (
        {
            "memory": decision,
            "variance": var,
            "hold": choose(g, var),
            "random": coin.astype(np.intp),
            "agree": c.choose(None, idx, obs, coin, "agree"),
            "independent": choose(values(end, 0.0), coin),
        },
        tie,
        g,
    )


def observe_target(t):
    x, y = t.read(6)
    return 2 * x + y


def observation_mass(xyz, signals):
    i, j = signals.T
    return np.einsum("ni,nji->nj", a.mass(*xyz), a.COEF[4 * i + j])


def joint(xyz, signals, split=False):
    z = a.classify(*a.contrasts(*xyz), *signals.T, split)
    return np.column_stack((z >= 2, (z & 1) > 0))


def solo(v, signals):
    x, y, _z = v
    r = np.column_stack((x, y))
    q = answer(r, signals >= 2, (signals & 1) > 0)
    return q > 0.5, q


def decode(xyz, signals, split=False, verify=False):
    mass = observation_mass(xyz, signals)
    prob = mass / mass.sum(1, keepdims=True)
    q = np.column_stack((prob[:, 2] + prob[:, 3], prob[:, 1] + prob[:, 3]))
    vote = joint(xyz, signals, split)
    if verify:
        ref = a.separate(mass) if split else a.best(mass)
        np.testing.assert_array_equal(vote[:, 0] * 2 + vote[:, 1], ref)
    return vote, q


def compare(pred, truth, base, group):
    ans, q = pred
    good = ans == truth
    assert np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
    return {
        "hits": hits(good),
        "brier": float(((q - truth) ** 2).mean()),
        "sign": int((~good).sum()) * 2,
        "change": change(base, good),
        "groups": [
            [
                int(k.sum()),
                int((k & base.all(1) & ~good.all(1)).sum()),
                int((k & ~base.all(1) & good.all(1)).sum()),
            ]
            for k in group
        ],
    }


def replay(source, plan, p, n=128):
    import copy

    t = copy.copy(source)
    for key in ("_noise", "_c", "coins"):
        setattr(t, key, [v[:n] for v in getattr(t, key)])
    t.observed = [tuple(v[:n] for v in pair) for pair in t.observed]
    t.calls = 0
    sig = observe_target(t)

    def one(edit=False, fixed=None):
        if fixed is None:
            log, idx = prefix(t, plan, edit)
        else:
            log, idx = c.execute(
                t, plan._replace(gain=plan.gain[:5]), fixed=fixed, edit=edit
            )
        choices, _, _ = options(t, plan, idx, p, False)
        which = choices["memory"] if fixed is None else fixed[5].selected
        log = log + (c.step(t, 5, which),)
        state = c.address(log)
        v = e.moments(plan, state)
        pred = joint(normalized(v), sig)
        return log, state, pred

    original, i, x = one()
    _fixed, j, y = one(True, original)
    revised, k, z = one(True)
    np.testing.assert_array_equal(j, c.address(replace_first(original)))
    for ed, expected, data, ans in [(False, original, i, x), (True, revised, k, z)]:
        log, state, vote = one(ed)
        assert c.changes(log, expected) == 0
        for l, r in zip(log, expected):
            np.testing.assert_array_equal(l.reply, r.reply)
        np.testing.assert_array_equal(state, data)
        np.testing.assert_array_equal(vote, ans)
    return [
        c.changes(original, revised),
        int((j != i).sum()),
        int((k != i).sum()),
        int((y != x).sum()),
        int((z != x).sum()),
    ]


def trial(seed, case, p, w, plan, n=N):
    t = Tool(np.random.default_rng(seed), (n, 2), case, 6)
    log, idx = prefix(t, plan)
    policy, tie, g = options(t, plan, idx, p)
    # Counterfactual arms share the same exogenous background. Never let a response
    # enter a competing request. Each arm sees a single sixth reply.
    end = {k: c.step(t, 5, v) for k, v in policy.items()}
    assert t.calls == 11 * n
    sig = observe_target(t)
    pred = {}
    for name, row in end.items():
        st = e.moments(plan, idx * 7 + row.digit)
        xyz = normalized(st)
        pred[name] = decode(xyz, sig, verify=True)
        if name == "variance":
            pred["baseline"] = solo(xyz, sig)
            pred["old_local"] = solo(normalized(st, 0.0), sig)
        if name == "independent":
            pred["both_independent"] = solo(normalized(st, 0.0), sig)
        if name != "memory":
            continue
        pred["own"] = solo(xyz, sig)
        pred["marginal"] = decode(xyz, sig, True, True)
        pred["local"] = solo(normalized(st, 0.0), sig)
        pred["share"] = decode(normalized(st, 1.0), sig)
        literal = observation_mass(xyz, sig)
        raw = a.best(literal)
        pred["direct"] = (np.column_stack([raw >= 2, raw % 2 == 1]), pred["memory"][1])
        pred["ignored"] = decode(
            normalized(e.moments(plan, c.address(log + (row,), True))), sig
        )
        x, y, z = xyz
        s = p.low + p.high
        pred["invert"] = decode((s - x, s - y, s * s - s * (x + y) + z), sig)
        mean = np.full(n, s / 2)
        pred["removed"] = solo((mean, mean, mean**2), sig)
        q = residual(p, w, log + (row,), *t.read(6))
        pred["adapter"] = q > 0.5, q
    # The scoring boundary is after requests, outcomes and decisions.
    truth = t.truth[-1]
    base = pred["memory"][0] == truth
    groups = strata(t)
    scores = {k: compare(v, truth, base, groups) for k, v in pred.items()}
    divergence = policy["variance"] != policy["memory"]
    left = pred["variance"][0] == truth
    gain = base.all(1).astype(int) - left.all(1)
    assert not np.any(gain[~divergence])
    related = [
        int(np.sum(tie)),
        int(divergence.sum()),
        int((tie & divergence).sum()),
        int(gain[tie].sum()),
        int(gain[~tie].sum()),
        float(np.abs(g[:, 0] - g[:, 1])[divergence].sum()),
    ]
    requests = {
        k: int((which != policy["memory"]).sum()) for k, which in policy.items()
    }
    return {
        "scores": scores,
        "details": related,
        "requests": requests,
        "edit": replay(t, plan, p),
    }


def study(seeds):
    out = []
    for s in seeds:
        p, w = train(s)
        plan = e.build(p)
        out.append(
            {
                "parameters": p,
                "rows": [
                    trial(s + 100 * j, case, p, w, plan) for j, case in enumerate(CASES)
                ],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
