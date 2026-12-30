"""Select retest sources using predicted predictive loss reductions, without answer labels."""

import json
from functools import partial
from itertools import permutations
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ashpointlark as a
from rtm_repair_memodaydory_ashpointlark import (
    BACK,
    FRONT,
    GRID,
    assignment,
    audit,
    channels,
    contrast,
    direction,
    distribution,
    findings,
    fresh,
    information,
    instrument,
    ledger,
    q,
    s,
)

SEEDS = range(244901001, 244901005)
CONTROLS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "rebuild",
    "old",
    "output",
    "action",
    "stale",
    "shared",
    "zero",
    "opposite",
    "normal",
    "roundrobin",
    "free",
    "info",
    "floor",
)
OTHER = (
    "normal",
    "roundrobin",
    "free",
    "info",
    "floor",
    "parallel",
    "always",
    "static",
    "online",
    "uniform",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 69).permutation(4)[k // 2]) if k % 2 else 4


def coverage(scores):
    # Witness one distinct row per source. Non-witness rows keep their best input.
    assert scores.shape[0] == 3 and np.isfinite(scores).all()
    n = scores.shape[1]
    if n < 3:
        return np.array(
            max(
                permutations(range(3), n),
                key=lambda c: sum(scores[j, i] for i, j in enumerate(c)),
            ),
            dtype=int,
        )
    best = scores.argmax(0)
    regret = scores.max(0) - scores

    def top(x):
        row = x.copy()
        out = []
        for _ in range(3):
            i = int(row.argmin())
            out.append(i)
            row[i] = np.inf
        return out

    from itertools import product

    groups = [top(row.astype(float)) for row in regret]
    _, rows = min(
        (sum(regret[j, i] for j, i in enumerate(c)), c)
        for c in product(*groups)
        if len(set(c)) == 3
    )
    best[list(rows)] = np.arange(3)
    assert len(set(best)) == 3
    return best


def dynamic(scores):
    # Independent optimal value by a coverage mask DP.
    n = scores.shape[1]
    state = np.full(8, -np.inf)
    state[0] = 0.0
    for row in scores.T:
        nxt = np.full(8, -np.inf)
        for mask in range(8):
            for j in range(3):
                z = mask | (1 << j)
                nxt[z] = max(nxt[z], state[mask] + row[j])
        state = nxt
    return max(v for j, v in enumerate(state) if j.bit_count() == min(n, 3))


def features(pos, neg, ids, post):
    hi, lo = pos[1][:, ids], neg[1][:, ids]
    bias, slope = (hi + lo) * 0.5, (hi - lo) * 0.5
    value = bias[:, :, None] + slope[:, :, None] * GRID
    mu = value[:, :, :, None] * BACK.T[:, None, None, :]
    mean = np.sum(post * mu, axis=(2, 3))
    var = np.sum(post * (mu - mean[:, :, None, None]) ** 2, axis=(2, 3))
    info = information(pos, neg, ids, post)
    sign = post.sum(0) @ BACK
    noise = (1 - sign[:, None] ** 2) * bias**2
    rel = (
        np.sum(post * mu * GRID[:, None], axis=(2, 3)) - mean * (GRID @ post.sum(1))
    ) ** 2
    data = [
        np.ones_like(mean),
        info,
        var,
        mean**2,
        bias**2,
        slope**2,
        bias * slope,
        noise,
        rel,
    ]
    for z in (1, 2):
        axis = (np.arange(3) == z)[:, None]
        data.extend([np.ones_like(mean) * axis, info * axis])
    return np.stack(data, axis=-1), mean


def terms(pos, neg, act, y):
    ids = np.flatnonzero(act < 3)
    mu = a.response(pos, neg, ids, act)
    return np.log1p(
        y[ids, None, None] * mu[:, :, None] * BACK[:, act[ids]].T[:, None, :]
    )


def logsum(x):
    peak = x.max(axis=(-2, -1))
    return peak + np.log(np.exp(x - peak[..., None, None]).sum(axis=(-2, -1)))


def utility(hist, obs, later):
    state = hist + a.prior() + obs.sum(0)

    def score(x):
        return logsum(x + later) - logsum(x)

    return score(state) - score(state[None] - obs)


def setup(seed, k, model, assign=shifted, child=70):
    trained, settings, _ = model
    job = a.environment(seed, k, 256, assign)
    st = s.start(job, trained)
    fee, fail = a.m.prices(seed, 256)
    cert = a.fast.certificate(st[1], a.m.table(seed, k)[0])
    live = a.gate.decide(st, cert, fee, fail, settings[k][1]) & a.t.active(
        st[1], job.size
    )
    pos = st[3]
    neg = s.a.h.channel(st[0]._replace(d=-st[0].d), trained[0], "memory")
    index = np.arange(len(live))
    prefix = index // 2 % 2 == 0
    pilot = (~prefix) & (index < len(live) // 4)
    ask = instrument(job, seed, k, len(live), child)
    act = np.where(live & prefix, st[4], 3)
    hist = ledger(pos, neg, act, ask(act), FRONT, False)[0].sum(0)
    return pos, neg, hist, ask, live & pilot, live & ~(prefix | pilot)


def sample(seed, k, model, assign=shifted, child=70):
    pos, neg, hist, ask, pilot, target = setup(seed, k, model, assign, child)
    pre = distribution(hist, "memory")
    ids = np.flatnonzero(pilot)
    x, mu = features(pos, neg, ids, pre)
    mid = np.where(pilot, fresh(seed, 72).integers(0, 3, len(pilot)), 3)
    tail = np.where(target, fresh(seed, 73).integers(0, 3, len(pilot)), 3)
    y = ask(mid)
    obs = terms(pos, neg, mid, y)
    later = terms(pos, neg, tail, ask(tail)).sum(0)
    assert len(obs) and target.any()
    z = mid[ids], np.arange(len(ids))
    return x[z], utility(hist, obs, later), mu[z] * y[ids], int(target.sum())


def fit(blocks):
    x = np.vstack([r[0] for r in blocks])
    y = np.concatenate([r[1] for r in blocks])
    w = np.concatenate(
        [np.full(len(t[0]), 1.0 / (len(blocks) * len(t[0]))) for t in blocks]
    )
    reg = np.eye(x.shape[1]) * 0.01
    reg[0, 0] = 0.0
    gram = (x.T * w) @ x + reg
    rhs = (x.T * w) @ y
    b = np.linalg.solve(gram, rhs)
    np.testing.assert_allclose(gram @ b, rhs, rtol=0, atol=1e-10)
    return b, [
        len(y),
        sum(r[3] for r in blocks),
        round(float(w @ (y * y)) * 1e9),
        round(float(w @ ((y - x @ b) ** 2)) * 1e9),
    ]


def plan(pos, neg, ids, pre, b, arm, check):
    if arm in ("info", "floor"):
        scores = information(pos, neg, ids, pre)
    else:
        x, _ = features(pos, neg, ids, pre)
        scores = x @ b
    if arm in ("free", "info"):
        return scores.argmax(0)
    chosen = coverage(scores)
    if check:
        assert abs(scores[chosen, np.arange(len(ids))].sum() - dynamic(scores)) < 1e-10
    return chosen


def develop(seed, model, assign=shifted, child=70):
    blocks = [
        sample(seed + off + 100 * k, k, model, assign, child)
        for off in (60, 65, 80)
        for k in range(8)
    ]
    b, fitstats = fit(blocks)
    delta = []
    for k in range(8):
        pos, neg, hist, _, pilot, _target = setup(
            seed + 85 + 100 * k, k, model, assign, child
        )
        ids = np.flatnonzero(pilot)
        p = distribution(hist, "memory")
        choices = [
            plan(pos, neg, ids, p, b, arm, True) for arm in ("memory", "floor", "info")
        ]
        delta.append(
            [len(ids), *[int((choices[0] != other).sum()) for other in choices[1:]]]
        )
    return b, fitstats + [np.sum(delta, axis=0).tolist()], blocks


def waves(
    b, job, seed, k, trained, st, early, arm, check, inspect, child=70, agent=None
):
    w, prob, prior0, pos, loc = st
    N = len(loc)
    index = np.arange(N)
    prefix = index // 2 % 2 == 0
    pilot = (~prefix) & (index < N // 4)
    target = ~(prefix | pilot)
    ask = instrument(job, seed, k, N, child)
    if arm == "old":
        act = np.where(early, loc, 3)
        y = ask(act)
        x = job.reveal()
        wt = direction(pos, act, y)
        return (
            (w, act, y, x),
            s.view(x, prob, prior0),
            wt,
            wt,
            pos,
            np.ones_like(w.d),
            0,
            [],
        )
    front = np.where(prefix & early, loc, 3)
    first = ask(front)
    start = now()
    neg = s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    record, counts = ledger(pos, neg, front, first, FRONT, check, arm == "external")
    hist = record.sum(0)
    np.testing.assert_array_equal(hist[:, 1:4], hist[:, 7:])
    pre = distribution(hist, "memory")
    before, m0 = channels(pos, neg, pre, arm, check)

    def choose(values):
        return s.i.m.b.pick(s.d.score(values, prob, prior0, trained[1][2].kernel))

    mid = np.full(N, 3, dtype=int)
    ids = np.flatnonzero(early & pilot)
    if arm == "roundrobin":
        mid[ids] = np.arange(len(ids)) % 3
    elif arm == "normal":
        mid[ids] = choose(before)[ids]
    elif len(ids):
        mid[ids] = plan(pos, neg, ids, pre, b, arm, check)
    duration = now() - start
    second = ask(mid)
    start = now()
    update, asked = ledger(pos, neg, mid, second, BACK, check, arm == "external")
    state = hist + update.sum(0)
    post = distribution(state, "memory")
    after, m1 = channels(pos, neg, post, arm, check)
    best = choose(after)
    if arm in ("zero", "opposite", "persistent", "known", "shared"):
        before, m0 = channels(pos, neg, distribution(hist, arm), arm, False)
        after, m1 = channels(pos, neg, distribution(state, arm), arm, False)
    if arm == "stale":
        after, m1 = before, m0
    if arm == "guard":
        if pre[:, 1:7].sum() < 0.75:
            before, m0 = pos, 1.0
        if post[:, 1:7].sum() < 0.75:
            after, m1 = pos, 1.0
    if arm == "action":
        before = after = pos
        m0 = m1 = 1.0
    rows = tuple(
        np.where(prefix, a, np.where(pilot, b, z))
        for a, b, z in zip(pos, before, after, strict=True)
    )
    scale = np.where(prefix, 1.0, np.where(pilot, m0, m1))
    duration += now() - start
    if agent is None:
        tail = np.where(early & target, best, 3)
        third = ask(tail)
    else:
        tail, third = agent.request(
            ask, early & target, best, post, pos, neg, choose, target
        )
    act = np.minimum(np.minimum(front, mid), tail)
    y = first + second + third
    assert np.array_equal(
        (front < 3).astype(int) + (mid < 3) + (tail < 3), early.astype(int)
    )
    x = job.reveal()
    v = s.view(x, prob, prior0)
    wt = direction(rows, act, y)
    if agent is not None:
        wt = agent.initial(wt, act, y)
    initial = direction(pos, act, y) if arm == "output" else wt
    diag = []
    if inspect:
        tailstate, tc = ledger(pos, neg, tail, third, BACK, False)
        diag = findings(
            pre,
            post,
            distribution(state, "persistent"),
            distribution(state, "shared"),
            counts,
            asked,
            tailstate.sum(0),
        ) + [tc]
    return (w, act, y, x), v, initial, wt, rows, scale, duration, diag


def episode(seed, k, n, trained, settings, policy, b, arm, check=False, **kwargs):
    with patch.object(a, "waves", partial(waves, b)):
        return a.episode(
            seed,
            k,
            n,
            trained,
            settings,
            policy,
            arm,
            check,
            assign=shifted,
            child=70,
            **kwargs,
        )


def trial(seed, k, n, model, arms=CONTROLS, run=episode, assign=shifted, child=70):
    rows, obs, trace = {}, {}, {}
    for arm in arms:
        link, detail = [], []
        rows[arm] = run(
            seed,
            k,
            n,
            *model,
            arm,
            arm in ("memory", "direct", "rebuild"),
            link=link,
            details=detail,
        )[0]
        trace[arm], obs[arm] = link, detail
    audit(rows)
    base, new = trace["old"], trace["memory"]
    prefix = np.arange(n * 2) // 2 % 2 == 0
    req = new[5]
    assert np.array_equal(req[::2], req[1::2])
    assert rows["memory"] == rows["rebuild"]
    for arm, z in trace.items():
        for j in (0, 1, 4, 5, 7, 13, 14, 21):
            np.testing.assert_array_equal(z[j], base[j], err_msg=f"{arm} shared {j}")
        assert rows[arm][1][:8] == rows["old"][1][:8]
        assert rows[arm][1][11:] == rows["old"][1][11:]
        same = z if arm == "old" or arm in OTHER else new
        for j in (2, 3, 8, 10, 15):
            np.testing.assert_array_equal(z[j], same[j])
        diff = z[2] != base[2]
        assert not (diff & (~new[14] | prefix)).any()
        np.testing.assert_array_equal(z[3][~diff], base[3][~diff])
        np.testing.assert_array_equal(z[6][prefix], base[6][prefix])
        np.testing.assert_array_equal(z[11][~req], z[6][~req])
        if arm in ("direct", "expanded", "external", "rebuild"):
            for j in (17, 18):
                np.testing.assert_allclose(z[j], new[j], atol=2e-12, rtol=0)
    np.testing.assert_array_equal(trace["output"][9], trace["action"][9])

    def counts(*x):
        return [int(v.sum()) for v in x]

    def difference(arm, mask, first):
        x = 3 if first else 0
        i = 6 if first else 11
        aa, bb = obs["memory"][x], obs[arm][x]
        keep = np.repeat(mask, 2)
        group = obs[arm][1]
        left = aa[keep]
        right = bb[keep]
        paired = left.reshape(-1, 2).all(1)
        other = right.reshape(-1, 2).all(1)
        return [
            int(mask.sum()),
            *q.hits(left),
            *q.hits(right),
            *counts(
                keep & (trace[arm][i] != new[i]),
                paired & ~other,
                other & ~paired,
                keep & aa & ~bb & ~group,
                keep & bb & ~aa & ~group,
                keep & aa & ~bb & group,
                keep & bb & ~aa & group,
            ),
        ]

    phases = {}
    switches = {}
    for key, z in trace.items():
        phases[key] = [
            difference(key, mask, early)
            for mask, early in (
                (np.ones(n, bool), True),
                (~req[::2], False),
                (req[::2], False),
                (prefix[::2], True),
                (~prefix[::2], True),
            )
        ]
        diff = z[2] != new[2]
        switches[key] = counts(
            new[14],
            new[4],
            prefix & diff,
            ~prefix & diff,
            z[3] != new[3],
            z[6] != new[6],
            z[11] != new[11],
            (z[11] != new[11]) & ~req,
            z[9] != new[9],
            z[10] != new[10],
        )
    test = (~prefix) & (np.arange(2 * n) < n // 2)
    decisions = {}
    for key, obj in trace.items():
        mask = test & new[14]
        ids = obj[2][mask]
        focus = np.bincount(ids, minlength=3).tolist()
        if key in ("memory", "direct", "floor"):
            assert len(set(ids)) == min(3, len(ids))
        decisions[key] = [
            focus,
            int((ids != new[2][mask]).sum()),
            int(((obj[2] != new[2]) & ~prefix & ~test).sum()),
        ]
    z = new[19][~prefix]
    truth = assignment(seed, k, child)
    assert sum(map(sum, (new[12][2], new[12][3], new[12][5]))) == int(new[14].sum())
    return {
        "decisions": decisions,
        "work": new[23][:4].tolist(),
        "regime": assign(seed, k),
        "paths": rows,
        "phases": phases,
        "switches": switches,
        "channel": [
            round(float(t) * 1e6) for t in (z.mean(), (z**2).mean(), z.mean(), z.std())
        ],
        "truth": truth,
        "diagnostic": {
            key: item[12]
            for key, item in trace.items()
            if key == "memory" or key in OTHER
        },
        "changes": {key: contrast(obs["memory"][:3], v[:3]) for key, v in obs.items()},
        "versus_old": {key: contrast(v[:3], obs["old"][:3]) for key, v in obs.items()},
    }


def batch(seed):
    trained = a.train(seed)
    model = a.unpack(trained["params"])
    b, report, _ = develop(seed, model)
    data = [trial(seed + 100 * k, k, 256, (*model, b)) for k in range(8)]
    return [data, trained["quality"], report]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
