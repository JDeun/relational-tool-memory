"""Test a prefix-conditioned direction channel apart from the tool input policy."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_mistpinejay as a
from rtm_repair_memodaydory_fieldashswift import contrast, h, m, q, s, train, unpack
from rtm_repair_memodaydory_granitepondtern import fresh

SEEDS = range(241901001, 241901005)
ARMS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "old",
    "hold",
    "output",
    "fixed",
    "action",
    "zero",
    "opposite",
    "uniform",
    "negative",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 58).permutation(4)[k // 2]) if k % 2 else 4


def posterior(logs):
    p = np.exp(logs - logs.max())
    p /= p.sum()
    return np.array([p @ a.GRID, p @ (a.GRID**2)])


def likelihood(st, trained, first, reply, check):
    w, _, _, rows, _ = st
    ids = np.flatnonzero(first < 3)
    if not len(ids) or not w.d.any():
        return np.zeros((0, 5))
    inv = s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    idx = first[ids], ids
    plus, minus = rows[1][idx], inv[1][idx]
    intercept, slope = (plus + minus) * 0.5, (plus - minus) * 0.5
    log = np.log1p(reply[ids, None] * (intercept[:, None] + slope[:, None] * a.GRID))
    if check:
        ref, _ = a.moments(w, trained[0], first, reply, first < 3, check=True)
        absent = ~np.repeat((first < 3).reshape(-1, 2).any(1), 2)
        np.testing.assert_allclose(
            ref[absent], posterior(log.sum(0))[0], atol=1e-11, rtol=0
        )
    return log


def estimate(st, trained, arm, model, state):
    return np.full_like(st[0].d, state[0])


def static(st, trained, arm, model):
    return st[-1]


def waves(job, trained, st, early, arm, check, model, choose, adapt, extra):
    w, u, p, rows, loc = st
    prefix = np.arange(len(loc)) // 2 % 2 == 0
    use = prefix & early
    if arm == "old":
        ctx, v, wt, _ = a.observe(job, trained, st, early, arm, check)
        return ctx, v, wt, use
    first = np.where(use, choose(st, trained, arm, model), 3)
    y1 = copy(job).ask(first)
    log = likelihood(st, trained, first, y1, check)
    logs = log.sum(0)
    state = posterior(logs)
    scale = adapt(st, trained, arm, model, state)
    apply = np.where(prefix, 1.0, scale)
    revised = s.a.h.channel(w._replace(d=w.d * apply), trained[0], "memory")
    if check:
        # Withdraw the first observed event and replay it from the stored transcript.
        restored = log[1:].sum(0) + log[:1].sum(0)
        np.testing.assert_allclose(restored, logs, atol=1e-11, rtol=0)
        if len(log):
            np.testing.assert_allclose(
                logs - log[0], log[1:].sum(0), atol=1e-11, rtol=0
            )
        np.testing.assert_array_equal(log.copy().sum(0), logs)
        again = adapt(st, trained, arm, model, posterior(log.copy().sum(0)))
        np.testing.assert_array_equal(again, scale)
        for x, z in zip(rows, revised, strict=True):
            np.testing.assert_array_equal(x[..., prefix], z[..., prefix])
    if arm in ("hold", "fixed"):
        selection = loc
    else:
        selection = s.i.m.b.pick(s.d.score(revised, u, p, trained[1][2].kernel))
    second = np.where(early & ~prefix, selection, 3)
    y2 = job.ask(second)
    assert not ((first < 3) & (second < 3)).any()
    assert not y1[~use].any() and not y2[prefix].any()
    act = np.minimum(first, second)
    y = y1 + y2
    x = job.reveal()
    v = s.view(x, u, p)
    if arm in ("fixed", "action", "output"):
        apply = np.ones_like(w.d)
        revised = rows
    elif arm in ("zero", "opposite"):
        apply = np.where(prefix, 1.0, 0.0 if arm == "zero" else -1.0)
        revised = s.a.h.channel(w._replace(d=w.d * apply), trained[0], "memory")
    if arm in ("expanded", "external") or check:
        pos = m.weights(w, trained[0], act, y)
        neg = m.weights(w._replace(d=-w.d), trained[0], act, y)
        mixture = 0.5 * ((1.0 + apply) * pos + (1.0 - apply) * neg)
    if arm in ("expanded", "external"):
        wt = mixture
    else:
        wt = s.a.c.weights(revised, np.minimum(act, 2), y)
    if check:
        np.testing.assert_allclose(wt, mixture, atol=2e-12, rtol=0)
        wt0 = s.a.c.weights(rows, np.minimum(act, 2), y)
        np.testing.assert_array_equal(
            np.asarray(wt)[:, prefix], np.asarray(wt0)[:, prefix]
        )
    if extra is not None:
        extra.extend([logs, scale, selection])
    parts = s.a.f.channels(v, trained[1][2])
    return (w, act, y, x, parts), v, wt, use


def episode(
    seed,
    k,
    n,
    trained,
    settings,
    policy,
    arm,
    check=False,
    trace=None,
    link=None,
    details=None,
    model=None,
    choose=static,
    adapt=estimate,
    assign=shifted,
):
    extras = []
    tasks = []

    def intake(job, t, st, early, _, verify):
        if details is not None:
            tasks.append(job)
        return waves(
            job,
            t,
            st,
            early,
            arm,
            verify,
            model,
            choose,
            adapt,
            extras if details is not None else None,
        )

    route = arm if arm in ARMS and arm not in ("action", "fixed") else "memory"
    result = a.episode(
        seed,
        k,
        n,
        trained,
        settings,
        policy,
        route,
        check,
        trace,
        link,
        details,
        intake,
        assign,
    )
    if details is not None:
        # Scoring begins only after the final restore. Regenerate the scoring table here.
        target = h.target(tasks[0], seed, m.table(seed, k)[1])
        details.append(link[6] == target)
        link.append(extras)
    return result


def trial(seed, k, n, model, arms=ARMS, run=episode, assign=shifted):
    rows, obs, trace = {}, {}, {}
    for arm in arms:
        link, detail = [], []
        rows[arm] = run(seed, k, n, *model, arm, True, link=link, details=detail)[0]
        trace[arm], obs[arm] = link, detail
    a.audit(rows)
    base, new = trace["old"], trace["memory"]
    prefix = np.arange(n * 2) // 2 % 2 == 0
    req = new[5]
    assert np.array_equal(req[::2], req[1::2])
    for arm, z in trace.items():
        for j in (0, 1, 4, 5, 7, 13, 14, 16, 18, 21, 22):
            np.testing.assert_array_equal(z[j], base[j], err_msg=f"{arm} shared {j}")
        assert rows[arm][1][:8] == rows["old"][1][:8]
        assert rows[arm][1][11:] == rows["old"][1][11:]
        np.testing.assert_array_equal(z[3][z[2] == base[2]], base[3][z[2] == base[2]])
        assert not np.any((z[2] != base[2]) & ~base[14])
        same = np.repeat((z[2] == new[2]).reshape(-1, 2).all(1), 2)
        np.testing.assert_array_equal(z[6][prefix & same], new[6][prefix & same])
        assert np.array_equal(z[11][~req], z[6][~req])
        if arm in (
            "fixed",
            "hold",
            "action",
            "memory",
            "expanded",
            "external",
            "direct",
            "output",
        ):
            assert np.array_equal(z[24][0], new[24][0])
            for j in (2, 3, 8, 10, 15):
                assert np.array_equal(
                    z[j], trace["fixed" if arm in ("hold", "fixed") else "memory"][j]
                )
            np.testing.assert_array_equal(z[19], new[19])
            if arm in ("hold", "action", "fixed"):
                np.testing.assert_array_equal(z[6][prefix], new[6][prefix])
        if not k % 2:
            np.testing.assert_array_equal(z[6], base[6])
    for left, right in (("memory", "action"), ("hold", "fixed")):
        np.testing.assert_array_equal(trace[left][11][req], trace[right][11][req])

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
    if not k % 2:
        np.testing.assert_array_equal(new[11], base[11])
    work = new[23].tolist()
    assert work[0] <= work[1] <= work[2] and trace["expanded"][23][1] == work[2]
    z = new[24][1][~prefix]
    return {
        "work": work,
        "regime": assign(seed, k),
        "paths": rows,
        "phases": phases,
        "switches": switches,
        "channel": [
            round(float(t) * 1e6) for t in (*posterior(new[24][0]), z.mean(), z.std())
        ],
        "changes": {key: contrast(obs["memory"][:3], v[:3]) for key, v in obs.items()},
        "versus_old": {key: contrast(v[:3], obs["old"][:3]) for key, v in obs.items()},
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
