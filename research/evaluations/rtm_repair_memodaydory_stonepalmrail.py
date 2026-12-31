"""Matched single check, followed by common requests or autonomous decisions."""

import json

import numpy as np
from rtm_repair_memodaydory_seafieldtern import (
    TICKS,
    a,
    assignment,
    certify,
    collect,
    fingerprint,
    gain,
    h,
    info,
    m,
    own,
    prior,
    q,
    start,
    update,
    x,
)

SEEDS = range(292301001, 292301009)


class Policy:
    def __init__(self, tick, plan, other):
        self.tick, self.plan, self.other = tick, plan, other
        self.margin = None

    def __call__(self, n, bits, p, current, pre, masks):
        delta = n - self.tick
        if self.plan is not None and 0 < delta <= 3:
            return self.plan[delta - 1]
        if delta != 0:
            return x.select(p)
        pair = (bits[:2].index(bits[2]), 2)
        states, w, _ = current

        def score(i):
            ev = pre[2][:, i, 0].sum(2)
            obs = m.expand(np.stack([ev, q.swap(ev, masks[i])]))
            prob = (np.stack(states[:2]) * obs).sum((1, 2, 3, 4))
            return gain(w, prob)

        scores = [score(i) for i in pair]
        gap = scores[1] - scores[0]
        if self.margin is None:
            self.margin = gap
        else:
            assert abs(gap - self.margin) < 1e-10
        return pair[info.first(scores) ^ self.other]


def online(events, archive, flag, coef, policy):
    current = start(archive, coef)
    external = start(archive, coef, True)
    trust = [float(current[1][0])]
    law = x.law(flag)
    entries = []
    for event in events:
        s = prior(*current[:2])
        gm = m.marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        alt = x.forecast(m.marginal(prior(*external[:2])), masks, pre[2], pre[4])
        n = len(entries) + 5
        i = policy(n, event[3], p, current, pre, masks)
        assert abs(p - alt).max() < 1e-10 and i == policy(
            n, event[3], alt, external, pre, masks
        )
        row, known = q.tools.observe(event, pre, i)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[i]
        current, pred, group = update(*current, row, mask, pack, coef)
        external, _, _ = update(*external, row, mask, pack, coef, True)
        assert abs(np.stack(current[0]) - np.stack(external[0])).max() < 1e-10
        assert abs(current[1] - external[1]).max() < 1e-10
        pred["direct"] = own.answer(alt, i, row[7][1])
        assert abs(pred["memory"] - pred["direct"]).max() < 1e-10 and q.rank(
            pred["memory"]
        ) == q.rank(pred["direct"])
        entries.append(
            (row, mask, pack, pred, group, fingerprint(current, pred["memory"]))
        )
        trust.append(float(current[1][0]))
    return entries, trust


def skip(entries, trust, j):
    w0 = trust[j]
    w1 = trust[j + 1]
    assert 0 < w0 < 1 and 0 < w1 < 1
    changes = []
    for n in range(j, j + 4):
        pred = entries[n][3]
        t = trust[n + 1]
        left = t * w0 * (1 - w1)
        right = (1 - t) * (1 - w0) * w1
        alt = left / (left + right)
        if n == j:
            assert abs(alt - w0) < 1e-10
        pred["skip"] = alt * pred["retain"] + (1 - alt) * pred["invert"]
        diff = q.rank(pred["retain"]) != q.rank(pred["invert"])
        moved = q.rank(pred["memory"]) != q.rank(pred["skip"])
        assert not moved or diff
        changes.append([int(diff), int(moved)])
    return changes


def run(seed, k, kind, interrupt, coef, corrupt):
    tick = int(a.stream(seed, 131, k).choice(TICKS))
    j = tick - 5
    plan = a.stream(seed, 132, k).integers(3, size=3).tolist()
    tags = ("memory", "other", "free", "reverse")
    paths = []
    for z in range(4):
        stream = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(stream, k % 2, corrupt)
        policy = Policy(tick, plan if z < 2 else None, z % 2)
        entries, trust = online(stream, archive, k % 2, coef, policy)
        paths.append(
            (archive, logs, entries, trust, policy.margin, skip(entries, trust, j))
        )
    first = paths[0][2]
    gap = paths[0][4]
    for z, (_, _, entries, trust, g, _) in enumerate(paths):
        assert g == gap and trust[: j + 1] == paths[0][3][: j + 1]
        for t in range(j):
            assert entries[t][-1] == first[t][-1] and entries[t][0][2] == first[t][0][2]
            assert entries[t][0][7] == first[t][0][7]
        assert entries[j][0][6] == first[j][0][6]
        assert (entries[j][0][2] != first[j][0][2]) == bool(z % 2)
        assert entries[j][-1] == paths[z % 2][2][j][-1]
        if z < 2:
            for t, target in enumerate(plan, j + 1):
                row = entries[t][0]
                assert (
                    row[2] == target
                    and row[6] == first[t][0][6]
                    and row[7] == first[t][0][7]
                )
    own.grade(
        [logs + [(v[0], v[3]) for v in entries] for _, logs, entries, *_ in paths]
    )
    damage = []
    for archive, _, entries, *_ in paths:
        for v in entries:
            v[3]["oracle"] = v[3]["invert" if corrupt else "retain"]
        damage.append(certify(archive, entries, coef, corrupt))
    routes = {tag: (i, "memory") for i, tag in enumerate(tags)}
    routes["direct"] = (0, "direct")
    routes.update({tag + "_skip": (i, "skip") for i, tag in enumerate(tags)})
    rows = [
        q.v.c.record([(p[2][t][0], p[2][t][3]) for p in paths], routes, False, t)
        for t in range(j, j + 4)
    ]

    def part(items):
        return q.a.summary(items, tuple(routes))

    out = part(rows)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        tick=tick,
        margin=gap,
        damage=damage,
        now=part(rows[:1]),
        future=part(rows[1:]),
        trust=[p[3][j : j + 5] for p in paths],
        changes=[p[5] for p in paths],
    )
    return out


def batch(first, i, coef):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    models = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, models[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
