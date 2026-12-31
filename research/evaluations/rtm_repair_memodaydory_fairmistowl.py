"""Infer reliability of a transferred four-record bundle under a shared convention."""

import json

import numpy as np
import rtm_repair_memodaydory_silverfirchat as h
from rtm_repair_memodaydory_silverfirchat import a, d, m, q, r, x
from rtm_repair_memodaydory_springislewren import own

SEEDS = range(290701001, 290701009)


def assignment(first, k, n=8):
    return (a.stream(first, 130, k).permutation(n) < n // 2).tolist()


def collect(events, flag, corrupt, count=4):
    law = x.law(flag)
    archive, logs = [], []
    for _ in range(count):
        event = next(events)
        pre = q.tools.prepare(event, law, m.marginal(m.initial()).sum(0))
        row, _ = q.tools.observe(event, pre, 2)
        mask = q.bits(event)[2]
        likelihood = []
        for y in range(2):
            ev = pre[2][:, 2, y].sum(2)
            likelihood.append(m.expand(np.stack([ev, q.swap(ev, mask)])))
        assert abs(sum(likelihood) - 1).max() < 1e-10
        archive.append((np.stack(likelihood), int(row[7][1]) ^ int(corrupt), row[6]))
        logs.append((row, {}))
    return archive, logs


def start(archive, coef, mirror=False, certain=False):
    states = [m.initial() for _ in range(3)]
    weights = np.array([1.0, 0.0]) if certain else np.array([0.5, 0.5])
    signs = []
    for table, y, bit in archive:
        signs.append(bit)
        evidence = [table[y], table[1 - y], np.ones_like(table[0])]
        weights *= np.array(
            [(s * l).sum() for s, l in zip(states[:2], evidence[:2], strict=True)]
        )
        weights /= weights.sum()
        states = [
            m.external(s, l, d.match(signs), coef)
            if mirror
            else m.transition(s, l, d.match(signs), coef)[0]
            for s, l in zip(states, evidence, strict=True)
        ]
    return states, weights, signs


def prior(states, weights):
    return weights[0] * states[0] + weights[1] * states[1]


def update(states, weights, signs, row, mask, pack, coef, mirror=False):
    signs = [*signs, row[6]]
    obs = m.expand(d.like(row, mask))
    post = np.stack(states) * obs
    norms = post.sum((1, 2, 3, 4))
    weights = weights * norms[:2]
    weights = weights / weights.sum()
    post /= norms[:, None, None, None, None]
    belief = prior(post, weights)
    preds = [m.read(v, mask, pack) for v in post]
    ans = m.read(belief, mask, pack)
    new = [
        m.external(s, obs, d.match(signs), coef)
        if mirror
        else m.transition(s, obs, d.match(signs), coef)[0]
        for s in states
    ]
    return (
        (new, weights, signs),
        {
            "memory": ans,
            "retain": preds[0],
            "invert": preds[1],
            "discard": preds[2],
            "equal": (preds[0] + preds[1]) / 2,
        },
        m.marginal(belief).sum((0, 2)),
    )


def fingerprint(value, ans):
    states, w, signs = value
    return np.stack(states).tobytes(), w.tobytes(), tuple(signs), ans.tobytes()


def online(events, archive, flag, coef):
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
        i = x.select(p)
        assert i == x.select(alt) and abs(p - alt).max() < 1e-10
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


def certify(archive, entries, coef, corrupt):
    fixed = [(table, y ^ int(corrupt), bit) for table, y, bit in archive]

    def replay(source, certain):
        state = start(source, coef, certain=certain)
        log = []
        for row, mask, pack, pred, _, _ in entries:
            state, answers, _ = update(*state, row, mask, pack, coef)
            if certain:
                assert np.array_equal(answers["memory"], pred["oracle"])
            log.append(fingerprint(state, answers["memory"]))
        return log

    original = [v[-1] for v in entries]
    good = replay(fixed, True)
    assert replay(archive, False) == original and replay(fixed, True) == good
    return sum(q.rank(v[3]["memory"]) != q.rank(v[3]["oracle"]) for v in entries)


def run(seed, k, kind, interrupt, coef, corrupt):
    stream = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(stream, k % 2, corrupt)
    entries, trust = online(stream, archive, k % 2, coef)
    own.grade([logs + [(v[0], v[3]) for v in entries]])
    for v in entries:
        v[3]["oracle"] = v[3]["invert" if corrupt else "retain"]
    damage = certify(archive, entries, coef, corrupt)
    labels = r.truth_after(seed, k, kind, seed)[4:]
    loss = [
        float(np.square(v[4] - np.eye(10)[t]).sum())
        for t, v in zip(labels, entries, strict=True)
    ]
    routes = {tag: (0, tag) for tag in entries[0][3]}
    records = [
        q.v.c.record([(v[0], v[3])], routes, False, n) for n, v in enumerate(entries)
    ]

    def part(rows):
        return q.a.summary(rows, tuple(routes))

    out = part(records)
    out.update(
        kind=kind,
        interrupt=interrupt,
        damage=damage,
        loss={"memory": loss},
        trust=trust,
        corrupt=corrupt,
        checks=[part(records[j : j + 1]) for j in range(0, 20, 4)],
        blocks=[part(records[j : j + 4]) for j in range(0, 20, 4)],
        choices={"memory": [int(entries[j][0][2] == 2) for j in range(0, 20, 4)]},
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
