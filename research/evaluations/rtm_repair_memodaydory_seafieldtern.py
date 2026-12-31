"""Run separate live policies to identify the convention of a transferred bundle."""

import json

import numpy as np
from rtm_repair_memodaydory_fairmistowl import (
    a,
    assignment,
    certify,
    collect,
    fingerprint,
    h,
    m,
    own,
    prior,
    q,
    r,
    start,
    update,
    x,
)
from rtm_repair_memodaydory_silverfirchat import info

SEEDS = range(291101001, 291101009)
TICKS = (5, 9, 13, 17, 21)


def gain(weights, prob):
    joint = np.stack([prob, 1 - prob], axis=1) * weights[:, None]
    norm = joint.sum(0)
    assert norm.min() > 0 and abs(norm.sum() - 1) < 1e-10
    return float(norm @ np.square(joint[0] / norm - weights[0]))


def choose(tag, n, bits, p, current, pre, masks):
    if n not in TICKS or tag == "greedy":
        return x.select(p)
    pair = (bits[:2].index(bits[2]), 2)
    if tag == "instant":
        return pair[info.first(p.sum(0).max(2).sum(1)[list(pair)])]
    states, weights, _ = current

    def value(i):
        ev = pre[2][:, i, 0].sum(2)
        obs = m.expand(np.stack([ev, q.swap(ev, masks[i])]))
        prob = (np.stack(states[:2]) * obs).sum((1, 2, 3, 4))
        return gain(weights, prob)

    scores = np.array([value(i) for i in pair])
    return pair[info.first(-scores if tag == "low" else scores)]


def online(events, archive, flag, coef, tag):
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
        i = choose(tag, n, event[3], p, current, pre, masks)
        assert abs(p - alt).max() < 1e-10 and i == choose(
            tag, n, event[3], alt, external, pre, masks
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


def run(seed, k, kind, interrupt, coef, corrupt):
    paths = {}
    for tag in ("memory", "low", "instant", "greedy"):
        stream = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(stream, k % 2, corrupt)
        entries, trust = online(stream, archive, k % 2, coef, tag)
        paths[tag] = (archive, logs, entries, trust)
    own.grade(
        [
            logs + [(v[0], v[3]) for v in entries]
            for _, logs, entries, _ in paths.values()
        ]
    )
    labels = r.truth_after(seed, k, kind, seed)[4:]
    first = paths["memory"][2]
    damages, curves, choices, loss = {}, {}, {}, {}
    for tag, (archive, _, entries, trust) in paths.items():
        assert trust[0] == paths["memory"][3][0]
        if tag != "greedy":
            assert all(entries[j][0][6] == first[j][0][6] for j in range(0, 20, 4))
        for v in entries:
            v[3]["oracle"] = v[3]["invert" if corrupt else "retain"]
        damages[tag] = certify(archive, entries, coef, corrupt)
        curves[tag] = trust
        choices[tag] = [int(entries[j][0][2] == 2) for j in range(0, 20, 4)]
        loss[tag] = [
            float(np.square(v[4] - np.eye(10)[t]).sum())
            for t, v in zip(labels, entries, strict=True)
        ]
    routes = {tag: (0, tag) for tag in first[0][3]}
    routes.update({tag: (j, "memory") for j, tag in enumerate(paths) if j})
    records = [
        q.v.c.record([(e[0], e[3]) for e in vs], routes, False, n)
        for n, vs in enumerate(zip(*(o[2] for o in paths.values()), strict=True))
    ]

    def part(rows):
        return q.a.summary(rows, tuple(routes))

    out = part(records)
    out.update(
        kind=kind,
        interrupt=interrupt,
        damage=damages["memory"],
        damages=damages,
        loss=loss,
        trust=curves["memory"],
        curves=curves,
        corrupt=corrupt,
        checks=[part(records[j : j + 1]) for j in range(0, 20, 4)],
        blocks=[part(records[j : j + 4]) for j in range(0, 20, 4)],
        choices=choices,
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
