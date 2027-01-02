"""Hold completed requests fixed and vary the time of the evidence update."""

import json

import numpy as np
import rtm_repair_memodaydory_fairmistowl as transfer
from rtm_repair_memodaydory_fairmistowl import (
    a,
    assignment,
    certify,
    collect,
    h,
    m,
    online,
    own,
    q,
    r,
    x,
)

SEEDS = range(290901001, 290901009)


def combine(w, likelihood):
    mass = w * likelihood
    assert mass.sum() > 0
    return mass / mass.sum()


def contrasts(archive, entries, coef, trust):
    state = transfer.start(archive, coef)
    fixed = state[1].copy()
    recent = np.array([0.5, 0.5])
    fresh = [0.5]
    for n, (row, mask, pack, pred, _, _) in enumerate(entries):
        prev = state[1].copy()
        obs = m.expand(transfer.d.like(row, mask))
        ev = np.array([(z * obs).sum() for z in state[0][:2]])
        fresh_weight = combine(recent, ev)
        recent = fresh_weight
        fresh.append(float(recent[0]))
        assert abs(trust[n] - prev[0]) < 1e-12
        state, check, _ = transfer.update(*state, row, mask, pack, coef)
        assert np.array_equal(check["memory"], pred["memory"])
        for key, w in {
            "frozen": fixed,
            "one": combine(fixed, ev),
            "recent": recent,
            "prior": prev,
            "full": combine(prev, ev),
        }.items():
            p = w[0] * pred["retain"] + w[1] * pred["invert"]
            if key == "full":
                assert abs(p - pred["memory"]).max() < 1e-10
            else:
                pred[key] = p
        assert abs(trust[n + 1] - state[1][0]) < 1e-12
    return fresh


def run(seed, k, kind, interrupt, coef, corrupt):
    stream = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(stream, k % 2, corrupt)
    entries, trust = online(stream, archive, k % 2, coef)
    fresh = contrasts(archive, entries, coef, trust)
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
        fresh=fresh,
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
