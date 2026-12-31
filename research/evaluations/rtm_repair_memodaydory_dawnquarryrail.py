"""Compare predictive evidence for four leave-one-record-out transitions."""

import json

import numpy as np
from rtm_repair_memodaydory_maplehilltern import (
    Filter,
    a,
    classify,
    d,
    damage,
    grade,
    h,
    live,
    m,
    mix,
    q,
    read,
    transfer,
    variant,
    x,
)
from rtm_repair_memodaydory_tealpondpipit import flip_records

SEEDS = range(298501001, 298501009)


def omit(z, j):
    return [(np.ones_like(t) if i == j else t, y, b) for i, (t, y, b) in enumerate(z)]


def select(log):
    i = int(np.argmax(log[1:])) + 1
    return i if log[i] >= log[0] + np.log(1.1) else 0


def replay(archive, entries, coef, random, certain=False, verify=False):
    bank = [
        Filter(omit(archive, j), coef, "once", certain, verify) for j in range(-1, 4)
    ]
    log = np.zeros(5)
    trace = []
    picks = []
    results = []
    stuck = 0
    error = 0.0
    for row, mask, pack, pre, _ in entries:
        obs = d.like(row, mask)
        chosen = select(log)
        picks.append(chosen)
        stuck = stuck or chosen
        mass = [s.prior() * obs for s in bank]
        weights = np.exp(log - log.max()) * np.array([4, 1, 1, 1, 1])
        joint = mix(weights, mass)
        answers = [read(s.advance([obs], row[6]), mask, pack) for s in bank]
        z = mass[chosen]
        ref = read(z / z.sum(), mask, pack)
        current = answers[chosen]
        error = max(error, float(abs(ref - current).max()), *(s.err for s in bank))
        assert q.rank(ref) == q.rank(current) and error < 1e-10
        log += np.log([p.sum() for p in mass])
        results.append(
            {
                "memory": current,
                "direct": ref,
                "once": answers[0],
                "discard": pre["memory"],
                "soft": read(joint / joint.sum(), mask, pack),
                "stuck": answers[stuck],
                "random": answers[random],
            }
        )
        trace.append(
            (
                tuple(s.snapshot(ans) for s, ans in zip(bank, answers, strict=True)),
                log.tobytes(),
                chosen,
                stuck,
                current.tobytes(),
            )
        )
    return results, trace, picks, log, error


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, flips)
    entries, err = live(events, archive, k % 2, coef, "discard")
    j = 1 + int(a.stream(seed, 139, k).integers(4))
    z, before, picks, log, eps = replay(archive, entries, coef, j, verify=True)
    original = [(*v[:3], answers, v[4]) for v, answers in zip(entries, z, strict=True)]
    out = grade({"memory": (archive, logs, original)})
    fixed = flip_records(archive, flips)
    good = replay(fixed, entries, coef, j, True)[1]
    assert (
        before == replay(archive, entries, coef, j)[1]
        and good == replay(fixed, entries, coef, j, True)[1]
    )
    revised = sum(
        q.rank(np.frombuffer(l[-1])) != q.rank(np.frombuffer(r[-1]))
        for l, r in zip(before, good, strict=True)
    )
    start = next((i for i in range(1, 20) if picks[i - 1] and not picks[i]), 20)
    tally = np.zeros((2, 5), int)
    for i, (row, _, _, pred, _) in enumerate(original):
        scores = [
            1,
            *(
                int(row[4][q.rank(pred[t])] == row[1].checked)
                for t in ("memory", "once", "stuck", "random")
            ),
        ]
        if picks[i]:
            tally[0] += scores
        if i >= start:
            tally[1] += scores
    top = int(np.argmax(log[1:]))
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(eps, err),
        revised=revised,
        picks=picks,
        tally=tally.tolist(),
        top=top,
        correct=bool(flips[top]) if sum(flips) == 1 else None,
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
            damage(first + i, k, variant(first, k, i)),
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, fit[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
