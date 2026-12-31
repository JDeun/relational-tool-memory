"""Separate the causal effect of one directional choice from later action changes."""

import json

import numpy as np
import rtm_repair_memodaydory_birchsealfinch as c
from rtm_repair_memodaydory_birchsealfinch import a, b, e, g, h, u, w

SEEDS = range(262901001, 262901005)
WINDOWS = ("prior", "pulse", "next1", "next2", "next3", "tail")


def intervention(method):
    at = None

    def select(st, signs, cfg, tabs, bits, pool):
        nonlocal at
        n = len(signs)
        if at is not None:
            i = n % 3
        else:

            def decide(x):
                return w.choose(
                    x,
                    signs,
                    cfg,
                    tabs,
                    bits,
                    pool,
                    "full" if method == "full" else "memory",
                )[0]

            i = decide(st)
            if n <= 20 and c.overlap(pool) and i < 2:
                cut = c.product(st)
                c.check(st, cut, tabs, pool)
                j = decide(cut)
                if j < 2 and i != j:
                    assert bits[i] != bits[j] and np.array_equal(tabs[i], tabs[j])
                    at = n
                    if method == "analytic":
                        i = j
        idx = 0 if at is None else min(n - at + 1, 5)
        return i, {
            name: int(k == idx) for k, name in enumerate(WINDOWS)
        } if method == "memory" else {}

    return select


def score(streams, arms, control, seed, k):
    assert all(len(stream) == 24 for stream in streams)
    pairs = []
    changed = False
    for frames in zip(*streams, strict=True):
        hits, ids, answers, diag = {}, {}, {}, {}
        truth = []
        for row, methods, extras in frames:
            board, s, i, _, out, _, _, _ = row
            assert board == frames[0][0][0] and s.scout == frames[0][0][1].scout
            assert s.calls["same"][0] == frames[0][0][1].calls["same"][0]
            assert len(s.calls) == 1 and len(s.calls["same"]) == 2
            assert not answers.keys() & methods.keys()
            ans = {name: out[index] for name, index in methods.items()}
            grade = s.grade({**ans, **dict(enumerate(out))})
            target = [j for j in range(len(out)) if all(grade[j])]
            assert len(target) == 1
            truth.append(out[target[0]])
            for name, q in ans.items():
                hits[name] = grade[name]
                ids[name] = i
                answers[name] = q
            diag.update(extras)
        assert set(answers) == set(arms) and answers["memory"] == answers["direct"]
        diverged = ids["memory"] != ids[control]
        first = diverged and not changed
        moved = truth[0] != truth[1]
        if not changed:
            assert not moved
        diff = int(all(hits["memory"])) - int(all(hits[control]))
        diag.update(
            first=int(first),
            later=int(changed),
            changed=int(moved),
            firstgain=int(first) * diff,
            latergain=int(changed) * diff,
            movedgain=int(moved) * diff,
            stablegain=int(not moved) * diff,
            dirchange=int(frames[0][0][6] != frames[1][0][6]),
        )
        assert int(diverged) == diag["pulse"] and not (first and moved)
        if diverged:
            assert np.array_equal(frames[0][0][7], frames[1][0][7])
            assert (
                answers["memory"] == answers["analytic"] and not moved and not changed
            )
        for label in WINDOWS:
            diag[label + "gain"] = diag[label] * diff
            diag[label + "moved"] = diag[label] * int(moved)
            diag[label + "fix"] = diag[label] * int(diff == 1)
            diag[label + "loss"] = diag[label] * int(diff == -1)
        changed |= diverged
        pairs.append((hits, ids, answers, diag))
    return g.r.summarize(pairs, arms, g.r.split(seed, 4, k))


def compare(seed, k, counts, tables, widths, policy=intervention):
    logs = [
        b.collect(seed, 4, k, counts, tables, policy(t))
        for t in ("memory", "analytic", "full")
    ]
    x, y, z = e.h.sessions(logs, widths, ("separate",))
    h.annotate(x, logs[0][0], widths)
    for (row, ids, _), (other, ref, _) in zip(x, z, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    for items, _ in logs[:2]:
        clean, _ = u.restore(items)
        ext = u.expanded()
        signs = []
        for n, (row, (_, state)) in enumerate(zip(items, clean, strict=True)):
            assert np.max(abs(state - u.compress(ext, n))) < 1e-12
            signs.append(row[6])
            ext = u.external(ext, row[3].sum(1), signs)
    return score([x, y, z], c.ARMS, "analytic", seed, k)


def batch(seed):
    params = b.fit(seed)
    return [compare(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
