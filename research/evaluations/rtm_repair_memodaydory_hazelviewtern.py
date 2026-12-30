"""Matched-cell intervention contrast with two competing directional objectives."""

import json

import numpy as np
import rtm_repair_memodaydory_paleridgefinch as e
from rtm_repair_memodaydory_elmcrestjay import r
from rtm_repair_memodaydory_paleridgefinch import (
    ARMS,
    a,
    d,
    evaluate,
    f,
    final_score,
    g,
)

SEEDS = range(257101001, 257101005)


def fixed(state, small, signs, curve, style, tabs, bits, pool, diagnose=False):
    cell = f.rank(g.value(tabs, np.array([0.5, 0.5]), pool))
    if cell == 2:
        return 2
    if diagnose:
        score = np.array(
            [e.information(state, small, signs, tabs[i], bits[i]) for i in range(2)]
        )
        if abs(score[0] - score[1]) > f.EPS:
            return f.rank(score)
    return f.rank(d.expected(state, small, signs, curve, tabs, bits, pool)[:2])


def diagnose(*args):
    return fixed(*args, diagnose=True)


def compare(streams, arms, control, seed, k):
    assert all(len(stream) == 24 for stream in streams)
    pairs = []
    earlier = [False, False]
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
        cells = [row[0].options[row[2]].cell for row, _, _ in frames]
        assert len(set(cells)) == 1
        for idx, (info, task, tag) in enumerate(
            (("memory", "value", "R"), ("analytic", "valuefull", "D"))
        ):
            l, r0 = frames[idx][0], frames[idx + 2][0]
            gap = l[6] != r0[6]
            gain = int(all(hits[info])) - int(all(hits[task]))
            if not earlier[idx]:
                assert truth[idx] == truth[idx + 2]
                assert np.array_equal(l[7], r0[7])
                assert gain == 0
            diag["begin" + tag] = int(gap and not earlier[idx])
            diag["after" + tag] = int(earlier[idx])
            diag["gain" + tag] = gain * int(earlier[idx])
            diag["shift" + tag] = int(truth[idx] != truth[idx + 2])
            earlier[idx] |= gap
        changed |= diverged
        pairs.append((hits, ids, answers, diag))
    return r.summarize(pairs, arms, r.split(seed, 4, k))


def validate(seed, k, counts, curves, widths):
    logs = [
        d.collect(seed, k, counts, curves, tag, selector=policy)
        for policy in (diagnose, fixed)
        for tag in ("memory", "analytic")
    ]
    sessions = [
        d.crossed(logs[0], widths, True),
        d.crossed(logs[1], widths, False),
        evaluate(logs[2], widths, True),
        evaluate(logs[3], widths, False),
    ]
    predictions = {
        name + suffix: final_score(trace, small)
        for name, trace in zip(("infoR", "infoD", "taskR", "taskD"), logs, strict=True)
        for suffix, small in (("R", True), ("D", False))
    }
    assert all(not row[1].done for trace in logs for row in trace)
    for n, (_, _, diag) in enumerate(sessions[0]):
        for name, p in predictions.items():
            diag[name] = round(1e9 * (p - int(k >= 4)) ** 2) if n == 23 else 0
            diag[name + "hit"] = (
                int((p - 0.5) * (2 * int(k >= 4) - 1) > 1e-12) if n == 23 else 0
            )
        diag.update(
            infochange=int(logs[0][n][2] != logs[2][n][2]),
            fullchange=int(logs[1][n][2] != logs[3][n][2]),
        )
    return compare(sessions, ARMS, "analytic", seed, k)


def batch(seed):
    params = d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
