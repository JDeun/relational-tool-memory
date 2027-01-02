"""Post-commit replay and grouped evaluation, never invoked by selection."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_probe_exact as exact
import rtm_repair_memodaydory_probe_policy as policy
import rtm_repair_memodaydory_probe_run as run


def check(value, reason):
    if not value:
        raise ValueError(reason)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def replay(stored, recomputed):
    check(stored.keys() == recomputed.keys(), "Missing field")
    for k, v in stored.items():
        check(same(v, recomputed[k]), "Replay mismatch: " + k)


def verify_policy(p, y, w, computed):
    trees, leaves, prior = computed
    check(
        np.array_equal(trees[0], trees[-1]) and np.array_equal(leaves[0], leaves[-1]),
        "Direct control differs",
    )
    score = exact.plans(p, y, w)
    check(
        len(score) == 80 and min(score.values()) == score[tuple(trees[0])],
        "Tree not optimal",
    )
    check(
        min(c for (_, i, j), c in score.items() if i == j) == score[tuple(trees[1])],
        "Fixed plan not optimal",
    )
    total, pos = exact.summarize(p, y, w, ())
    check(tuple(prior) == (total, *pos), "Prior mismatch")
    for (a, b, c), leaf in zip(trees, leaves, strict=True):
        for x in (0, 1):
            for z in (0, 1):
                m, pos = exact.summarize(p, y, w, ((a, x), (c if x else b, z)))
                check(tuple(leaf[x, z]) == (m, *pos), "Leaf mismatch")


def revisions(mem):
    p = mem["singles"]
    y = run.relation(mem["doublets"])
    report = []
    for i in range(len(run.TRAIN)):
        changed = np.zeros(3, dtype=int)
        changed_counts = changed.copy()
        adaptive = 0
        strict = 0
        for old, hist in enumerate(mem["history"][i]):
            original = tuple(mem[name][i, old] for name in ("trees", "leaves", "prior"))
            w = policy.frequency(p, hist)
            verify_policy(p, y, w, original)
            trees, leaves, _ = original
            adaptive += int(trees[0, 1] != trees[0, 2])
            risks = policy._error(leaves).sum(axis=(1, 2))
            strict += int(risks[0] < risks[1])
            first = hist[0]
            remove = np.all(p == first, axis=1).astype(np.int64)
            add = np.all(p == 1 - first, axis=1).astype(np.int64)
            check(int(remove.sum()) == int(add.sum()) == 1, "Unknown signature")
            current = w.copy()
            for j, (delta, events) in enumerate(
                (
                    (-remove, hist[1:]),
                    (add, np.vstack((1 - first, hist[1:]))),
                    (remove - add, hist),
                )
            ):
                current += delta
                fresh = policy.frequency(p, events)
                check(same(current, fresh), "Event count mismatch")
                update = policy.learn(p, y, current)
                full = policy.learn(p, y, fresh)
                verify_policy(p, y, current, update)
                for a, b in zip(update, full, strict=True):
                    check(same(a, b), "Rebuild mismatch")
                changed[j] += int(not np.array_equal(update[0][0], trees[0]))
                changed_counts[j] += int(not np.array_equal(update[1][0], leaves[0]))
                if j == 2:
                    check(
                        all(
                            np.array_equal(a, b)
                            for a, b in zip(original, update, strict=True)
                        ),
                        "Restoration failed",
                    )
        report.append(
            {
                "contexts": len(mem["history"][i]),
                "differentSecond": adaptive,
                "trainingStrictVsFixed": strict,
                "planChanges": changed.tolist(),
                "leafChanges": changed_counts.tolist(),
            }
        )
    return report


def compare(d):
    n = len(d)
    mean = float(np.mean(d))
    margin = float(1.96 * np.std(d, ddof=1) / np.sqrt(n))
    return {
        "delta": mean,
        "low": mean - margin,
        "high": mean + margin,
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
        "tied": int((d == 0).sum()),
    }


def evaluate(bits, truth, past, all_five):
    # Use half-points as integers, subtract before the per-environment mean.
    full = np.concatenate((bits, all_five[:, None, :]), axis=1)
    check(np.isin(full, (-1, 0, 1)).all(), "Invalid prediction")
    resp = full >= 0
    good = full == truth[:, None, :]
    points = np.where(resp, 2 * good, 1).sum(-1)
    scores = {}
    contrasts = {}
    for j, name in enumerate((*policy.ARMS, "allFive")):
        correct = int(good[:, j].sum())
        answered = int(resp[:, j].sum())
        scores[name] = {
            "halfUnits": int(points[:, j].sum()),
            "score": float(points[:, j].mean() / 10),
            "unanswered": truth.size - answered,
            "correct": correct,
            "answered": answered,
            "accuracy": correct / answered if answered else None,
        }
        if name not in ("adaptive", "direct", "allFive"):
            contrasts[name] = compare((points[:, 0] - points[:, j]) / 10)
    keep = bits[:, 0] == past
    flip = (~keep) & resp[:, 0]
    old_ok = past == truth
    return {
        "environments": len(truth),
        "scores": scores,
        "paired": contrasts,
        "passes": all(d["low"] > 0 for d in contrasts.values()),
        "reuse": int(keep.sum()),
        "reuseWrong": int((keep & ~old_ok).sum()),
        "reverse": int(flip.sum()),
        "gained": int((flip & ~old_ok).sum()),
        "lost": int((flip & old_ok).sum()),
        "oldWrongAbstained": int((~resp[:, 0] & ~old_ok).sum()),
        "changed": int((~old_ok).sum()),
        "perRelationCorrect": good[:, 0].sum(0).tolist(),
    }


def paired_limit(a, b, bits):
    delta = a != b
    check(not delta[:, [0, 1, 2, 4]].any(), "Unexpected interaction")
    pred = bits[:, 0]
    # Twice the combined number of errors on each changed decision is two.
    error = np.where(pred < 0, 2, 2 * ((pred != a).astype(int) + (pred != b)))
    check((error[delta] == 2).all(), "Paired error bound")
    return {
        "changedEnvironments": int(delta.any(1).sum()),
        "differentBits": int(delta.sum()),
        "pairedAccuracyCeiling": 1 - float(delta.sum()) / (2 * a.size),
        "abstainedOnChanged": int(((pred < 0) & delta).sum()),
    }


def confirm(mem, record, outputs):
    # Check all traces and their access counts against separately executed singles.
    tests = outputs["single"]
    check(same(tests[0], tests[2]), "Counterfactual changes the available probes")
    trace = record["traces"]
    ids = trace[..., 0]
    observed = trace[..., 1]
    check(
        np.isin(ids, np.arange(5)).all() and (ids[..., 0] != ids[..., 1]).all(),
        "Call budget",
    )
    expected = np.take_along_axis(tests[:2, ..., None, :], ids, axis=-1)
    check(same(observed, expected), "Not the actual observation")
    distinct = sum((ids == k).any(axis=(-1, -2)).astype(int) for k in range(5))
    check(np.array_equal(distinct, record["distinct"]), "Duplicate or unobserved calls")
    for name, axis in (("traces", -3), ("counts", -2), ("bits", -2)):
        a = record[name]
        check(
            same(a.take(0, axis=axis), a.take(len(policy.PLANS) - 1, axis=axis)),
            "Direct transcript mismatch",
        )
    check(same(record["bits"], policy.decide(record["counts"])), "Wrong prediction")
    check(
        np.array_equal(policy.signature(mem["singles"]), np.arange(32)),
        "Calibration ordering",
    )
    y = run.relation(mem["doublets"])
    all_five = y[policy.signature(tests)]
    truth = run.relation(outputs["combo"])
    check(same(all_five[:2], truth[:2]), "Unchanged parser differs from calibration")
    report = {}
    for k, key in enumerate(("base", "shift", "interaction")):
        results = []
        for i in range(len(run.TRAIN)):
            idx = k % 2, i
            old = record["past"][idx]
            bits = record["bits"][idx]
            summary = evaluate(bits, truth[k, i], y[old], all_five[k, i])
            summary["uniqueProbesAcrossPlans"] = int(distinct[idx].sum())
            if k == 2:
                summary["pairedLimit"] = paired_limit(truth[0, i], truth[2, i], bits)
            results.append(summary)
        report[key] = results
    return report


def audit(folder, seals):
    mem, record, outputs = run.load(folder, seals)
    replay(mem, run.memory())
    replay(record, run.choices(mem))
    replay(outputs, run.targets())
    stability = revisions(mem)
    results = confirm(mem, record, outputs)
    return {
        "registration": run.REG,
        "seals": list(seals),
        "restoration": stability,
        "summary": results,
        "passed": {k: all(r["passes"] for r in results[k]) for k in ("base", "shift")},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
