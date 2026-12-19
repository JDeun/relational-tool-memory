"""R5000–5002. Recompute the frozen policies request by request without moment matrices."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_transfer_game as t
import rtm_carry_online_budget_transfer_matrix as matrix

FIT = "c20f74018447a8ef33d2b544d73b7854d988cc8c7b9eb1202d5bccdbb7bcf966"
POLICIES = "27e751f4d0891e05adb2a548d916a6f5f52e4ecf6a46833f0f3de5c1f8d089ef"


def weights():
    meta, w, stamp = t.freeze()
    assert stamp == POLICIES
    p = t.path("5002-anchor-fit.json")
    assert t.sha(p) == FIT
    anchor = json.loads(p.read_text())["results"]
    result = {}
    for a in t.ARMS:
        for mode in t.MODES:
            for m in t.METHODS:
                group = {}
                for s in t.STAGES:
                    group["own-" + s] = w[s, a, mode, m][0]
                if m in ("relationOff", "linearized", "direct"):
                    for s in ("both", "later"):
                        group["swap-" + s] = w[s, a, mode, "internal"][0]
                group["anchor"] = np.array(anchor[a][mode][m][-1]["weights"])
                result[a, mode, m] = group
    assert sum(map(len, result.values())) == 228
    return meta["keys"], result


def score_one(p, act, obs, q, labels, tables, x, y, groups):
    # The two coordinates first interpolate along y, then x. The remaining
    # action weight always predicts p. Aggregate squared errors only afterwards.
    out = np.empty((len(tables), len(labels)))
    for i, w in enumerate(tables):
        pred = p.copy()
        for j in range(4):
            use = groups == j
            if not w[j].any() or not use.any():
                continue
            a, b, c, d = w[j].reshape(4, 2)
            u, v = x[use, None], y[use, None]
            move = (1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d)
            keep = 1 - move.sum(1)
            assert keep.min() >= -1e-13 and move.min() >= -1e-13
            pred[use] = keep * p[use] + (move * act[use]).sum(1)
        assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
        gain = q * ((obs - p) ** 2 - (obs - pred) ** 2)
        out[i] = [gain[mask].sum() / n for mask, n in labels]
    return out


def panel(i, doc, truth, masks, values, keys, rules):
    reply, _ = matrix.trial.forecast.inputs(i, doc)
    steps = doc["steps"]
    rows = {
        f"{a}/{mode}/{m}/{rule}": np.zeros(len(keys))
        for (a, mode, m), group in rules.items()
        for rule in group
    }
    counts = []
    for sched, name in enumerate(matrix.trial.forecast.SCHEDULES):
        w = doc["prob"][sched]
        first = doc["one"][sched]
        second = doc["two"][sched]
        short = values[1, :, sched]
        fast = np.clip(first + (short[1] - short[0]), 0, 1)
        # Include all assigned paths even when the change is exactly zero.
        h, f, k = np.where(
            (w[..., None] > 0) & (np.arange(64) >= (steps[:, 5] + 2)[:, None, None])
        )
        due = steps[h, 5] + 2
        read_at = np.where((steps[h, 6] > due) & (k >= steps[h, 6]), steps[h, 6], due)
        assert (read_at <= k).all()
        # Count available observation events now and at the time of the reply.
        later = (steps[h] <= k[:, None]).sum(1) > (steps[h] <= due[:, None]).sum(1)
        corrected = ((doc["flips"][h, f] >> 5) & 1).astype(bool)
        groups = 2 * corrected.astype(int) + later
        counts.append(np.bincount(groups, minlength=4).tolist())
        which = doc["indices"][(read_at > due).astype(int), sched, h, f]
        p = first[h, f, k]
        act = np.column_stack([second[h, f, k], fast[h, f, k]])
        obs = truth[h, k]
        q = w[h, f]
        labels = []
        pos = []
        for j, env in enumerate(("usual", "shifted")):
            for key, mask in masks.items():
                labels.append(
                    (mask[h, k] & (h // 128 == j), mask[128 * j : 128 * (j + 1)].sum())
                )
                pos.append(keys.index(f"{env}/{name}/{key}"))
        assert len(set(pos)) == 12
        for a, arm in enumerate(t.ARMS):
            for m, method in enumerate(t.METHODS):
                if method == "probability":
                    pr = reply[sched, h, f, read_at]
                    scalar = np.where(corrected, pr, 1 - pr)
                if method == "corrected":
                    scalar = corrected.astype(float)
                for mode in t.MODES:
                    group = rules[arm, mode, method]
                    total = 0
                    n = 5 if m < 6 else 1
                    for seed in range(n):
                        if m < 6:
                            x, y = (
                                (np.tanh(doc["signals"][a, seed, m, which]) + 1) * 0.5
                            ).T
                            if mode == "mean":
                                x = y = (x + y) * 0.5
                        else:
                            x = y = scalar
                        total += score_one(
                            p, act, obs, q, labels, list(group.values()), x, y, groups
                        )
                    for j, rule in enumerate(group):
                        rows[f"{arm}/{mode}/{method}/{rule}"][pos] = total[j] / n
    return {k: r.tolist() for k, r in rows.items()}, counts


def direct(folder):
    keys, policies = weights()
    docs, labels = matrix.archive()
    panels = []
    paths = []
    counts = []
    for i, (doc, entry) in enumerate(zip(docs, labels, strict=True)):
        paths.append(matrix.duration.check(i, folder)["hash"])
        with np.load(matrix.duration.path(i, folder)) as z:
            result, n = panel(i, doc, *entry, z["values"], keys, policies)
        panels.append(result)
        counts.append(n)
    return {
        "keys": keys,
        "panels": panels,
        "paths": paths,
        "counts": counts,
        "policies": POLICIES,
        "fit": FIT,
    }


def audit(record):
    src = [
        t.path(k)
        for k in (
            "5000-transfer-game.json",
            "5001-fixed-head.json",
            "5002-anchor-score.json",
        )
    ]
    full, swap, anchor = [json.loads(p.read_text()) for p in src]
    assert record["policies"] == POLICIES == full["policies"] and record["fit"] == FIT
    keys = record["keys"]
    assert keys == full["keys"] == swap["transfer"]["keys"] == anchor["keys"]
    assert record["paths"] == [t.sha(matrix.duration.path(i)) for i in range(4)]
    errors = {}
    for key in record["panels"][0]:
        a, mode, m, rule = key.split("/")
        actual = np.array([p[key] for p in record["panels"]])
        if rule == "anchor":
            expected = anchor["transfer"][a][mode]["methods"][m]["means"]
            actual = actual.mean(0)
        elif rule.startswith("swap-"):
            expected = swap["transfer"]["results"][rule[5:]][a][mode]["effects"][m][
                "swapped"
            ]
        else:
            expected = full["results"][rule[4:]][a][mode]["methods"][m]["panels"]
        errors[key] = float(abs(actual - expected).max())
    assert len(errors) == 228 and max(errors.values()) < 1e-14
    return {
        "policies": POLICIES,
        "fit": FIT,
        "cases": len(errors),
        "maxError": max(errors.values()),
        "counts": record["counts"],
        "errors": errors,
        "sources": [t.sha(p) for p in src],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=t.ROOT)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    matrix.later.head.torch.set_num_threads(1)
    result = (
        audit(json.loads(args.audit.read_text())) if args.audit else direct(args.folder)
    )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
