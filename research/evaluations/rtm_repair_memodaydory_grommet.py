"""GROMMET. Which part of a paired signed write survives layer zero?"""

from itertools import product

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as read
import rtm_repair_memodaydory_jackstay as j
import torch

GROUPS = ("full", "ordinary")
FOCAL = ("internal", "both", "post", "raw", "rawDiff", "postDiff", "joint", "direct2")
PAIR_FIELDS = ("hits", "pairs", "flipBoth", "holdBoth", "bothExpressions")
TRANSITIONS = (
    "staleHits",
    "newHits",
    "fixed",
    "lost",
    "required",
    "movedRequired",
    "unwanted",
    "fixedRequired",
    "lostRequired",
)
OMIT = ("minSituation", "minTool")
CROSS = (
    ("shortIndependent", "longIndependent"),
    ("shortShared", "longShared"),
    ("shortIndependent", "shortShared"),
    ("longIndependent", "longShared"),
)


def infer(net, t, v, histories):
    estimates = law.fit(t, v, *histories)
    train = {k: read.prepare(net, a) for k, a in t.items()}
    valid = {k: read.prepare(net, a) for k, a in v.items()}
    saved = {}
    for n in law.PREFIXES:
        w = read.heads(net, t, train, estimates[n])
        for k, scene in v.items():
            estimate = read.cut(estimates[n][k], slice(len(t[k].x), None))
            saved[k, n] = read.run(net, scene, valid[k], estimate, w)
    return saved


def contrasts(a, b):
    return {"answers": j.contrast(a, b), "pairs": j.contrast(a.all(1), b.all(1))}


def row_bits(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unmatched controls")
    return {k: contrasts(z, b[k]) for k, z in a.items()}


def ordered_gains(pred, y, v):
    truth = y > 0
    main = (pred["internal"] > 0) == truth
    masks = {
        "keep": v.correction == 0,
        "negate": v.correction == 1,
        "force0": v.correction == 2,
        "force1": v.correction == 3,
        "firstA": v.order == 0,
        "firstB": v.order == 1,
    }
    return {
        k: {
            key: j.contrast(((pred[k] > 0) == truth)[idx], main[idx])
            for key, idx in masks.items()
        }
        for k in FOCAL
        if k != "internal"
    }


def values(row, fields):
    return [row[k] for k in fields]


def score(v, run):
    estimate, events, start, end, moves = run
    table = events.truth[v.tools]
    if not torch.equal(table, end[0].table) or not torch.equal(
        table[:, :, :3], start[0].table[:, :, :3]
    ):
        raise ArithmeticError("Relation recovery failed")
    checked = cw.compare(v, start[1], end[1], start[0].table, table)
    y = cw.target(v.forced, table)
    before = checked["before"]
    measures = checked["measures"]
    transitions = checked["changes"].pop("all")
    for k, row in transitions.items():
        row.update(j.losses(row))
        if (row["newHits"], row["staleHits"]) != (
            measures[k]["hits"],
            before[k]["hits"],
        ):
            raise ArithmeticError("Hit accounting failed")
    totals = {}
    for item in moves.values():
        cw.ss.add_counts(totals, item)
    if (
        totals["answers"]
        != transitions["internal"]["fixed"] + transitions["internal"]["lost"]
    ):
        raise ArithmeticError("Replay missed answer flips")
    summary = {
        "before": before,
        "measures": measures,
        "transitions": transitions,
        "segments": {
            tag: {k: counts[k] for k in FOCAL}
            for tag, counts in checked["changes"].items()
            if tag in ("ordinary", "forced", "mode0", "mode1", "revised11", "outside")
        },
        "edits": ordered_gains(end[1], y, v),
        "wins": checked["wins"],
        "moved": totals,
    }
    # A compact audit row per initialization. Minima are computed within
    # each initialization, never after pooling other runs or conditions.
    compact = {
        "calibration": j.calibration(estimate, v.forced),
        "metrics": {k: values(row, PAIR_FIELDS) for k, row in measures.items()},
        "transitions": {k: values(row, TRANSITIONS) for k, row in transitions.items()},
        "minima": {k: values(row, OMIT) for k, row in checked["comparisons"].items()},
        "maxError": max(start[2], end[2]),
        "strictPass": checked["strictPass"],
        "otherControlsPass": checked["otherControlsPass"],
        "moved": totals,
    }
    paired = {k: (end[1][k] > 0) == (y > 0) for k in FOCAL}
    return summary, compact, paired, y


def key(group, panel, n):
    return f"{group}/{panel}/{n}"


def crosses(scene, masks, labels):
    changes = {}
    for group, n in product(GROUPS, law.PREFIXES):
        for a, b in CROSS:
            left, right = (key(group, p, n) for p in (a, b))
            if not torch.equal(labels[left], labels[right]):
                raise ArithmeticError("Different truth across matched panels")
            changes[left + "-" + b] = row_bits(masks[left], masks[right])
    for panel, n in product(law.PANELS, law.PREFIXES):
        left, right = (key(g, panel, n) for g in GROUPS)
        v = scene["full"][panel]
        keep = v.correction < 2
        if not (
            torch.equal(v.x[keep], scene["ordinary"][panel].x)
            and torch.equal(labels[left][keep], labels[right])
        ):
            raise ArithmeticError("Ordinary rows changed")
        changes[left + "-ordinary"] = row_bits(
            {k: a[keep] for k, a in masks[left].items()}, masks[right]
        )
        if n:
            for group in GROUPS:
                base = key(group, panel, 0)
                current = key(group, panel, n)
                if not torch.equal(labels[base], labels[current]):
                    raise ArithmeticError("Target depends on budget")
                changes[base + "-history" + str(n)] = row_bits(
                    masks[base], masks[current]
                )
    return changes


def trial(seed, totals, crossings):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    histories = tuple(law.evidence(seed, s) for s in (0, 1))
    scenes, saved = {}, {}
    for group in GROUPS:
        train, valid = (
            law.scene(seed, s, ordinary=group == "ordinary") for s in (0, 1)
        )
        scenes[group] = valid
        saved[group] = infer(net, train, valid, histories)
    # Endpoints and intervention checks precede all validation scoring.
    details, masks, labels = {}, {}, {}
    for group, p, n in product(GROUPS, law.PANELS, law.PREFIXES):
        tag = key(group, p, n)
        summary, details[tag], masks[tag], labels[tag] = score(
            scenes[group][p], saved[group][p, n]
        )
        cw.ss.add_counts(totals.setdefault(tag, {}), summary)
    paired = crosses(scenes, masks, labels)
    cw.ss.add_counts(crossings, paired)
    posterior = {
        k: {str(n): law.posterior(history[:, :n]).tolist() for n in law.PREFIXES}
        for k, history in histories[1].items()
        if k.startswith("short")
    }
    return {
        "cells": details,
        "posterior": posterior,
        "matchedInternal": {tag: z["internal"] for tag, z in paired.items()},
    }


def higher(a, b):
    return all(a[k] > b[k] for k in ("hits", "pairs"))


def pool(totals, runs):
    for tag, t in totals.items():
        rows = [r["cells"][tag] for r in runs.values()]
        c = [r["calibration"] for r in rows]
        t["brier11"] = {
            k: sum(z[k] for z in c) / sum(z["n"] for z in c)
            for k in ("joint", "product")
        }
        t["maxError"] = max(row["maxError"] for row in rows)
        m = t["measures"]
        t["contrastPass"] = all(
            higher(m["internal"], m[k]) for k in ("raw", "post", "both")
        )
        t["strictPass"] = all(row["strictPass"] for row in rows)
        t["otherControlsPass"] = all(row["otherControlsPass"] for row in rows)
    for group, panel in product(GROUPS, law.PANELS):
        base = totals[key(group, panel, 0)]
        for n in (4, 16):
            t = totals[key(group, panel, n)]
            t["historyPass"] = t["brier11"]["joint"] < base["brier11"][
                "joint"
            ] and higher(t["measures"]["internal"], base["measures"]["internal"])


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    totals, crossings = {}, {}
    runs = {str(seed): trial(seed, totals, crossings) for seed in law.SEEDS}
    pool(totals, runs)
    main = [t for tag, t in totals.items() if tag.endswith("/4")]
    return {
        "seeds": runs,
        "cells": totals,
        "crossings": crossings,
        "columns": {"metrics": PAIR_FIELDS, "transitions": TRANSITIONS, "minima": OMIT},
        "strictPass": all(t["strictPass"] for t in main),
        "otherControlsPass": all(t["otherControlsPass"] for t in main),
        "contrastPass": all(t["contrastPass"] for t in main),
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
