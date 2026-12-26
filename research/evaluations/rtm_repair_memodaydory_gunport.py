"""GUNPORT. Separate copying the write from reading the original prefix."""

from types import SimpleNamespace

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet as g
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport_read as rd
import rtm_repair_memodaydory_jackstay as j
import torch

SEEDS = range(1521101, 1521109)
CHANGES = ("newHits", "fixed", "lost", "missed", "unwanted")
CRITICAL = ("normalizedCopy", "blank")


def contrasts(a, b):
    return (int((~a & b).sum()), int((a & ~b).sum()))


def summary(v, run):
    estimate, e, start, end, updates = run
    q, pred, err = end
    t = e.truth[v.tools]
    if not torch.equal(t, q.table) or not torch.equal(
        t[:, :, :3], start[0].table[:, :, :3]
    ):
        raise ArithmeticError("Unexpected relation")
    y = cw.target(v.forced, t)
    out = cw.compare(v, start[1], pred, start[0].table, t)
    m = out["measures"]
    transitions = out["changes"]["all"]
    correct = {k: (z > 0) == (y > 0) for k, z in pred.items()}
    primary = correct["internal"]
    tools = {}
    segmented = {}
    for k, z in correct.items():
        row = transitions[k]
        row.update(j.losses(row))
        if (
            m[k]["hits"] != row["newHits"]
            or out["before"][k]["hits"] != row["staleHits"]
        ):
            raise ArithmeticError("Inconsistent totals")
        tools[k] = [contrasts(z[v.tools == i], primary[v.tools == i]) for i in range(8)]
        if sum(a - b for a, b in tools[k]) != m["internal"]["hits"] - m[k]["hits"]:
            raise ArithmeticError("Uncovered tools")
        for key, mask in (
            ("mode0", (slice(None), 0)),
            ("mode1", (slice(None), 1)),
            ("keep", v.correction == 0),
            ("negate", v.correction == 1),
            ("firstA", v.order == 0),
            ("firstB", v.order == 1),
            ("revised11", cw.target(v.forced, start[0].table) != y),
            ("outside", cw.setting(v.forced) != 3),
        ):
            pt = primary[mask]
            other = z[mask]
            fixed, lost = contrasts(other, pt)
            old = (start[1][k] > 0) == (y > 0)
            sharpen, drop = contrasts(old[mask], other)
            segmented.setdefault(key, {})[k] = {
                "n": pt.numel(),
                "hits": int(other.sum()),
                "toMainFixed": fixed,
                "toMainLost": lost,
                "updateFixed": sharpen,
                "updateLost": drop,
            }
    if set(updates) != {f"{i}-{j}" for i in range(8) for j in range(2)}:
        raise ArithmeticError("Missing replay entry")
    moved = {}
    for changes in updates.values():
        cw.ss.add_counts(moved, changes)
    main = transitions["internal"]
    if (
        moved["answers"] != main["fixed"] + main["lost"]
        or moved["scope"] != primary.numel()
    ):
        raise ArithmeticError("Incomplete replay")
    if m["internal"] != m["triangle"]:
        raise ArithmeticError("Expansion disagrees")
    pooled = {
        "measures": m,
        "transitions": transitions,
        "moved": moved,
        "segments": segmented,
        "beats": {
            k: {field: m["internal"][field] > row[field] for field in ("hits", "pairs")}
            for k, row in m.items()
        },
    }
    detail = {
        "tools": tools,
        "metrics": {k: g.values(row, g.PAIR_FIELDS) for k, row in m.items()},
        "changes": {k: g.values(row, CHANGES) for k, row in transitions.items()},
        "minima": {k: g.values(row, g.OMIT) for k, row in out["comparisons"].items()},
        "strictPass": out["strictPass"],
        "otherControlsPass": out["otherControlsPass"],
        "maxError": max(start[2], err),
        "calibration": j.calibration(estimate, v.forced),
    }
    return pooled, detail, correct, y


def setup(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train, valid = (law.scene(seed, s, ordinary=True) for s in (0, 1))
    example = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(example.x)))
    e = law.fit(train, valid, law.evidence(seed, 0), law.evidence(seed, 1))[4]
    held = {k: r.cut(z, slice(len(train[k].x), None)) for k, z in e.items()}
    return net, rd.training(net, train, e, empty), valid, empty, held


def trial(seed):
    net, train, valid, empty, held = setup(seed)
    w = rd.heads(*train)
    records = {k: rd.run(net, v, empty, held[k], w) for k, v in valid.items()}
    return valid, records, {}


def evaluate(seeds, generate, controls):
    totals, runs, crossings = {}, {}, {}
    for seed in seeds:
        # No outcomes from any validation panel reach training or prediction.
        v, records, diagnostics = generate(seed)
        cells, bits, y = {}, {}, {}
        for p in law.PANELS:
            panel, cells[p], bits[p], y[p] = summary(v[p], records[p])
            cw.ss.add_counts(totals.setdefault(p, {}), panel)
        for a, b in g.CROSS:
            if not torch.equal(y[a], y[b]):
                raise ArithmeticError("Unmatched truth")
            cw.ss.add_counts(
                crossings.setdefault(a + "-" + b, {}), g.row_bits(bits[a], bits[b])
            )
        runs[str(seed)] = {"cells": cells, "diagnostics": diagnostics}
    for p, t in totals.items():
        scores = [a["cells"][p] for a in runs.values()]
        t["maxError"] = max(a["maxError"] for a in scores)
        for k in ("strictPass", "otherControlsPass"):
            t[k] = all(a[k] for a in scores)
        m = t["measures"]
        t["contextPass"] = all(g.higher(m["internal"], m[k]) for k in controls)
    return {
        "cells": totals,
        "seeds": runs,
        "crossings": crossings,
        "columns": {
            "metrics": g.PAIR_FIELDS,
            "changes": CHANGES,
            "minima": g.OMIT,
            "tools": ("toMainFixed", "toMainLost"),
        },
        "shortPass": all(
            t["contextPass"] for p, t in totals.items() if p.startswith("short")
        ),
        "longPass": all(
            t["contextPass"] for p, t in totals.items() if p.startswith("long")
        ),
        "strictPass": all(t["strictPass"] for t in totals.values()),
        "otherControlsPass": all(t["otherControlsPass"] for t in totals.values()),
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return evaluate(SEEDS, trial, CRITICAL)


if __name__ == "__main__":
    print(cw.ss.display(report()))
