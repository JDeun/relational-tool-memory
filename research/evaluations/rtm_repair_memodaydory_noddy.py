"""NODDY. Replicate certified skips and separate inspection from internal correction."""

import json

import rtm_repair_memodaydory_rosella as r
import torch
from rtm_repair_memodaydory_rosella import c, w

SEEDS = range(10101001, 10101021)


def contrast(before, after, truth, mask):
    """Change only masked answers. The other member of a pair can remain unchanged."""
    selected = torch.where(mask, after, before)
    was = (before == truth).reshape(-1, 2)
    now = (selected == truth).reshape(-1, 2)
    old, new = was.all(1), now.all(1)
    changes = c.w.b.contrast(before, after, truth, mask)
    delta = changes["fixed"] - changes["lost"]
    assert delta == changes["after"] - changes["before"]
    return {
        **changes,
        "delta": delta,
        "pairs_touched": int(mask.reshape(-1, 2).any(1).sum()),
        "pairs_before": int(old.sum()),
        "pairs_after": int(new.sum()),
        "pairs_fixed": int((new & ~old).sum()),
        "pairs_lost": int((old & ~new).sum()),
        "pairs_delta": int(new.sum() - old.sum()),
        "best_delta": int((now.long() - was.long()).sum(1).max()),
    }


def diagnostics(initial, score, corrected, truth, buy, need):
    """The margins are computed after the actual paid responses, before correction."""
    direct = score > 0
    assert torch.isfinite(score).all() and not (need & ~buy).any()
    assert torch.equal(direct[~buy], corrected[~buy])
    assert torch.equal(initial[~buy], direct[~buy])
    regions = {"unchecked": ~buy, "skip": buy & ~need, "mixer": need}
    size = score.abs()
    margins = {
        "low": size < 0.05,
        "middle": (size >= 0.05) & (size < 0.2),
        "high": size >= 0.2,
    }

    def report(mask):
        return {
            "inspection": contrast(initial, direct, truth, mask),
            "correction": contrast(direct, corrected, truth, mask),
        }

    everything = report(torch.ones_like(buy))
    by_region = {k: report(v) for k, v in regions.items()}
    by_margin = {k: report(v) for k, v in margins.items()}
    # Single-answer deltas add, but the two members of a pair can be in
    # different bins. Do not sum the effects of two isolated substitutions.
    for bins in (by_region, by_margin):
        for stage, overall in everything.items():
            for key in ("n", "fixed", "lost", "delta"):
                assert sum(group[stage][key] for group in bins.values()) == overall[key]
    return {
        **everything,
        "region": by_region,
        "margin": by_margin,
        "joint": {
            k: {name: report(mask & group) for name, group in margins.items()}
            for k, mask in regions.items()
        },
    }


def observe(ep, frame, table, net, weights, plain, tight):
    """Capture the single public receipt without asking the simulator twice."""
    record = []

    def ask(buy):
        assert not record
        reply = ep.ask(buy)
        record.append((buy.clone(), reply.clone()))
        return reply

    direct, corrected, row = r.compute(
        ep._replace(ask=ask), frame, table, net, weights, plain, tight
    )
    [(buy, reply)] = record
    plan = c.decision(ep.data, frame, table, c.adapt(ep))
    assert torch.equal(buy, plan.gain > c.PRICE)
    initial = c.read(plan, torch.zeros_like(reply)).score > 0
    reading = c.read(plan, reply)
    assert torch.equal(direct, reading.score > 0)
    lo, hi = r.interval(
        net, frame.shared, tight, ep.data.x[:, 1], reading.score, reading.source
    )
    need = buy & (lo <= 0) & (hi >= 0)
    assert int(buy.sum()) == row["rows"] and int(need.sum()) == row["mixer"]
    return row, initial, reading.score, corrected, buy, need


def trial(seed):
    axes, frame, table, _ = c.w.train(seed, 35)
    net, weights = c.train(seed, axes, frame, table)
    plain = w.prepare(net, weights["write"])
    tight = r.spectral(plain)
    rows = {}
    for j, law in enumerate(c.LABELS):
        ep, truth = c.episode(seed, j, axes, frame, table, False, 256)
        row, initial, score, corrected, buy, need = observe(
            ep, frame, table, net, weights, plain, tight
        )
        assert row["n"] == 512
        rows[law] = {
            **row,
            **diagnostics(initial, score, corrected, truth.y, buy, need),
        }
    return rows


def weighted(rows):
    """Average over laws with the frozen prior, preserving all counts over wires."""
    if isinstance(rows[0], dict):
        return {
            k: weighted([v[k] for v in rows])
            for k in rows[0]
            if k not in ("max_error", "best_delta")
        }
    return sum(float(p) * v for p, v in zip(c.PRIOR, rows, strict=True))


def passes(row):
    return (
        row["mismatches"] == 0
        and row["max_error"] < 1e-9
        and row["mixer"] < row["rows"]
        and row["actual"] < row["scalar"]
    )


def study():
    wires = [trial(seed) for seed in SEEDS]
    laws = {k: c.aggregate([wire[k] for wire in wires]) for k in c.LABELS}
    raw = c.aggregate(list(laws.values()))
    per_wire = [
        {
            "raw": c.aggregate(list(wire.values())),
            "weighted": weighted(list(wire.values())),
        }
        for wire in wires
    ]
    assert raw["n"] == len(SEEDS) * len(c.LAWS) * 512
    deltas = {
        k: [row["weighted"][k]["delta"] for row in per_wire]
        for k in ("inspection", "correction")
    }
    return {
        "seeds": list(SEEDS),
        "raw": raw,
        "by_law": laws,
        "weighted": weighted(list(laws.values())),
        "per_wiring": per_wire,
        "per_law_min_leave_tool": {
            k: row["correction"]["delta"] - row["correction"]["best_delta"]
            for k, row in laws.items()
        },
        "min_leave_wiring": {k: sum(v) - max(v) for k, v in deltas.items()},
        "wins": {k: sum(change > 0 for change in v) for k, v in deltas.items()},
        "passed": passes(raw),
        "wires_passed": sum(passes(row["raw"]) for row in per_wire),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
