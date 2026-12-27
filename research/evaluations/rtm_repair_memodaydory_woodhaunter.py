"""WOODHAUNTER. Evaluate retained slots with floating-point prediction scores."""

import json

import torch
from rtm_repair_memodaydory_titmouse import (
    CASES,
    axis,
    corrupt,
    extra_axes,
    feats,
    fit,
    h,
    m,
    restore,
    retained,
    s,
)

SEEDS = range(28901001, 28901009)


def grade(slots, edit):
    return s.grade(
        {key: slot.double().reshape(-1, 2) for key, slot in slots.items()},
        {},
        (1 - edit).double().reshape(-1, 2),
        0.0,
        "logistic",
    )


def wiring(seed):
    axes, _, p = h.prepare(seed)
    extra = extra_axes(axes)
    raw = h.trial(seed + 3000, 8192, axes, h.LAWS["usual"])[0]
    bad, edit = corrupt(raw, axes[0], extra[0], seed + 4000, 0.5)
    z = axis((bad.x - raw.x).sum(1), p.axes[0])
    beta = fit(feats(bad, p, z), edit)
    rows = {}
    for j, (k, (frac, alt, name)) in enumerate(CASES.items()):
        d = h.trial(seed + 10000 + 1000 * j, 1024, axes, h.LAWS[name])[0]
        bad, edit = corrupt(d, axes[0], extra[alt], seed + 10100 + 1000 * j, frac)
        slots = retained(bad, p, z, beta)
        assert torch.equal(slots["expanded"], slots["logistic"])
        stats = grade(slots, edit)
        traces = {key: restore(bad, d, edit, p, slot) for key, slot in slots.items()}
        for key, out in traces.items():
            assert out["misses"] + stats["arms"][key]["correct"] == len(edit)
        rows[k] = {**stats, "traces": traces}
    return {
        "seed": seed,
        "alignment": float((extra[0] @ z).abs()),
        "weights": beta.tolist(),
        "rows": rows,
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in CASES:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            **s.summary(rows, "logistic"),
            "traces": m.b.total([r["traces"] for r in rows]),
        }
    wins = {
        k: all(
            min(
                r["arms"][k]["single"][u]
                for u in ("min_leave_tool", "min_leave_wiring")
            )
            > 0
            for r in test.values()
        )
        for k in test["mixed"]["arms"]
        if k != "logistic"
    }
    return {
        "wires": wires,
        "test": test,
        "beats": wins,
        "passes": all(wins.values()),
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
