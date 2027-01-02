"""AQUILA. Evaluate selective writes and direct predictions after a correction."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_alcor as a
import rtm_repair_memodaydory_lyra as y
import torch
from rtm_repair_memodaydory_alcor import p, s, z
from rtm_repair_memodaydory_penumbra import a as action


def unseen_changes(old, new, mask):
    return sum(
        not torch.equal(old[:, j], new[:, j]) for j in range(4) if not mask >> j & 1
    )


def angles(old, new):
    return tuple(
        sum(x[j] != b[j] for x, b in zip(old, new, strict=True)) for j in range(2)
    )


def revise(seed, masks, t, cuts):
    # Index the batch by the true word. Its damaged counterpart has one
    # specified position inverted, so correction does not require its value.
    codes = torch.tensor(s.codes(masks, 8))
    x = y.signs(codes)
    net, mem = y.u.context(seed, x)
    clean = y.write(mem, x, t)
    truth = y.decode(net, mem, clean, t)
    acts = p.choices(cuts, p.decode(truth))
    rows = []
    for j in range(8):
        pos = 1 << (7 - j)
        toggle = s.encode(pos, masks)
        damaged = codes[torch.arange(256) ^ pos]
        before = y.write(mem, y.signs(damaged), t)
        initial = y.decode(net, mem, before, t)
        old = p.choices(cuts, p.decode(initial))
        cause, policy = angles(acts, old)
        touched = toggle.bit_count()
        state = before.clone()
        ids = damaged.clone()
        for target, want, expected in (
            (codes, clean, truth),
            (damaged, before, initial),
            (codes, clean, truth),
        ):
            previous = state.clone()
            ids = y.correct(mem, state, ids, toggle, t)
            if unseen_changes(previous, state, toggle):
                raise ArithmeticError("unrelated head changed")
            if not torch.equal(target, ids) or not torch.equal(want, state):
                raise ArithmeticError("not canonical")
            actual = y.decode(net, mem, state, t)
            if not torch.equal(actual, expected):
                raise ArithmeticError("prediction not restored")
        rows.append(
            {
                "position": j + 1,
                "touched": touched,
                "cause": cause,
                "policy": policy,
                "state": p.changes(before, clean),
                "belief": p.changes(initial, truth),
            }
        )
    return {
        "flips": 2048,
        "additional_source_reads_for_update": 0,
        "positions": rows,
        "untouched_preserved": True,
        "undo_reapply": True,
        "mean_heads": mean(v["touched"] for v in rows),
        "totals": {
            k: sum(r[k] for r in rows) for k in ("cause", "policy", "belief", "state")
        },
    }


def predict(model, cuts):
    x = y.signs(torch.arange(8))
    ctx = y.u.context(model["seed"], x)
    weights = {k: torch.tensor(v, dtype=y.u.DT) for k, v in model["weights"].items()}
    t = weights["matrix"]
    outputs = {
        k: y.compute(ctx, x, weights.get(k, t), k)
        for k in (*y.DIMS, "literal", "remove", "reverse", "exact")
    }
    test = {
        k: p.compare(outputs["matrix"], outputs[k], cuts) for k in ("literal", "exact")
    }
    cell = s.codes(model["masks"], 8)
    live = {k: p.decode(v) for k, v in outputs.items()}
    live["table"] = list(map(Q, model["direct"]))
    return (
        {
            **{k: [v[i] for i in cell] for k, v in live.items()},
            "latest_known": a.latest(),
        },
        test,
        t,
    )


def comparison(means, metric):
    m = means["matrix"][metric]
    keys = ("linear", "nonlinear", "table", "output", "latest_known", "exact")
    return {
        "delta": {k: m - means[k][metric] for k in keys},
        "strict": all(m > means[k][metric] + 1e-12 for k in keys),
    }


def report(book, values, laws):
    rows = [
        {"h": str(h), "method": method, **a.score(book, v, a.latest(), law)}
        for h, law in laws.items()
        for method, v in values.items()
    ]
    metrics = (*p.METRICS, "reverse", "weaker")

    def pooled(exclude=None):
        return {
            k: {
                field: mean(
                    row[field]
                    for row in rows
                    if row["h"] != exclude and row["method"] == k
                )
                for field in metrics
            }
            for k in values
        }

    leave = []
    for h in laws:
        avg = pooled(str(h))
        leave.append(
            {
                "excluded": str(h),
                "H": comparison(avg, "H"),
                "net": comparison(avg, "net"),
            }
        )
    return {"rows": rows, "means": pooled(), "leave": leave}


def evaluate(model, book, cuts, worlds):
    predictions, test, t = predict(model, cuts)
    edits = revise(model["seed"], model["masks"], t, cuts)
    return {
        "seed": model["seed"],
        "n": model["n"],
        "comparisons": test,
        "edits": edits,
        **{split: report(book, predictions, laws) for split, laws in worlds.items()},
    }


@torch.no_grad()
def study(path):
    models = json.loads(Path(path).read_text())
    if tuple((row["seed"], row["n"]) for row in models) != y.m.TASKS:
        raise ArithmeticError("models")
    book = z.compile_book()
    cuts, _ = action.compile_cuts()
    worlds = a.worlds()
    return {
        "results": [evaluate(model, book, cuts, worlds) for model in models],
        "common_cost": 8 / 128,
    }


if __name__ == "__main__":
    y.u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
