"""FOMALHAUT. Forecast two horizons without rewriting shared experience."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import rtm_repair_memodaydory_bellatrix as b
import rtm_repair_memodaydory_denebola as d
import torch
from rtm_repair_memodaydory_alcor import score
from rtm_repair_memodaydory_aquila import action, angles, p, s, unseen_changes, z
from rtm_repair_memodaydory_bellatrix import u, y

RATES = {"train": (Q(1, 8), Q(7, 8)), "heldout": (Q(1, 4), Q(3, 4))}


def histories(rates):
    data = [d.laws(h) for h in rates]
    return {key: p.aggregate([item[key] for item in data]) for key in b.HORIZONS}


def table(entry):
    q = list(map(Q, entry["beliefs"]))
    return [q[i] for i in s.codes(entry["masks"], 8)]


def audit(seed, masks, t, cuts):
    ids = torch.tensor(s.codes(masks, 8))
    ctx = u.context(seed, y.signs(ids))
    pristine = y.write(ctx[1], y.signs(ids), t)
    ref = b.decode(ctx, pristine, t)
    rows = []
    for j in range(8):
        bit = 1 << (7 - j)
        toggle = s.encode(bit, masks)
        old = ids[torch.arange(256) ^ bit]
        original = y.write(ctx[1], y.signs(old), t)
        prev = b.decode(ctx, original, t)
        state = original.clone()
        current = old.clone()
        for wanted, clean, answer in (
            (ids, pristine, ref),
            (old, original, prev),
            (ids, pristine, ref),
        ):
            before = state.clone()
            current = y.correct(ctx[1], state, current, toggle, t)
            if unseen_changes(before, state, toggle) or not torch.equal(
                current, wanted
            ):
                raise ArithmeticError("unrelated head or state")
            saved = state.clone()
            actual = b.decode(ctx, state, t)
            if (
                not torch.equal(saved, state)
                or not torch.equal(state, clean)
                or not torch.equal(actual, answer)
            ):
                raise ArithmeticError("two-horizon restoration")
        row = {
            "position": j + 1,
            "heads": toggle.bit_count(),
            "state": p.changes(original, pristine),
        }
        for col, key in enumerate(b.HORIZONS):
            left = p.choices(cuts, p.decode(prev[:, col]))
            right = p.choices(cuts, p.decode(ref[:, col]))
            cause, policy = angles(left, right)
            row[key] = {
                "cause": cause,
                "policy": policy,
                "prediction": p.changes(prev[:, col], ref[:, col]),
            }
        rows.append(row)
    return {
        "positions": rows,
        "flips": 2048,
        "recovered": True,
        "extra_writes_between_queries": 0,
    }


def predict(model, cuts):
    x = y.signs(torch.arange(8))
    ctx = u.context(model["seed"], x)
    w = {k: torch.tensor(v, dtype=u.DT) for k, v in model["weights"].items()}
    t = w["matrix"]
    results = {
        k: b.predict(ctx, x, w.get(k, t), k)
        for k in (*b.DIMS, "remove", "reverse", "literal", "exact")
    }
    group = model["summaries"]
    masks = group["shared"][0]["masks"]
    if group["shared"][1]["masks"] != masks:
        raise ArithmeticError("not shared")
    ids = s.codes(masks, 8)
    checks = {}
    out = {}
    for j, key in enumerate(b.HORIZONS):
        checks[key] = {
            k: p.compare(results["matrix"][:, j], results[k][:, j], cuts)
            for k in ("literal", "exact")
        }
        values = {k: [Q(float(r[i, j])) for i in ids] for k, r in results.items()}
        values["always_now"] = [Q(float(results["matrix"][i, 0])) for i in ids]
        values["table"] = table(group["shared"][j])
        values["subset"] = table(group["subset"][j])
        values["dedicated"] = table(group[key][j])
        values["ignore"] = [Q(1, 2)] * 256
        out[key] = values
    return out, checks, audit(model["seed"], masks, t, cuts)


def run(model, book, cuts, laws):
    out, checks, edits = predict(model, cuts)
    rows = []
    for split, dist in laws.items():
        for key, law in dist.items():
            for method, values in out[key].items():
                data = score(book, values, out[key]["always_now"], law)
                rows.append({"split": split, "horizon": key, "method": method, **data})
    return {"seed": model["seed"], "rows": rows, "checks": checks, "edits": edits}


@torch.no_grad()
def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(m["seed"] for m in models) != b.SEEDS:
        raise ArithmeticError("frozen weights")
    book = z.compile_book()
    cuts, _ = action.compile_cuts()
    laws = {k: histories(rates) for k, rates in RATES.items()}
    return {
        "results": [run(model, book, cuts, laws) for model in models],
        "common_cost": 8 / 128,
        "reference": "Changes in confidence and diagnosis are relative to the present readout.",
    }


if __name__ == "__main__":
    u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
