"""Decompose posterior regret before a probe and after its result.

This reads only observations and predicted distributions/actions. No recovery
or routing decision is learned from evaluator-only labels.
"""

import json
import lzma
from types import SimpleNamespace

import numpy as np
from verify_alias import ROOT, audit_plans, make_values


def floor_count(room, need):
    if need <= 0:
        return 0
    total = np.cumsum(np.sort(room)[::-1])
    assert total[-1] >= need - 1e-8
    k = int(np.searchsorted(total, need - 1e-8) + 1)
    assert 1 <= k <= len(room) and total[k - 1] >= need - 1e-8
    if k > 1:
        assert total[k - 2] < need + 1e-8
    return k


def analyze(raw, checks, n):
    lab = raw["lab"]
    e = SimpleNamespace(
        n=n,
        kind=np.zeros(len(lab["fee"])),
        **{k: np.array(lab[k]) for k in ("target", "fee", "codes")},
    )
    tables = make_values(e)
    models = raw["models"]
    ref = np.array(models["target_prior"]["prob"])
    _, oracle, _, _ = audit_plans(e, ref, ref, tables)
    optimum = oracle.max(axis=1)
    out = {}
    values = {}
    for name in (
        "inside",
        "mixture",
        "single",
        "recent_only",
        "off",
        "no_read",
        "after",
        "target_prior",
    ):
        m = models[name]
        p = np.array(m["prob"])
        _, _, actual, _ = audit_plans(e, p, ref, tables)
        a = np.array(m["own"]["action"]) + 1
        row = np.arange(len(a))
        selected = oracle[row, a]
        achieved = actual[row, a]
        first = optimum - selected
        last = selected - achieved
        assert min(first.min(), last.min()) >= -1e-12
        assert abs(achieved.sum() - checks[name]["own"]["expected"]) < 1e-7
        values[name] = achieved
        skip = a == 0
        prefer_stop = (optimum - oracle[:, 0]) <= 1e-10
        missed = skip & ~prefer_stop
        redundant = ~skip & prefer_stop
        other = ~skip & ~prefer_stop
        assert abs(first.sum() - first[missed | redundant | other].sum()) < 1e-7
        out[name] = {
            "acquire": float(first.sum()),
            "assign": float(last.sum()),
            "missed_count": int(missed.sum()),
            "missed_loss": float(first[missed].sum()),
            "excess_count": int(redundant.sum()),
            "excess_loss": float(first[redundant].sum()),
            "other_loss": float(first[other].sum()),
            "assign_after_skip": float(last[skip].sum()),
            "assign_after_check": float(last[~skip].sum()),
            "value": float(achieved.sum()),
        }
    room = {}
    for start in ("recent_only", "single"):
        room[start] = np.maximum(optimum - values[start], 0.0)
    return out, room


def main():
    record = json.loads((ROOT / "summary.json").read_text())
    result = {}
    for tag in ("a", "b"):
        data = json.loads(lzma.decompress((ROOT / f"{tag}.json.xz").read_bytes()))
        for n in (4, 5):
            res, room = analyze(
                data["runs"][str(n)], record[tag]["results"][str(n)]["scores"], n
            )
            result[f"{tag}{n}"] = {"regret": res, "opportunity": room}
    for keys in (
        ("a4", "a5", "b4", "b5"),
        ("a4", "b4"),
        ("a5", "b5"),
        ("a4",),
        ("a5",),
        ("b4",),
        ("b5",),
    ):
        subset = [result[k] for k in keys]
        r = {
            name: {k: sum(s["regret"][name][k] for s in subset) for k in vals}
            for name, vals in subset[0]["regret"].items()
        }
        bounds = {}
        for name in ("recent_only", "single"):
            room = np.concatenate([s["opportunity"][name] for s in subset])
            need = r["inside"]["value"] - r[name]["value"]
            bounds[name] = {
                "needed_gain": need,
                "minimum_refinements": floor_count(room, need),
                "size": len(room),
            }
        yield "-".join(keys), {"regret": r, "bounds": bounds}


if __name__ == "__main__":
    print(json.dumps(dict(main()), indent=2, sort_keys=True, allow_nan=False))
