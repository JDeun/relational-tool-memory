"""Why did the measured update fail? Never rescale or refit held-out scores."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_probe_study as study
from rtm_repair_memodaydory_probe_signal import _unit

SEAL = "aaa2a4c63322f8c86f9cb73e70d7c2da8a2190f9f0e06d61b434a56f7c6e6825"
TARGET = "d1b3210cc074910a4042fca904ba6477a51cef4ce983069ff74d987bba2214be"
SCORES = "d54d6d1e3d4374171840c0e92e00493e4b8a46fcae49cabe730facd60fac8aa9"


def direction(original, changed, truth, slot, best, omitted):
    """An arbitrary nonnegative step along this one observed scalar direction."""
    delta = (changed - original) * np.where(truth, 1, -1)
    old = (original > 0) == truth
    possible = old | (delta > 0)
    by = np.bincount((slot // 4)[possible], minlength=8)
    ceiling = int(by.sum())
    gaps = ceiling - by - np.asarray(omitted)
    can_recover = ~old & (delta > 0)
    valid = can_recover & (original != 0)
    ratios = np.abs(delta[valid] / original[valid])
    return {
        "reparable": int(can_recover.sum()),
        "noDistance": int((can_recover & ~valid).sum()),
        "maxFraction": float(ratios.max()) if ratios.size else None,
        "medianFraction": float(np.median(ratios)) if ratios.size else None,
        "hits": ceiling,
        "byTool": by.tolist(),
        "fullGap": ceiling - best,
        "omissionGaps": gaps.tolist(),
        "feasible": bool(ceiling > best and gaps.min() > 0),
    }


def describe(table, w, truth, layout, history, metrics):
    h = table["h31"].astype(float)
    z = _unit(h) @ w
    after = _unit(table["positive"].astype(float)) @ w
    virtual = _unit(h + table["delta"].astype(float)) @ w
    d = after - z
    moved = (table["delta"] != 0).any(axis=-1)
    objective = np.where(truth, 1, -1) * d
    recent = history[:, :, -1].reshape(8, 8) > 0
    old = (z > 0) == truth
    slot = layout.repeat(2, axis=1)

    def changes(a):
        return (a[..., 1].astype(np.int64) - a[..., 0].astype(np.int64)).repeat(
            2, axis=1
        )

    first = changes(history[:, :, 0] > 0)
    second = changes(history[:, :, 1] > 0)
    held = changes(truth.reshape(8, 4, 2))
    opposite = first * second < 0
    stable = first == second
    group = {
        "all": np.ones_like(truth),
        "active": moved,
        "inactive": ~moved,
        "wrong": ~old,
        "right": old,
        "wrongActive": ~old & moved,
        "rightActive": old & moved,
        "recentCorrect": recent == truth,
        "recentMiss": recent != truth,
        "recentOnly": (recent == truth) & ~old,
        "modelOnly": (recent != truth) & old,
        "success": slot % 4 < 2,
        "property": slot % 4 >= 2,
        "stable": stable,
        "reversed": opposite,
        "oneZero": ~stable & ~opposite,
        "sameEffect": second == held,
        "newEffect": second != held,
        "en": slot % 2 == 0,
        "ko": slot % 2 == 1,
    }

    def row(mask):
        return {
            "n": int(mask.sum()),
            "active": int((mask & moved).sum()),
            "help": int((mask & (objective > 0)).sum()),
            "hurt": int((mask & (objective < 0)).sum()),
            "zero": int((mask & (objective == 0)).sum()),
            "baseHits": int((mask & old).sum()),
            "recentHits": int((mask & (recent == truth)).sum()),
            "sameEffect": int((mask & (second == held)).sum()),
            "messageAgrees": int((mask & (d * table["message"] > 0)).sum()),
            "virtualOpposes": int((mask & (d * (virtual - z) < 0)).sum()),
        }

    direct = [metrics["arms"][k] for k in metrics["direct"]]
    best = max(x["hits"] for x in direct)
    omitted = np.max([x["omissionHits"] for x in direct], axis=0)
    if (
        int(old.sum()) != metrics["arms"]["31individual"]["hits"]
        or int((recent == truth).sum()) != metrics["arms"]["recent"]["hits"]
    ):
        raise ArithmeticError("Incorrect order")
    same = truth[:, ::2] == truth[:, 1::2]
    rel = table["q"] > 0
    match = (rel == same).repeat(2, axis=1)
    group.update(relationRight=match, relationWrong=~match)
    return {
        "groups": {k: row(m) for k, m in group.items()},
        "relationHits": int((rel == same).sum()),
        "bound": direction(z, after, truth, slot, best, omitted),
    }


def analyze(folder):
    p = folder / "scores.json"
    if io.sha(p) != SCORES:
        raise ValueError("Primary scores changed")
    table = study.checked(folder, SEAL)
    truth, layout = study.outcomes(
        study.calls.load(folder / "targets.json", TARGET, True)
    )
    _, params, history = study.earlier(folder)
    result = describe(
        table,
        params["individual"][2],
        truth,
        layout,
        history,
        json.loads(p.read_text())["metrics"],
    )
    return {"seal": SEAL, "targets": TARGET, "postHoc": True, **result}


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
