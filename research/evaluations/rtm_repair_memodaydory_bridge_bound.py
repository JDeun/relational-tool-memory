"""Upper bounds under fixed exits, never a model or a source of predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "da1854d4f99d1b20a392d32c7c549dbc887234fa"
PRIOR = "b0dc86b7f56804bec0badc8d4086f543806627f632f1e20d66dd2127f4605b15"


def minimum(capacity, diff, need):
    """Find the smallest feasible number of corrected bits with no new errors."""
    if (
        capacity.ndim != 1
        or not capacity.size
        or capacity.dtype != np.int64
        or diff.shape != capacity.shape
        or diff.dtype != np.int64
        or (capacity < 0).any()
        or type(need) is not int
    ):
        raise ValueError("Invalid integer allocation problem")
    limits = capacity.tolist()
    margins = diff.tolist()
    for k in range(max(need, 0), 1 + sum(limits)):
        caps = [min(m, k + d - 1) for m, d in zip(limits, margins, strict=True)]
        if min(caps) >= 0 and sum(caps) >= k:
            return k
    return None


def masks(strong, sent, sign, gate):
    if (
        gate.ndim != 1
        or not len(gate)
        or gate.dtype not in (np.float32, np.float64)
        or not np.isfinite(gate).all()
        or (np.abs(gate) > 1).any()
        or ((gate != 0) & (abs(gate) < 0.25)).any()
        or any(
            x.shape != (len(gate), 2) or x.dtype != bool for x in (strong, sent, sign)
        )
    ):
        raise ValueError("Invalid routing inputs")
    known = gate[:, None] != 0
    if not np.array_equal(sent, ~strong & strong[:, ::-1] & known):
        raise ValueError("Unverified transfer mask")
    conflict = (sign ^ sign[:, ::-1]) != (gate[:, None] > 0)
    a = ~(strong | strong[:, ::-1]) & known
    b = ~(strong | sent)
    c = b | (strong & strong[:, ::-1] & known & conflict)
    d = c | sent | sent[:, ::-1]
    return {"A": a, "B": b, "C": c, "D": d, "E": np.ones_like(a)}


def bounds(sets, scenario, baseline, reference, target, yes):
    if (
        yes.ndim != 2
        or yes.shape[-1] != 2
        or scenario.shape != (len(yes),)
        or not np.issubdtype(scenario.dtype, np.integer)
        or any(
            x.shape != yes.shape or x.dtype != bool
            for x in (baseline, reference, yes, *sets.values())
        )
        or not 0 <= target <= yes.size
        or int((reference == yes).sum()) > target
    ):
        raise ValueError("Invalid answer panel")
    groups, inverse = np.unique(scenario, return_inverse=True)

    def counts(x):
        by = np.zeros(len(groups), dtype=np.int64)
        np.add.at(by, inverse, x.sum(1))
        return by

    good, other = baseline == yes, reference == yes
    hit = int(good.sum())
    per = counts(good) - counts(other)
    diff = per.sum() - per
    report = {}
    previous = np.zeros_like(yes)
    for name, mask in sets.items():
        if (previous & ~mask).any():
            raise ValueError("Expected nested scopes")
        cap = counts(mask & ~good)
        ceiling = hit + int(cap.sum())
        margins = diff + cap.sum() - cap
        needed = minimum(cap, diff, target - hit + 1)
        if (needed is not None) != (ceiling > target and margins.min() > 0):
            raise ArithmeticError("Inconsistent ceiling and allocation")
        # Independently exclude each full situation by masking its rows.
        for j, group in enumerate(groups):
            take = scenario != group
            if (
                int((good[take] | mask[take]).sum()) - int(other[take].sum())
                != margins[j]
            ):
                raise ArithmeticError("Bad omitted-situation bound")
        report[name] = {
            "eligible": int(mask.sum()),
            "errorsBySituation": cap.tolist(),
            "ceiling": ceiling,
            "leaveOneOutUpperMargins": margins.tolist(),
            "worstLeaveOneOut": int(margins.min()),
            "minimumCorrections": needed,
        }
        previous = mask
    return {
        "hits": hit,
        "referenceHits": int(other.sum()),
        "targetToBeat": target,
        "referenceMargins": diff.tolist(),
        "scopes": report,
    }


def prior():
    from rtm_repair_memodaydory_relay_exit import early, score

    folder = io.ROOT / "rtm-dory2-relay-fc6e69e0f"
    if score(folder, PRIOR) != json.loads((folder / "scores.json").read_text()):
        raise ValueError("Retired results do not match")
    old = io.load(folder / "relay.json", PRIOR)
    raw, ref, *_ = early.sources()
    z, o = raw["z"], raw["orientation"]
    g = np.where(abs(z) >= 0.25, np.clip(z, -1, 1), 0.0)
    strong, cut = old["exitmask"][:2]
    if not np.array_equal(strong, abs(o) >= 0.25):
        raise ValueError("Invalid primary cut")
    sets = masks(strong, cut & ~strong, o > 0, g)
    yes = np.concatenate(
        [
            early.prior.base.targets(seed)[0].reshape(32, 2)
            for _, seed, _ in early.prior.base.SOURCES
        ]
    )
    pair = old["pred"][:, 1]
    best = int(np.argmax((pair == yes).sum((1, 2))))
    refhits = int((pair[best] == yes).sum())
    out = {
        str(i): bounds(sets, ref[:, 3], p, pair[best], refhits, yes)
        for i, p in zip((2, 8), pair, strict=True)
    }
    return {"seal": PRIOR, "best": (2, 8)[best], "continuations": out}


def physical(folder, seal):
    # Only after the five predeclared reports exist and have the same source.
    from rtm_repair_memodaydory_bridge_phase import report as phase_report

    for name in ("check", "detail", "review"):
        if json.loads((folder / f"{name}.json").read_text()).get("seal") != seal:
            raise ValueError("Missing or inconsistent verification seal")
    if json.loads((folder / "phase.json").read_text()) != phase_report(folder, seal):
        raise ValueError("Wrong phase diagnostic")
    data = io.load(folder / "bridge.json", seal)
    from rtm_repair_memodaydory_bridge_prepare import TEST, design, targets
    from rtm_repair_memodaydory_bridge_score import evaluate

    layout = design(TEST)[1]
    yes = targets(TEST)[0]
    result = evaluate(data, yes, layout)
    if result != json.loads((folder / "scores.json").read_text()):
        raise ValueError("Primary scoring mismatch")
    p = data["bits"].reshape(12, 32, 2)
    strong, sent, sign = [
        data[key][3].reshape(32, 2) for key in ("strong", "sent", "orientation")
    ]
    for name in ("strong", "sent", "gate", "orientation"):
        if not np.array_equal(data[name][2], data[name][3]):
            raise ValueError("Different pre-write evidence")
    sets = masks(strong, sent, sign > 0, data["gate"][3].ravel())
    changed = p[2] ^ p[3]
    if (changed & (strong | sent)).any():
        raise ValueError("Edited early decision")
    best = result["bestDirect"]
    target = int(np.delete(result["hits"], 2).max())
    return {
        "seal": seal,
        "reference": best,
        "outsideA": int((changed & ~sets["A"]).sum()),
        "insideA": int((changed & sets["A"]).sum()),
        **bounds(sets, layout.ravel() // 4, p[3], p[best], target, yes.reshape(32, 2)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--seal")
    a = parser.parse_args()
    if bool(a.folder) != bool(a.seal):
        parser.error("Provide both physical folder and seal or neither")
    report = prior() if a.folder is None else physical(a.folder, a.seal)
    print(json.dumps({"registration": REG, **report}, sort_keys=True, allow_nan=False))
