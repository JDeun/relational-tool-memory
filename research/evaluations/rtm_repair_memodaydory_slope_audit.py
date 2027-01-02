"""Reproduce the frozen updates and audit trust only after remote sealing."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_slope_correction as run


def time_cost(raw):
    init, ns, storage = raw["init"], raw["ns"], raw["bytes"]
    for x, shape in ((init, (2, 12, 3)), (ns, (2, 12, 3, 8, 4)), (storage, (3,))):
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError("Invalid measurement")

    def pct(x):
        return (np.percentile(x, [50, 95]) / 1e6).tolist()

    blocks = []
    for i in range(2):
        rows = {}
        for k, name in enumerate(run.METHODS):
            row = {"init": pct(init[i, :, k])}
            for u, op in enumerate(run.OPERATIONS):
                samples = ns[i, :, k, :, u]
                row[op] = {"perEdit": pct(samples), "perEight": pct(samples.sum(1))}
            rows[name] = row
        comparisons = {}
        faster = True
        for other in run.METHODS[:2]:
            a, b = rows[other], rows["gram"]
            overhead = b["init"][0] - a["init"][0]
            comparison = {}
            for op in run.OPERATIONS:
                saved = a[op]["perEight"][0] - b[op]["perEight"][0]
                faster = faster and saved > 0
                comparison[op] = {
                    "savedFraction": saved / a[op]["perEight"][0],
                    "amortizeEdits": max(0, math.ceil(8 * overhead / saved))
                    if saved > 0
                    else None,
                }
            comparisons[other] = comparison
        blocks.append({"ms": rows, "comparison": comparisons, "faster": faster})
    return {
        "blocks": blocks,
        "bytes": storage.tolist(),
        "faster": all(b["faster"] for b in blocks),
        "smaller": bool(storage[2] < storage[:2].min()),
    }


def influence(raw):
    d = raw["derivatives"]
    if d.shape != (8, 113, 5) or d.dtype != np.float64 or not np.isfinite(d).all():
        raise ValueError("Invalid derivatives")
    if (d[:, :, 4] != 0).any() or not np.array_equal(d[:, :, 0], -d[:, :, 3]):
        raise ValueError("Invalid reverse or no-write derivative")
    core = d[:, 0]
    total = core.sum(0)
    omitted = total - core
    lead = total[0] < total[1:3].min() and (omitted[:, 0, None] < omitted[:, 1:3]).all()
    extrema = d[:, :, :3].max(axis=1)
    worst = d[:, :, 0].argmax(axis=1)
    states = raw["states"][185:].reshape(8, 113, 8)
    witnesses = []
    for i, j in enumerate(worst):
        snapshot = states[i, j]
        changed = np.flatnonzero(snapshot != states[i, 0])
        if len(changed) > 1 or snapshot[i] != 16:
            raise ValueError("Invalid perturbation")
        witnesses.append(
            {
                "heldOut": i,
                "other": int(changed[0]) if changed.size else None,
                "code": int(snapshot[changed[0]]) if changed.size else None,
                "write": float(d[i, j, 0]),
            }
        )
    return {
        "active": raw["active"].tolist(),
        "byFold": core.tolist(),
        "sum": total.tolist(),
        "omittedWriteMinusDirect": (omitted[:, 0, None] - omitted[:, 1:3]).tolist(),
        "beatsDirect": bool(lead),
        "allDescending": bool((core[:, 0] < 0).all()),
        "stable": bool((extrema[:, 0] < 0).all()),
        "allChangesMax": extrema.tolist(),
        "nonDescendingByFold": (d[:, 1:, :3] >= 0).sum(1).tolist(),
        "worst": witnesses,
        "baseErrors": raw["errors"][:, 0].tolist(),
    }


def audit(folder, seal):
    path = folder / "correction.json"
    raw = run.io.load(path, seal)
    meta = json.loads(path.read_text())
    if (
        not meta.pop("numpy")
        or not meta.pop("platform")
        or not meta.pop("raw")
        or meta != run.manifest()
    ):
        raise ValueError("Protocol mismatch")
    data = run.source()
    inputs, yes, original, _ = data
    again, differences = run.replay(*data, audit=True)
    if set(raw) != set(again) | {"ns", "init"}:
        raise ValueError("Wrong archive schema")
    for key, x in again.items():
        y = raw[key]
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            raise ValueError("Cannot reproduce " + key)
    states = raw["states"]
    if states.shape != (1089, 8) or not np.array_equal(states[0], original):
        raise ValueError("Missing states")
    # Ensure no fold can use the original answer of its excluded group.
    layout = states[185:].reshape(8, 113, 8)
    for i, block in enumerate(layout):
        if (
            not (block[:, i] == 16).all()
            or len(np.unique(block, axis=0)) != 113
            or ((block != block[0]).sum(1) > 1).any()
        ):
            raise ValueError("Exclusion coverage")
    _, g, m, a, scenario, bit = inputs
    if not np.array_equal((original[scenario] >> bit) & 1, yes):
        raise ValueError("Original assignment changed")
    with np.load(run.SOURCE / "params.npz", allow_pickle=False) as f:
        frozen = run.digest(f)
    reference = raw["hashes"][:, 0]
    exact = (raw["hashes"] == reference[:, None]).all(axis=-1)
    restored = np.flatnonzero((states == original).all(1))
    if len(restored) != 17 or (states[142:185:6] != original).any():
        raise ValueError("Missing restorations")
    original_matches = (raw["hashes"][restored] == frozen).all(axis=-1)
    # At zero strength, the fold derivative also equals minus the dot
    # product of its own training contribution and the omitted-fold vector.
    sign = np.where(yes, 1.0, -1.0)
    weight = a * sign * np.exp(-np.logaddexp(0.0, sign * m))
    bank = run.build(inputs, 0)
    max_diff = 0.0
    for i in range(8):
        mask = scenario == i
        own = weight[mask] @ g[mask].astype(float)
        for j, snapshot in enumerate(layout[i]):
            v = bank.apply(snapshot)["vector"].astype(float)
            value = -float(own @ v)
            max_diff = max(max_diff, abs(value - raw["derivatives"][i, j, 0]))
    if max_diff > 1e-10:
        raise ArithmeticError("Directional identity failed")
    result = time_cost(raw)
    same = bool(exact.all() and original_matches.all() and not differences)
    return {
        "seal": seal,
        "identical": same,
        "replayed": True,
        "totalStates": len(states),
        "matchCounts": exact.sum((0, 2)).tolist(),
        "restoredCounts": original_matches.sum((0, 2)).tolist(),
        "perKey": exact.sum(0).tolist(),
        "differences": differences,
        "maxIdentityError": max_diff,
        "directions": influence(raw),
        "cost": result,
        "joint": same and result["faster"] and result["smaller"],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
