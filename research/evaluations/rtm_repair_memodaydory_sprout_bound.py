"""Exact label-aware replay limits, for diagnosis only. Never emit row choices."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_sprout_study as study


def minimum(gains, room, required, pooled):
    """Smallest beneficial replay count satisfying all hit and batch limits."""
    _, n = gains.shape
    if (
        not 1 <= n <= 8
        or np.any(room < 0)
        or np.any(gains < 0)
        or np.any(required < 0)
        or pooled < 0
    ):
        raise ValueError("Expected nonnegative bounds for up to eight scenarios")
    # For each subset S of scenarios on the source side, minimize the cut
    # independently over the side of each physical batch node.
    masks = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    cut_batch = np.minimum(room, (1 - masks) @ gains.T).sum(axis=1)
    hi = int(np.minimum(room, gains.sum(axis=1)).sum())
    for k in range(max(int(pooled), int(required.max())), hi + 1):
        if np.all(cut_batch + masks @ (k - required) >= k):
            return k
    return None


def limits(eligible, joint, final, y, layout, target, omitted, total_cap, batch_cap):
    base = np.where(eligible, joint > 0, final) == y
    hits = int(base.sum())
    needed = np.maximum(0, omitted - (hits - base.sum(axis=1)))
    pooled = max(0, target - hits)
    # Each layout slot is the index of a pair in canonical scenario order.
    forced = (~eligible).reshape(32, 2)[layout].sum(axis=(1, 2))
    better = (eligible & ~base & (final == y)).reshape(32, 2)[layout].sum(axis=2)
    gains = np.zeros((8, 8), dtype=np.int64)
    np.add.at(gains, (np.arange(8)[:, None], layout // 4), better)
    spare = batch_cap - forced
    mandatory = int(forced.sum())
    result = {
        "initialHits": hits,
        "mandatory": mandatory,
        "mandatoryByBatch": forced.tolist(),
        "correctable": int(gains.sum()),
        "needed": pooled,
        "outsideNeeded": needed.tolist(),
        "unlimitedHits": int(hits + gains.sum()),
        "totalCap": total_cap,
        "batchCap": batch_cap,
    }
    for name, room in (("unlimitedBatch", 8 - forced), ("boundedBatch", spare)):
        minimum_pending = ceiling = None
        if room.min() >= 0:
            k = minimum(gains, room, needed, pooled)
            if k is not None:
                minimum_pending = mandatory + k
            if total_cap >= mandatory:
                ceiling = int(
                    hits
                    + min(
                        total_cap - mandatory, np.minimum(room, gains.sum(axis=1)).sum()
                    )
                )
        result[name] = {
            "minimumPendingForAccuracy": minimum_pending,
            "bestHitsWithinCaps": ceiling,
            "feasible": minimum_pending is not None and minimum_pending <= total_cap,
        }
    return result


def analyze(folder, feature, fitted, response):
    result = study.score(folder, feature, fitted, response)
    if not result["parity"]["passed"] or result != json.loads(
        (folder / "scores.json").read_text()
    ):
        raise ValueError("Unverified physical results")
    m = result["metrics"]
    controls = {k: v for k, v in m["arms"].items() if k != "write"}
    controls.update({"past:" + k: v for k, v in m["past"].items()})
    target = 1 + max(c["hits"] for c in controls.values())
    omitted = 1 + np.max(
        [v["omissionHits"] for k, v in controls.items() if k != "reverse"], axis=0
    )
    matched = [controls[k] for k in ("base", "virtual")]
    total_cap = min(33, min(v["pending"] for v in matched) - 1)
    batch_cap = min(v["maxPending"] for v in matched) - 1
    receipt, (_, _, ref, layout, physical_y, data, _) = study.inspect(
        folder, feature, fitted
    )
    raw, _ = study._raw(folder, response, receipt["delta"])
    rows = data["rows"]
    y = physical_y.ravel()[rows]
    final = study._ordered(ref["margin"][:8], rows) > 0
    late = study.read(
        study._ordered(raw["h1"][:, study.ARMS.index("write")], rows), data["weight"]
    )
    joint = data["joint"]
    confirmed = ((joint > 0) & (late > 0)) | ((joint < 0) & (late < 0))
    outputs = {
        key: limits(
            elig, joint, final, y, layout, target, omitted, total_cap, batch_cap
        )
        for key, elig in (("confirmed", confirmed), ("reopen", joint != 0))
    }
    w = m["arms"]["write"]
    if (
        outputs["confirmed"]["initialHits"] != w["hits"]
        or outputs["confirmed"]["mandatoryByBatch"] != w["pendingByBatch"]
    ):
        raise ArithmeticError("Changed confirmation or batch layout")
    return dict(
        trainingOnly=True,
        oracle=True,
        minimumHits=target,
        minimumOmittedHits=omitted.tolist(),
        response=response,
        **outputs,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
