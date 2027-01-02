"""Post-seal counterfactual bounds. Invoke only after all three flow checks."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_after42_bound import DIRECT, C, analyze


def exhaustive(raw, target, layout, summary):
    """Independently modify each selected batch then compare all arms."""
    pending = ~(raw["strong"][C] | raw["sent"][C])
    active = pending & (raw["amplitude"][C] != 0)
    eligible = {"unrestricted": 255, "pending": 0, "activePending": 0}
    for key, rows in (("pending", pending), ("activePending", active)):
        eligible[key] = sum(1 << b for b in range(8) if rows[b].any())
    scenario = np.repeat(layout // 4, 2, axis=1)
    totals = raw["ns"].astype(object).sum(axis=2)
    high = raw["peak"].max(axis=2)
    extra = (raw["peak"] - raw["baseline"]).max(axis=2)
    wins = []
    original = raw["bits"] == target
    for mask in range(256):
        choice = [b for b in range(8) if mask & (1 << b)]
        correct = original.copy()
        correct[C, choice] |= active[choice]
        hits = correct.sum(axis=(1, 2))
        if mask == 0 and int(hits[C]) != summary["observedHits"]:
            raise ValueError("Incorrect unmodified hits")
        gaps = []
        for s in range(8):
            counts = correct[:, scenario != s].sum(axis=1)
            gaps.append(int(counts[C] - max(counts[j] for j in DIRECT)))
        gap = int(hits[C] - max(hits[j] for j in range(19) if j != C))
        accuracy = gap > 0 and min(gaps) > 0
        ns = raw["ns"][:, C].copy()
        peak = raw["peak"][:, C].copy()
        base = raw["baseline"][:, C]
        ns[:, choice] = 1
        peak[:, choice] = base[:, choice]
        time = [sum(map(int, v)) for v in ns]
        whole = peak.max(axis=1).tolist()
        added = (peak - base).max(axis=1).tolist()
        resource = all(
            time[r] < totals[r, j] and whole[r] < high[r, j] and added[r] < extra[r, j]
            for j in DIRECT
            for r in range(3)
        )
        wins.append((mask, accuracy, resource))
        for name, allowed in eligible.items():
            if mask != allowed:
                continue
            expected = summary["families"][name]["allAllowed"]
            if (
                expected["mask"] != mask
                or expected["maxHits"] != hits[C]
                or expected["gapVsBestOther"] != gap
                or expected["leaveOneOutVsBestDirect"] != gaps
                or expected["floors"]
                != {"timeNs": time, "peakBytes": whole, "extraBytes": added}
            ):
                raise ValueError("Counterfactual endpoint mismatch")
    for name, allowed in eligible.items():
        family = summary["families"][name]
        domain = [row for row in wins if row[0] & ~allowed == 0]
        both = [m for m, a, r in domain if a and r]
        size = min((m.bit_count() for m in both), default=None)
        expected = {
            "masks": len(domain),
            "accuracyPassMasks": sum(bool(a) for _, a, _ in domain),
            "resourcePassMasks": sum(bool(r) for _, _, r in domain),
            "jointPassMasks": len(both),
            "minimumBatches": size,
            "minimumMasks": [m for m in both if m.bit_count() == size],
            "requiredBatches": [b for b in range(8) if all(m & (1 << b) for m in both)]
            if both
            else None,
            "ruledOut": not both,
        }
        if any(family[k] != v for k, v in expected.items()):
            raise ValueError("Counterfactual mask mismatch")
    return len(wins)


def report(folder, seal):
    from rtm_repair_memodaydory_flow_run import DIRECT as expected_direct
    from rtm_repair_memodaydory_flow_score import ASSIGNMENT
    from rtm_repair_memodaydory_slope_prepare import design, targets

    records = [
        json.loads((folder / (name + ".json")).read_text())
        for name in ("checks", "scores", "detail")
    ]
    checks, scores, detail = records
    if (
        any(row.get("seal") != seal for row in records)
        or not checks["flow"]["verified"]
        or scores["hits"] != detail["paired"]["hits"]
        or expected_direct != DIRECT
        or scores["direct"] != list(DIRECT)
    ):
        raise ValueError("Complete the original validation first")
    raw = io.load(folder / "flow.json", seal)
    target = targets(ASSIGNMENT)[0].reshape(8, 8)
    layout = design(ASSIGNMENT)[1]
    if (
        scores["hits"] != (raw["bits"] == target).sum(axis=(1, 2)).tolist()
        or scores["pairLayout"] != layout.tolist()
    ):
        raise ValueError("Wrong sealed inputs")
    summary = analyze(raw, target, layout)
    count = exhaustive(raw, target, layout, summary)
    if scores["superior"] != (
        summary["families"]["unrestricted"]["minimumBatches"] == 0
    ):
        raise ValueError("Unmodified gates disagree")
    return {"seal": seal, "masksChecked": count, **summary}


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
