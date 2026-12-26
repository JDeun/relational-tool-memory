"""Independent scalar audit of the sealed 11-arm comparison, after formal scoring."""

import numpy as np

_DIRECT = (0, 3, 4, 5, 6, 8, 9, 10)
_MATCHED = (0, 3, 4, 5, 6, 7)


def _array(x, shape, dtype, name):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Invalid {name}")
    return x


def _resources(raw):
    ns, peak, baseline = (
        _array(raw[key], (3, 11, 8), np.int64, key)
        for key in ("ns", "peak", "baseline")
    )
    gaps = {name: [] for name in ("time", "peak", "extra")}
    for repeat in range(3):
        costs = []
        for arm in range(11):
            elapsed = high = extra = 0
            for batch in range(8):
                idx = repeat, arm, batch
                dt, rss, start = int(ns[idx]), int(peak[idx]), int(baseline[idx])
                if dt <= 0 or start <= 0 or rss < start:
                    raise ValueError("Invalid child resource sample")
                elapsed += dt
                high = max(high, rss)
                extra = max(extra, rss - start)
            costs.append((elapsed, high, extra))
        for i, key in enumerate(gaps):
            gaps[key].append([costs[arm][i] - costs[2][i] for arm in _DIRECT])
    return gaps


def _accuracy(bits, truth, layout):
    hits = [0] * 11
    both = [0] * 11
    by = [[0] * 8 for _ in range(11)]
    for arm in range(11):
        for batch, pair in np.ndindex(8, 4):
            scenario = int(layout[batch, pair]) // 4
            correct = sum(
                int(bits[arm, batch, row] == truth[batch, row])
                for row in (2 * pair, 2 * pair + 1)
            )
            hits[arm] += correct
            both[arm] += int(correct == 2)
            by[arm][scenario] += correct

    gaps = []
    for direct in _DIRECT:
        gaps.append(
            [
                sum(by[2][s] - by[direct][s] for s in range(8) if s != omit)
                for omit in range(8)
            ]
        )
    return {
        "hits": hits,
        "both": both,
        "scenarioHits": by,
        "direct": list(_DIRECT),
        "leaveOneOutByDirect": gaps,
        "leaveOneOut": [min(column) for column in zip(*gaps, strict=True)],
        "accuracy": all(hits[2] > hits[j] for j in range(11) if j != 2),
        "robust": all(value > 0 for row in gaps for value in row),
    }


def _mechanism(raw, bits, truth):
    shape = (11, 8, 8)
    scores = _array(raw["final"], shape, np.float32, "final")
    gate = _array(raw["gate"], (11, 8, 4), np.float32, "gate")
    amplitude = _array(raw["amplitude"], shape, np.float32, "amplitude")
    states = raw["h42"]
    if type(states) is not np.ndarray or states.ndim != 4 or not states.shape[-1]:
        raise ValueError("Invalid hidden width")
    _array(states, (*shape, states.shape[-1]), np.float32, "h42")
    delta = _array(raw["delta"], states.shape, np.float32, "delta")
    versus = {
        str(j): {"changedMargins": 0, "flips": 0, "gains": 0, "losses": 0}
        for j in _MATCHED
    }
    gated = active = written = inactive = 0
    for b, pair in np.ndindex(8, 4):
        enabled = bool(gate[2, b, pair] != 0)
        gated += int(enabled)
        for row in (2 * pair, 2 * pair + 1):
            cand = (2, b, row)
            use = bool(amplitude[cand] != 0)
            if use and not enabled:
                raise ValueError("Active amplitude without a gate")
            active += int(use)
            before = states[cand]
            if before.tobytes() != states[0, b, row].tobytes():
                raise ValueError("Different pre-write states")
            if use:
                after = np.add(before, delta[cand], dtype=np.float32)
                if not np.isfinite(after).all():
                    raise ValueError("Nonfinite state after addition")
                written += int(after.tobytes() != before.tobytes())
            else:
                inactive += 1
                for arm in (2, 7):
                    if delta[arm, b, row].any() or (
                        scores[arm, b, row].tobytes() != scores[0, b, row].tobytes()
                    ):
                        raise ValueError(f"Inactive row changed in arm {arm}")
            for arm in (2, *_MATCHED):
                if bits[arm, b, row] != (scores[arm, b, row] > 0):
                    raise ValueError(f"Decision and margin disagree in arm {arm}")
            for arm in _MATCHED:
                other = arm, b, row
                record = versus[str(arm)]
                record["changedMargins"] += int(scores[cand] != scores[other])
                if bits[cand] != bits[other]:
                    record["flips"] += 1
                    right = bits[cand] == truth[b, row]
                    record["gains" if right else "losses"] += 1
    return {
        "funnel": {
            "gatedPairs": gated,
            "activeRows": active,
            "writtenRows": written,
            **versus["0"],
        },
        "inactiveRows": inactive,
        "inactiveExact": True,
        "versus": versus,
    }


def audit(raw, yes, layout):
    """Recount the registered gates, without changing the scoring pipeline.

    Accuracy gaps use candidate minus direct, indexed by direct and omitted
    scenario. Resource margins use direct minus candidate, indexed by repeat
    and direct, in nanoseconds or bytes. Positive always favors arm 2.
    The write funnel compares arm 2 to arm 0. A written row changes at
    least one stored FP32 component after addition. Gains and losses in
    versus are relative to each named comparator across all 64 endpoints.
    """
    if type(yes) is not np.ndarray or yes.shape not in ((8, 4, 2), (8, 8)):
        raise ValueError("Expected paired decisions for eight batches")
    truth = _array(yes, yes.shape, np.bool_, "truth").reshape(8, 8)
    _array(layout, (8, 4), np.int64, "layout")
    if sorted(layout.flat) != list(range(32)):
        raise ValueError("Invalid scenario assignment")
    bits = _array(raw["bits"], (11, 8, 8), np.bool_, "bits")
    report = _accuracy(bits, truth, layout)
    report.update(_mechanism(raw, bits, truth))
    margins = _resources(raw)
    report["resourceMargins"] = margins
    for key, table in margins.items():
        report[key] = all(value > 0 for row in table for value in row)
    report["superior"] = all(
        report[k] for k in ("accuracy", "robust", "time", "peak", "extra")
    )
    return report


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    import rtm_regex_alert as io
    from rtm_repair_memodaydory_slope_prepare import SEEDS, design, targets

    folder, seal = Path(sys.argv[1]), sys.argv[2]
    saved = [
        json.loads((folder / (k + ".json")).read_text())
        for k in ("checks", "scores", "detail")
    ]
    if any(item["seal"] != seal for item in saved):
        raise ValueError("Finish registered post-seal scoring first")
    raw = io.load(folder / "devrun.json", seal)
    data = audit(raw, targets(SEEDS[1])[0].reshape(8, 8), design(SEEDS[1])[1])
    score = saved[1]
    for k in (
        "hits",
        "both",
        "scenarioHits",
        "direct",
        "leaveOneOutByDirect",
        "leaveOneOut",
        "accuracy",
        "robust",
        "time",
        "peak",
        "extra",
        "superior",
    ):
        if score[k] != data[k]:
            raise ValueError(f"Mismatch in {k}")
    for k, gaps in data["resourceMargins"].items():
        if score["passesByRepeatAndDirect"][k] != (np.asarray(gaps) > 0).tolist():
            raise ValueError(f"Margin mismatch in {k}")
    print(json.dumps({"seal": seal, **data}, sort_keys=True, allow_nan=False))
