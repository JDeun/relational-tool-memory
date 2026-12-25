"""Separability, gate ceilings and a tool-level paired sign reference."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_probe_study as study
from rtm_repair_memodaydory_probe_signal import _unit


def ceiling(correct, layout, direct, extra):
    if (
        correct.shape != (3, 8, 8)
        or correct.dtype != np.bool_
        or layout.shape != (8, 4)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected three decisions and unique physical slots")
    row = correct.any(axis=0).reshape(8, 4, 2).sum(axis=2)
    pair = correct.reshape(3, 8, 4, 2).sum(axis=3).max(axis=0)
    best = max([*extra, *(v["hits"] for v in direct.values())])
    omitted = np.max([v["omissionHits"] for v in direct.values()], axis=0)
    out = {}
    for label, x in (("perRow", row), ("perPair", pair)):
        by = np.zeros(8, dtype=np.int64)
        np.add.at(by, layout // 4, x)
        total = int(by.sum())
        gaps = total - by - omitted
        out[label] = {
            "hits": total,
            "scenarioHits": by.tolist(),
            "fullGap": total - best,
            "omissionGaps": gaps.tolist(),
            "possible": bool(total > best and gaps.min() > 0),
        }
    return out


def sign_test(gaps):
    delta = np.asarray(gaps, dtype=np.int64)
    if delta.shape != (8,):
        raise ValueError("Expected one signed difference per tool")
    s = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    at_least = int((s @ delta >= delta.sum()).sum())
    return {
        "byTool": delta.tolist(),
        "atLeast": at_least,
        "total": 256,
        "fraction": at_least / 256,
    }


def audit(folder, prediction, seal):
    table = study.checked(folder, prediction)
    summary = study.audit(folder, prediction, seal)
    if summary != json.loads((folder / "scores.json").read_text()):
        raise ArithmeticError("Primary scores changed")
    y, layout = study.outcomes(study.calls.load(folder / "targets.json", seal, True))
    with np.load(folder / "heads.npz", allow_pickle=False) as f:
        w = f["individual"][2]
    metrics = summary["metrics"]
    arms = metrics["arms"]
    ref = {k: arms[k] for k in metrics["direct"]}
    bits = dict(zip(study.worker.ARMS, table["bits"].transpose(1, 0, 2), strict=True))
    xs = {
        "write": table["positive"],
        "reverse": table["reverse"],
        "31individual": table["h31"],
        "virtual": table["h31"].astype(float) + table["delta"].astype(float),
    }
    values = {k: _unit(x.astype(float)) @ w for k, x in xs.items()}
    for k, v in values.items():
        if not np.array_equal(v > 0, bits[k]):
            raise ArithmeticError("End score mismatch")
    changes = {}
    write = bits["write"]
    for k, v in values.items():
        if k == "write":
            continue
        moved = write != bits[k]
        changes[k] = {
            "disagree": int(moved.sum()),
            "fix": int((moved & (write == y)).sum()),
            "loss": int((moved & (write != y)).sum()),
            "maxScoreGap": float(abs(values["write"] - v).max()),
        }
    both = (write != bits["virtual"]) & (write != bits["31individual"])
    good = np.stack([bits[k] == y for k in ("write", "31individual", "reverse")])
    gaps = np.subtract(
        arms["write"]["scenarioHits"], arms["31individual"]["scenarioHits"]
    )
    return {
        "prediction": prediction,
        "targets": seal,
        "diagnosticOnly": True,
        "comparisons": changes,
        "changedVsBoth": int(both.sum()),
        "correctVsBoth": int((both & (write == y)).sum()),
        "bounds": ceiling(
            good, layout, ref, [arms[k]["hits"] for k in ("legacy", "reverse")]
        ),
        "signReference": sign_test(gaps),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
