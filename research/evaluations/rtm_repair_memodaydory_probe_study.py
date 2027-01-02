"""Verify sealed predictions independently, then join the once-only held-out calls."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_probe_call as calls
import rtm_repair_memodaydory_probe_pass as worker
import rtm_repair_memodaydory_probe_prepare as prepare
from rtm_repair_memodaydory_probe_restore import verify
from rtm_repair_memodaydory_probe_score import summarize
from rtm_repair_memodaydory_probe_signal import propose


def same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def checked(folder, prediction):
    path = folder / "pass.json"
    data = io.load(path, prediction)
    manifest = json.loads(path.read_text())
    if not manifest.pop("torch") or manifest != {
        **worker.expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected collection")
    specs = {}
    for keys, dt, shape in (
        (
            "h25 h27 h31 h42 positive reverse erase reapply delta legacyDelta",
            np.float32,
            (8, 3072),
        ),
        (
            "margin zeroMargin legacyMargin old_average old_proxy old_vote old_amplitude",
            np.float32,
            (8,),
        ),
        ("old_gate", np.float32, (4,)),
        ("u message a", np.float64, (8,)),
        ("c q trust", np.float64, (4,)),
        ("direction", np.float64, (3072,)),
        ("bits", np.bool_, (len(worker.ARMS), 8)),
        ("lengths", np.int64, (8,)),
    ):
        for k in keys.split():
            specs[k] = (dt, (8, *shape))
    if set(data) != set(specs) or any(
        v.dtype != specs[k][0] or v.shape != specs[k][1] or not np.isfinite(v).all()
        for k, v in data.items()
    ):
        raise ValueError("Unexpected arrays")
    if data["lengths"].min() <= 0:
        raise ValueError("Invalid token count")
    for a, b in (("erase", "h31"), ("reapply", "positive"), ("zeroMargin", "margin")):
        if not same(data[a], data[b]):
            raise ArithmeticError("Physical parity failed at " + a)
    return data


def earlier(folder):
    prior = calls.load(folder / "history.json", prepare.HISTORY, False)
    result = []
    for name, seal, actual in (
        ("heads", worker.PARAMS, prepare.train(folder.parent)),
        ("questions", worker.QUESTIONS, prepare.inputs(prior)),
    ):
        path = folder / (name + ".npz")
        if io.sha(path) != seal:
            raise ValueError("Changed model inputs")
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(actual) or any(
                not same(f[k], v) for k, v in actual.items()
            ):
                raise ArithmeticError("Inputs do not reproduce")
        result.append(actual)
    return prior, result[0], result[1]["history"]


def trace(data, params, history):
    totals = {}
    drift = radius = discrepancy = 0.0
    changes = active = 0
    for b, hist in enumerate(history):
        row = {k: v[b] for k, v in data.items()}
        x = row["h27"]
        s = propose(row["h25"], x, hist, params)
        for k, v in s.items():
            d = float(np.max(abs(v.astype(float) - row[k].astype(float))))
            if d > (2e-6 if k == "delta" else 1e-9):
                raise ArithmeticError("Unexpected " + k)
            discrepancy = max(discrepancy, d)
        old = {
            k.removeprefix("old_"): v for k, v in row.items() if k.startswith("old_")
        }
        if not same(worker.decide(row, s, old, hist, params), row["bits"]):
            raise ArithmeticError("Inconsistent predictions")
        check = verify(row["h25"], x, hist, params)
        for k, v in check.items():
            totals[k] = totals.get(k, 0) + int(v)
        post = np.where(row["delta"] != 0, x + row["delta"], x)
        w = params["individual"][1]
        r = x.astype(float) @ w
        t = post.astype(float) @ w
        drift = max(drift, float(np.max(abs(t - r) / (1 + abs(r)))))
        radius = max(
            radius,
            float(
                (
                    np.linalg.norm(row["delta"].astype(float), axis=1)
                    / np.linalg.norm(x.astype(float), axis=1)
                ).max()
            ),
        )
        changes += int(((r > 0) != (t > 0)).sum())
        active += int((row["delta"] != 0).any(axis=1).sum())
    out = {
        "changedSignsAt27": changes,
        "maxScaledProjectionDrift": drift,
        "maxDeltaRatio": radius,
        "maxHostDifference": discrepancy,
        "activeRows": active,
        "historyReplay": totals,
        "changedAt31": int((data["positive"] != data["h31"]).any(axis=2).sum()),
        "reverseAt31": int((data["reverse"] != data["h31"]).any(axis=2).sum()),
        "legacyRows": int((data["legacyDelta"] != 0).any(axis=2).sum()),
        "tokens": int(data["lengths"].sum()),
        "padded": int(8 * data["lengths"].max(axis=1).sum()),
        "physicalParity": True,
        "reconstructedDecisions": True,
    }
    out["preserved"] = changes == 0 and radius <= 0.050001
    return out


def outcomes(target):
    flip, layout = prepare.arrangement()
    labels = np.empty((8, 8), dtype=bool)
    for b, group in enumerate(layout):
        for j, slot in enumerate(group):
            tool = int(slot // 4)
            question = int(slot // 2 % 2)
            for side in (0, 1):
                setting = side ^ int(flip[tool])
                labels[b, 2 * j + side] = target[tool, 2, setting]["bits"][question]
    return labels, layout


def contrasts(past, target):
    # The +/- direction always refers to increasing the original setting
    # index, regardless of the side used for presentation.
    out = {}
    for i, s in enumerate(calls.SPECS):
        rows = [past, past, target]
        by_question = []
        for q in range(2):
            by_question.append(
                [
                    int(d[i, k, 1]["bits"][q]) - int(d[i, k, 0]["bits"][q])
                    for k, d in enumerate(rows)
                ]
            )
        out[s["name"]] = by_question
    return out


def audit(folder, prediction, seal):
    table = checked(folder, prediction)
    past, params, history = earlier(folder)
    checks = trace(table, params, history)
    path = folder / "targets.json"
    target = calls.load(path, seal, True)
    observed = json.loads(path.read_text())
    if (
        observed["predictions"] != prediction
        or observed["python"]
        != json.loads((folder / "history.json").read_text())["python"]
    ):
        raise ValueError("Held-out execution does not match")
    y, layout = outcomes(target)
    bits = {k: table["bits"][:, j] for j, k in enumerate(worker.ARMS)}
    metrics = summarize(
        bits, y, layout, table["trust"], (table["delta"] != 0).any(axis=2)
    )
    return {
        "registration": calls.REG,
        "predictions": prediction,
        "targets": seal,
        "history": prepare.HISTORY,
        "toolEffects": contrasts(past, target),
        "checks": checks,
        "metrics": metrics,
        "advance": checks["preserved"] and metrics["passed"],
        "adoption": False,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
