"""R1314. Bound timing decisions separately from schedule choices at simultaneous stops."""

import json

import numpy as np
import rtm_trust_route_gate as gate
import torch

b, study = gate.b, gate.study
LOCK = "6ca4e87f04157d371ee8cdef0421c468e363e2e7f7ac6064523a984fd336d7ce"


def minimum(cost, allow, locked, side):
    available = np.logical_or(~locked[..., None], np.arange(2) == side)
    keep = allow & available[:, 0, :, None] & available[:, 1, None, :]
    assert keep.any((1, 2)).all()
    valid = np.where(keep, cost, np.inf).reshape(len(cost), 4)
    return valid.min(1), valid.argmin(1)


def report():
    data = b.fresh.read(gate.PATH)
    raw = b.fresh.read(gate.route.PATH)
    doc = b.fresh.read(study.PATH)
    prev = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1313-gate.json").read_bytes()
    )
    ref = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1309-reroute.json").read_bytes()
    )
    assert (
        gate.digest(data) == LOCK == prev["source"]
        and gate.digest(raw) == data["grid"] == gate.LOCK
    )
    assert gate.digest(doc) == raw["source"] == gate.route.LOCK == ref["source"]
    _, y, _ = study.plan.age.controls()["pairs"]
    pred = np.asarray(
        [[row[k]["joint"] for k in raw["names"]] for row in doc["paths"]]
    )[..., 1].sum(-1)
    names = [k.replace("_stale", "_persist") for k in raw["names"]]
    loss = ((pred - y.reshape(128, 1, 64)) ** 2).mean(-1).reshape(64, 2, 8)
    ref0 = min(ref["brier"].values())
    allowed = np.asarray(raw["grid"])[..., 0].astype(bool)
    tie = np.asarray([r["tie"] for r in data["first"]]).reshape(64, 2)
    assert tie.sum() == 90
    output = {}
    for i in range(4):
        for j in range(4, 8):
            key = names[i] + "+" + names[j]
            idx = np.array([i, j])
            ok = allowed[:, idx][:, :, idx]
            v = loss[:, :, idx]
            cost = (v[:, 0, :, None] + v[:, 1, None, :]) / 2
            scores = {}
            for label, mask in (
                ("tie", tie),
                ("different", ~tie),
                ("free", np.zeros_like(tie)),
            ):
                for side, suffix in enumerate("CR"):
                    val, choices = minimum(cost, ok, mask, side)
                    assert np.all(val <= cost[:, side, side] + 1e-12)
                    scores[label + suffix] = {
                        "gain": float(ref0 - val.mean()),
                        "choices": choices.tolist(),
                    }
            assert scores["freeC"] == scores["freeR"]
            oracle = prev["oracle"][key]
            assert abs(scores["freeC"]["gain"] - oracle["bound"]) < 1e-12
            assert all(
                row["gain"] <= oracle["bound"] + 1e-12 for row in scores.values()
            )
            assert (
                max(v["gain"] for v in oracle["cuts"].values())
                <= scores["tieC"]["gain"] + 1e-12
            )
            output[key] = scores
    return {
        "run": 1314,
        "source": LOCK,
        "pairs": 64,
        "newTargets": 0,
        "eligible": False,
        "maxima": {
            k: max(row[k]["gain"] for row in output.values())
            for k in next(iter(output.values()))
        },
        "detail": output,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
