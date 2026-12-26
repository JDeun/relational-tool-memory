"""R1572. Certified ceilings when lifetime weights may change only at boundaries."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_carry_window_score as trial
import torch

b, root, prior = trial.b, trial.root, trial.trial.prior
direct = prior.previous.direct
LOCK = "acc406b9deabd70ea0074928eb59eaf17b5c11e249390d694f8fe2e6e9c2b4b6"


def bound(v, y):
    # Each row is one independent decision. Padded entries are all zero.
    assert v.shape == (*y.shape, 4)
    cost = ((v - y[..., None]) ** 2).sum(1)
    hard = cost.min(-1)
    p = np.take_along_axis(v, cost.argmin(-1)[:, None, None], -1)[..., 0]
    loss = hard.copy()
    if y.shape[1] > 1:
        for size in (2, 3, 4):
            for face in combinations(range(4), size):
                anchor = v[:, :, face[0]]
                a = v[:, :, face[1:]] - anchor[..., None]
                step = (np.linalg.pinv(a, rcond=1e-12) @ (y - anchor)[..., None])[
                    ..., 0
                ]
                w = np.column_stack([1 - step.sum(-1), step]).clip(0, 1)
                w /= w.sum(-1, keepdims=True)
                q = (v[:, :, face] * w[:, None, :]).sum(-1)
                error = ((q - y) ** 2).sum(-1)
                improve = error < loss
                p[improve] = q[improve]
                loss[improve] = error[improve]
    else:
        p = y.clip(v.min(-1), v.max(-1))
        loss = ((p - y) ** 2).sum(-1)
    gap = (2 * ((y - p)[..., None] * (v - p[..., None])).sum(1)).max(-1).clip(min=0)
    return hard, loss, gap


def pack(v, y, start):
    assert start.dtype == np.bool_ and start.shape == y.shape and start[:, 0].all()
    offsets = np.flatnonzero(start)
    group = start.ravel().cumsum() - 1
    position = np.arange(y.size) - offsets[group]
    target = np.zeros((len(offsets), position.max() + 1))
    pred = np.zeros((*target.shape, 4))
    target[group, position] = y.ravel()
    pred[group, position] = v.reshape(-1, 4)
    return pred, target


def limits(v, y, receipt, best):
    base = float(((v[..., 0] - y) ** 2).mean())
    out = {}
    for size in (64, 16, 8, 4, 1, "receipt"):
        starts = (
            receipt.copy()
            if size == "receipt"
            else np.broadcast_to(np.arange(64) % size == 0, y.shape).copy()
        )
        starts[:, 0] = True
        hard, loss, gap = bound(*pack(v, y, starts))
        err = float(loss.sum() / y.size)
        extra = float(gap.sum() / y.size) + 1e-12
        assert err <= hard.sum() / y.size + 1e-12 and extra < 1e-8
        out[str(size)] = {
            "decisions": int(starts.sum()),
            "hard": float(best - hard.sum() / y.size),
            "gain": best - err,
            "gap": extra,
            "upper": best - err + extra,
            "vsRemovedUpper": base - err + extra,
        }
    for a, c in ((64, 16), (16, 8), (8, 4), (4, 1), (64, "receipt"), ("receipt", 1)):
        assert out[str(a)]["gain"] <= out[str(c)]["upper"]
    return out


def sources(folder):
    path = root / "rtm-autoresearch-1571-window.json"
    assert b.decoder.sha256_file(path) == LOCK
    old = json.loads(path.read_bytes())
    win = b.fresh.read(trial.trial.PATH)
    internal = b.fresh.read(prior.INTERNAL)
    ext = b.fresh.read(prior.study.PATH)
    assert prior.digest(win) == trial.LOCK and old["forecasts"] == trial.LOCK
    assert (
        prior.digest(internal) == trial.prior.trial.LOCK
        and prior.digest(ext) == prior.LOCK
    )
    data, manifest, x = prior.study.inputs()
    checks = []
    for item in data["sets"][4:]:
        v = item["version"]
        factors = prior.replay.state.factors.load(folder, v)
        assert (
            prior.replay.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        checks.append(factors[-1] != 1.0)
    receipt = np.stack(checks).reshape(prior.replay.shape)
    assert (receipt.sum(-1) == 8).all()
    streams = {}
    for m, p in win["predictions"].items():
        raw, key = (
            (internal, "sequence_" + m)
            if m in prior.replay.models
            else (ext, "span_" + m)
        )
        assert m in (*prior.replay.models, "linear", "bilinear")
        rows = raw["predictions"]
        streams[m] = np.stack(
            [x[..., 1].sum(-1), rows[key + "_current"], p, rows[key + "_carry"]], -1
        )
    return old, receipt, streams


def run(folder):
    old, receipt, streams = sources(folder)
    _, x, _, y, _, _ = direct.load()
    assert np.isin(y, [0, 1]).all()
    panels = {}
    for i, k in enumerate(direct.phases.IDS):
        refs = [r["panels"][k] for r in old["models"].values()]
        winner = refs[0]["best"]
        best = min(r["brier"] + min(0, min(r["margins"].values())) for r in refs)
        for r in refs:
            assert (
                r["best"] == winner
                and abs(r["brier"] + r["margins"][winner] - best) < 1e-12
            )
        result = {}
        for m, values in streams.items():
            v = values[i]
            np.testing.assert_array_equal(v[..., 0], x[i, ..., 1].sum(-1))
            loss = ((v - y[i, ..., None]) ** 2).mean((0, 1))
            if m in old["models"]:
                ref = old["models"][m]["panels"][k]
                assert abs(loss[2] - ref["brier"]) < 1e-12
                assert (
                    abs(loss[3] - loss[2] - ref["margins"]["sequence_" + m + "_carry"])
                    < 1e-12
                )
            else:
                for ref in refs:
                    assert (
                        abs(loss[2] - ref["brier"] - ref["margins"]["window_" + m])
                        < 1e-12
                    )
            result[m] = limits(v, y[i], receipt[i], best)
        panels[k] = {"best": winner, "brier": best, "models": result}
    return {
        "run": 1572,
        "parent": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(run(parser.parse_args().folder))
