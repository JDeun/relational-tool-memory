"""R919. Verify overlap, recovery, replay cost, matched and novel errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_cause_hold as hold
import torch

single = hold.single
prior, b, trial = single.prior, single.b, single.trial
summary, phases = prior.prior.summary, prior.prior.phases


def verify(source, raw, original):
    archive = b.fresh.read(prior.ROOT / "rtm-autoresearch-918-inputs.json.gz")
    ref = json.loads((prior.ROOT / "rtm-autoresearch-918-withdraw.json").read_bytes())
    assert trial.digest(archive) == ref["inputDigest"]
    assert source["from"] == archive["from"] and source["run"] == 919
    assert [s["version"] for s in source["sets"]] == list(single.audit.VERSIONS)
    segments = [row for group in source["sets"] for row in group["paths"]]
    withdrawn = [row for group in archive["sets"] for row in group["paths"]]
    assert len(segments) == len(withdrawn) == 384
    known = original.reshape(384, 64)
    stats, preds = {}, {}
    for k in hold.NAMES:
        z = np.asarray([r[k] for r in segments])
        assert z.shape == (384, 64, 3) and np.isfinite(z).all()
        assert z[..., 0].min() >= 0 and z[..., 0].max() <= 1
        checks = []
        for j, row in enumerate(raw.reshape(384, 8, 9)):
            times = row[:, 0].astype(int)
            diff = row[:, 1] != row[:, 2]
            for i in range(64):
                take = (times < i) & (times >= i - 4)
                if k != "all":
                    take &= diff == (k == "conflict")
                count = int(take.sum())
                assert z[j, i, 1] == count and z[j, i, 2] == (
                    i - min(times[take]) + 1 if count else 0
                )
                if count == 0:
                    checks.append(z[j, i, 0] - known[j, i])
                if count == 1:
                    idx = np.flatnonzero(take)[0]
                    checks.append(z[j, i, 0] - withdrawn[j][idx][i - times[idx]])
        peak = float(np.abs(checks).max())
        assert peak <= 1e-10
        stats[k] = {
            "affected": int((z[..., 1] > 0).sum()),
            "multiple": int((z[..., 1] > 1).sum()),
            "extraStepsStandalone": int(z[..., 2].sum()),
            "maxZeroOrSingleError": peak,
        }
        preds[k] = z[..., 0].reshape(original.shape)
    return preds, stats


def report(path):
    data = b.fresh.read(path)
    raw, local = prior.read(913, "914-local")
    full, arc = prior.read(915, "915-reliability")
    assert data["from"] == [local["inputs"], arc["inputs"]]
    base = full[..., 0, 1:6:2].sum(-1).reshape(3, 128, 64)
    pred, cost = verify(data, raw, base)
    _, t, y, phase, novel, _ = single.replay.checks.geometry.inputs()
    loss = {k: (v - y) ** 2 for k, v in pred.items()}
    delta = (base - y) ** 2 - loss["conflict"]
    collisions = (raw[..., 1] != raw[..., 2]).sum(-1).reshape(3, 128)
    panels = {}
    for i, k in enumerate(phases.IDS):
        row = summary.compare(delta[i])
        row["novel"] = float(delta[i, novel[i]].mean())
        row["controls"] = {
            m: float((loss[m][i] - loss["conflict"][i]).mean())
            for m in ("agree", "all")
        }
        row["pass"] = (
            row["pass"]
            and row["gain"] >= 0.0005
            and row["novel"] >= 0
            and min(row["controls"].values()) > 0
        )
        panels[k] = row
    by = {k: float(delta[phase == i].mean()) for i, k in enumerate(phases.NAMES)}
    scopes = {
        k: {"n": int(mask.sum()), "gain": float(delta[mask].mean())}
        for k, mask in (
            ("matched", t),
            ("unmatched", ~t),
            ("none", collisions == 0),
            ("one", collisions == 1),
            ("multiple", collisions >= 2),
        )
    }
    return {
        "run": 919,
        "heldTargets": y.size,
        "newTargets": 0,
        "inputs": trial.digest(data),
        "cost": cost,
        "panels": panels,
        "phase": by,
        "scopes": scopes,
        "pass": by["inspectionFault"] >= -0.005
        and all(x["pass"] for x in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().input))
