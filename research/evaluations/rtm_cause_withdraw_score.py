"""R918. Summarize overlapping withdrawals at environment level."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_cause_withdraw as study
import torch

prior = study.prior
summary = prior.prior.summary
phases = prior.prior.phases


def differences(paths, step, early, base, y):
    assert len(paths) == 384 and base.shape == y.shape == (384, 64)
    gain = np.zeros((384, 8, 17))
    valid = np.zeros_like(gain, dtype=bool)
    for i, records in enumerate(paths):
        assert len(records) == 8
        for j, v in enumerate(records):
            a = step[i, j]
            n = min(64 - a, 17)
            assert len(v) == n and abs(v[0] - early[i, j]) <= 1e-10
            assert np.isfinite(v).all() and min(v) >= 0 and max(v) <= 1
            target = y[i, a : a + n]
            gain[i, j, :n] = (np.array(v) - target) ** 2 - (
                base[i, a : a + n] - target
            ) ** 2
            valid[i, j, :n] = True
    return gain.reshape(3, 128, 8, 17), valid.reshape(3, 128, 8, 17)


def estimate(gain, valid):
    count = valid.sum((-1, -2))
    return np.divide(
        (gain * valid).sum((-1, -2)),
        count,
        out=np.zeros_like(count, dtype=float),
        where=count > 0,
    ), count


def report(path):
    data = study.b.fresh.read(path)
    before, ref = prior.read(913, "914-local")
    full, arc = prior.read(915, "915-reliability")
    assert data["run"] == 918 and data["from"] == [ref["inputs"], arc["inputs"]]
    assert [s["version"] for s in data["sets"]] == list(study.audit.VERSIONS)
    _, t, y, _, novel, _ = study.replay.checks.geometry.inputs()
    raw = before.reshape(384, 8, 9)
    step = raw[..., 0].astype(int)
    base = full[..., 0, 1:6:2].sum(-1).reshape(384, 64)
    paths = [p for s in data["sets"] for p in s["paths"]]
    gain, valid = differences(paths, step, raw[..., 3], base, y.reshape(384, 64))
    disagreement = (raw[..., 1] != raw[..., 2]).reshape(3, 128, 8)
    restored = max(s["restoredMax"] for s in data["sets"])
    assert restored <= 1e-10
    outputs = {}
    for name, slice0 in (
        ("now", slice(0, 1)),
        ("next4", slice(1, 5)),
        ("later", slice(5, 17)),
    ):
        use = valid[..., slice0]
        val = gain[..., slice0]
        each, n = estimate(val, use)
        assert n.min() > 0
        panels = {}
        for i, k in enumerate(phases.IDS):
            row = summary.compare(each[i])
            row["novel"] = float(each[i, novel[i]].mean())
            row["pass"] = row["pass"] and row["novel"] >= 0
            panels[k] = row
        groups = {}
        for key, mask in (
            ("disagree", disagreement),
            ("agree", ~disagreement),
            ("matched", t[..., None]),
            ("unmatched", ~t[..., None]),
        ):
            means, count = estimate(val, use & mask[..., None])
            groups[key] = {
                "environments": int((count > 0).sum()),
                "gain": float(means[count > 0].mean()),
                "pairs": int(count.sum()),
            }
        outputs[name] = {
            "panels": panels,
            "groups": groups,
            "pairs": int(n.sum()),
            "gain": float(each.mean()),
        }
    old = json.loads((prior.ROOT / "rtm-autoresearch-913-recheck.json").read_bytes())
    np.testing.assert_allclose(
        outputs["now"]["gain"], old["groups"]["all"]["gain"], atol=1e-10, rtol=0
    )
    return {
        "run": 918,
        "inputDigest": study.trial.digest(data),
        "withdrawals": 3072,
        "newTargets": 0,
        "restoredMax": restored,
        "results": outputs,
        "pass": all(s["pass"] for s in outputs["next4"]["panels"].values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    torch.set_num_threads(1)
    study.b.decoder.print_report(report(parser.parse_args().input))
