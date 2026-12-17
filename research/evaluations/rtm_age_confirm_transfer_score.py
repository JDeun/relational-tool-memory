"""R1082/1083. Compare frozen corrections under the same signed verification."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_confirm_transfer as trial
import torch

b, root = trial.b, trial.root
old, earlier, direct = trial.prev, trial.comparison, trial.direct
models = earlier.prev
INPUTS = "05bca1d1d588775a6b250cda7f69a75654c8c9a618fd5106640f7e1ca2c83adf"
DIRECT = "710c346a3031022033ed795d3e44e07e26e623317b8ad464daf166a2ea1ac71f"


def controls():
    data = b.fresh.read(trial.PATH)
    frozen = b.fresh.read(trial.FORECASTS)
    audit = b.fresh.read(trial.study.PATH)
    assert trial.digest(data) == INPUTS and trial.digest(audit) == trial.audited.LOCK
    assert trial.digest(frozen) == DIRECT and frozen == trial.apply(data)
    ref, corrected, diff, plans, _ = old.load()
    idx = plans["immediate"][0].argmax(1)
    altered = diff[np.arange(len(idx)), idx]
    rows, inputs, p = earlier.controls()
    known = json.loads((root / "rtm-autoresearch-1074-direct.json").read_bytes())
    shared = json.loads((root / "rtm-autoresearch-1080-conditioned.json").read_bytes())
    assert (
        known["forecasts"] == earlier.LOCK and shared["forecasts"] == trial.audited.LOCK
    )
    losses = {}
    for k, (no, _, gains, phase) in old.deltas(
        ref, corrected, plans, targets=inputs
    ).items():
        paired = k == "pairs"
        prior, y, _ = inputs[k]
        prev = {n: (v - y) ** 2 for n, v in (prior | p[k]).items()}
        assert {n: float(v.mean()) for n, v in prev.items()} == known[k]["brier"]
        alt = {n: old.arrange(no - gain, paired) for n, gain in gains.items()}
        alt.update(
            {
                n: (old.base.shape(np.array(v), k) - y) ** 2
                for n, v in audit["predictions"].items()
            }
        )
        assert set(alt) == set(shared["panels"][k]["brier"]) and not set(prev) & set(
            alt
        )
        for n, v in alt.items():
            assert abs(float(v.mean()) - shared["panels"][k]["brier"][n]) < 1e-12
        outputs = {n: (np.array(v[k]) - y) ** 2 for n, v in frozen["outputs"].items()}
        changes = old.base.shape(np.broadcast_to(altered[:, None], ref.shape), k)
        losses[k] = (prev | alt | outputs, y, phase, changes)
    return rows, data["held"]["x"], losses


def compare(losses, key, extra=None):
    out = {}
    for k, (controls, y, phase, changed) in losses.items():
        current = controls.copy()
        if extra:
            current.update(
                {name: (values[k] - y) ** 2 for name, values in extra.items()}
            )
        loss = current[key]
        vs = {}
        for name, v in current.items():
            if name == key:
                continue
            r = trial.audited.inference.compare(v - loss, k == "pairs")
            r["pass"] = bool(
                r["gain"] >= 0.0005 and min(r["families"]) >= 0 and r["bounds"][0] > 0
            )
            vs[name] = r
        d = current["both"] - loss
        phases = [float(d[phase == i].mean()) for i in range(5)]
        out[k] = {
            "brier": {n: float(v.mean()) for n, v in current.items()},
            "vs": vs,
            "phaseVsBoth": phases,
            "agreementVsBoth": {
                name: float(d[mask].mean())
                for name, mask in (("same", ~changed), ("different", changed))
            },
            "pass": min(phases[1:]) >= 0 and all(v["pass"] for v in vs.values()),
        }
    return {"panels": out, "pass": all(v["pass"] for v in out.values())}


def verify(m, proof, path, *, panel_digest=None):
    count = 16384 if panel_digest else 12288
    prior = b.fresh.read(path)
    before, parent = models.verify(m, prior, dependence=True)
    assert (
        proof["run"] == (1085 if panel_digest else 1083)
        and proof["model"] == m
        and proof["inputs"] == (panel_digest or INPUTS)
    )
    assert (
        proof["trained"] == b.decoder.sha256_file(path) and proof["trainSeconds"] == 0
    )
    assert all(proof[k] == prior[k] for k in ("matrix", "report"))
    x = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert x.keys() == before.keys()
    assert all(v.shape == (count,) and np.isfinite(v).all() for v in x.values())
    assert all(
        0 <= x[k].min() <= x[k].max() <= 1
        for k in ("prior", "withdrawn", "frozen", "learned")
    )
    np.testing.assert_allclose(
        x["learned"] - x["frozen"], x["residual"], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        x["withdrawn"] - x["prior"], x["retracted"], rtol=0, atol=1e-7
    )
    checks = {
        k: float(proof[k]) for k in ("same", "withdraw", "restore", "remove", "first")
    }
    checks.update(
        {k: float(abs(x[k]).max()) for k in ("currentOnly", "removed", "retracted")}
    )
    checks["firstResidual"] = float(abs(x["residual"][::64]).max())
    checks["replay"] = float(abs(x["residual"] - x["restored"]).max())
    assert all(np.isfinite(v) and v >= 0 for v in checks.values())
    ordinary = list(proof["ordinary"].values())
    clean = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )
    return (
        before,
        x,
        {
            "parentValid": parent["valid"],
            "checks": checks,
            "ordinary": clean,
            **{
                k: proof[k]
                for k in ("trained", "readSeconds", "trainSeconds", "peakBytes")
            },
        },
    )


def internal(folder, m, rows, held, losses):
    path = folder / f"r1083-{m}.json.gz"
    before, x, info = verify(m, b.fresh.read(path), folder / f"r1075-{m}.json.gz")
    unchanged = (np.asarray(rows) == np.asarray(held)).all(-1).ravel()
    for k in ("frozen", "learned", "residual"):
        info["checks"]["unchanged_" + k] = float(abs(before[k] - x[k])[unchanged].max())
    audit = b.fresh.read(trial.study.PATH)
    off = {
        k: old.base.shape(np.asarray(audit["predictions"]["both"]), k) for k in losses
    }
    on = direct.predict(held, x["residual"])
    extra = {m: on, "sameModelUnaudited": direct.predict(rows, before["residual"])}
    for key in ("removed", "retracted", "restored", "currentOnly"):
        actual = direct.predict(held, x[key])
        target = on if key == "restored" else off
        info["checks"][key + "Forecast"] = max(
            float(abs(actual[k] - target[k]).max()) for k in losses
        )
        if key == "removed":
            extra["sameModelDisabled"] = actual
    valid = (
        info["parentValid"]
        and info["ordinary"]
        and max(info["checks"].values()) <= 1e-6
    )
    outcome = compare(losses, m, extra)
    return (
        info
        | outcome
        | {
            "valid": valid,
            "pass": valid and outcome["pass"],
            "sha256": b.decoder.sha256_file(path),
        }
    )


def report(folder=None):
    rows, held, losses = controls()
    info = {
        "inputs": INPUTS,
        "forecasts": DIRECT,
        "heldTargets": 12288,
        "newTargets": 0,
    }
    if folder is None:
        return {"run": 1082, **info, **compare(losses, "audit_bilinear")}
    results = {m: internal(folder, m, rows, held, losses) for m in models.MODELS}
    return {
        "run": 1083,
        **info,
        "models": results,
        "pass": all(x["pass"] for x in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
