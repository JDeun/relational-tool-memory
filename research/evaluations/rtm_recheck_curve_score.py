"""R1063–64. Evaluate changes in recheck reliance on the frozen development panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_recheck_curve_direct as direct
import rtm_recheck_curve_train as train
import torch

curve = direct.curve
prior = curve.orders.limit.prior
previous = prior.earlier
b, root, score = direct.b, direct.root, previous.score
MODELS = previous.MODELS
FROZEN = "fafdbd9ada6919c219701fcb9834fca0ba985208b9d8f90004ce0a81e2061142"


def verify(model, proof, *, dependence=False):
    assert proof["run"] == (1075 if dependence else 1064) and proof["model"] == model
    assert proof["inputs"] == (train.SLOT_DIGEST if dependence else train.DIGEST)
    assert (
        proof["report"]
        == b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert (
        len(proof["trainingLoss"]) == 512 and np.isfinite(proof["trainingLoss"]).all()
    )
    x = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(v.shape == (12288,) and np.isfinite(v).all() for v in x.values())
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
        {k: float(np.abs(x[k]).max()) for k in ("currentOnly", "removed", "retracted")}
    )
    checks["firstResidual"] = float(np.abs(x["residual"][::64]).max())
    checks["replay"] = float(np.abs(x["residual"] - x["restored"]).max())
    assert all(v >= 0 and np.isfinite(v) for v in checks.values())
    ordinary = list(proof["ordinary"].values())
    clean = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )
    return x, {
        "checks": checks,
        "ordinary": clean,
        "valid": clean and bool(np.linalg.norm(w) > 0) and max(checks.values()) <= 1e-6,
        **{k: proof[k] for k in ("trainSeconds", "readSeconds", "peakBytes")},
    }


def controls():
    doc = b.fresh.read(direct.PATH)
    assert direct.digest(doc) == FROZEN and doc == direct.prepare()
    assert doc["source"] == train.DIGEST
    _, inputs, p = previous.controls()
    records = b.fresh.read(prior.PATH)
    assert direct.digest(records) == curve.orders.limit.SOURCE
    summary = json.loads((root / "rtm-autoresearch-1057-weight.json").read_bytes())
    raw = b.fresh.read(curve.orders.PATH)
    ref = json.loads((root / "rtm-autoresearch-1061-interactions.json").read_bytes())
    assert direct.digest(raw) == ref["forecasts"] and raw["source"] == curve.EVAL
    for name, part in p.items():
        part.update(
            {k: np.array(v["tool"][name]) for k, v in records["outputs"].items()}
        )
        old, y, _ = inputs[name]
        assert {
            k: float(((a - y) ** 2).mean()) for k, a in (old | part).items()
        } == summary["tool"][name]["brier"]
        for n in (1, 2):
            x = np.asarray(raw["raw"])[:, n].clip(0, 1)
            v = (
                x[:128].reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
                if name == "pairs"
                else x[128:].reshape(4, 2, 8, 64)
            )
            assert (
                abs(
                    float(((v - y) ** 2).mean())
                    - ref["panels"][name]["contrasts"][str(n)]["brier"]
                )
                < 1e-12
            )
            part[f"order_{n}"] = v
        part.update({k: np.array(v[name]) for k, v in doc["outputs"].items()})
    return inputs, p


def report(folder=None):
    inputs, p = controls()
    info = {
        "forecasts": FROZEN,
        "source": train.DIGEST,
        "newTargets": 0,
        "heldTargets": 12288,
    }
    if folder is None:
        return {
            "run": 1063,
            **info,
            **score.evaluate(inputs, p, "curve_bilinear", "age_both"),
        }
    rows = b.fresh.read(curve.PATH)["held"]["x"]
    models = {}
    for model in MODELS:
        path = folder / f"r1064-{model}.json.gz"
        x, meta = verify(model, b.fresh.read(path))
        pred = direct.predict(rows, x["residual"])
        extra = {k: z | {model: pred[k]} for k, z in p.items()}
        for control in ("removed", "retracted", "currentOnly", "restored"):
            trial = direct.predict(rows, x[control])
            diff = max(
                float(
                    np.abs(
                        trial[k]
                        - (pred[k] if control == "restored" else p[k]["age_both"])
                    ).max()
                )
                for k in p
            )
            meta["checks"][control + "Forecast"] = diff
            meta["valid"] = meta["valid"] and diff <= 1e-6
        outcome = score.evaluate(inputs, extra, model, "age_both")
        models[model] = (
            meta
            | outcome
            | {
                "pass": meta["valid"] and outcome["pass"],
                "sha256": b.decoder.sha256_file(path),
            }
        )
    return {
        "run": 1064,
        **info,
        "models": models,
        "pass": all(m["pass"] for m in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
