"""R1297. Compare learned prior writes against direct prediction and prior ablations."""

import argparse

import numpy as np
import rtm_trust_library_direct as direct
import rtm_trust_library_score as prev
import torch

b, root, train = direct.b, direct.root, direct.train
MODELS = prev.previous.MODELS
LOCK = "77cf7bc4fe1ee20fd2233e2205d30f1970bb477e7e2242a67993664698def717"
BASE = "94215b238dfff04bde718b76243f656645ef49006e9fbb24e583b5d9b9ad6cc6"


def verify(model, proof):
    assert proof["run"] == 1296 and proof["model"] == model
    assert proof["inputs"] == train.DIGEST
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


def raw(m):
    return root / f"rtm-autoresearch-1296-{m}.json.gz"


def internal(model, rows):
    outputs, meta = verify(model, b.fresh.read(raw(model)))
    baseline = direct.predict(rows, np.zeros(12288))
    forecasts = direct.predict(rows, outputs["residual"])
    for k in ("removed", "retracted", "currentOnly", "restored"):
        ref = forecasts if k == "restored" else baseline
        replay = direct.predict(rows, outputs[k])
        meta["checks"][k + "Forecast"] = max(
            float(abs(replay[g] - ref[g]).max()) for g in ref
        )
    meta["valid"] = meta["valid"] and max(meta["checks"].values()) <= 1e-6
    return forecasts, meta | {"sha256": b.decoder.sha256_file(raw(model))}


def assess(inputs, p, keys, primary):
    detail = prev.diagnose(inputs, p, keys)
    result = prev.score.evaluate(inputs, p, primary, "age_both")
    return {
        "detail": detail,
        "tool": result,
        "pass": result["pass"] and all(v[primary]["safe"] for v in detail.values()),
    }


def report(models):
    doc = b.fresh.read(direct.PATH)
    assert direct.digest(doc) == LOCK and direct.prepare() == doc
    rows = direct.inputs()["held"]["x"]
    outputs = {m: internal(m, rows) for m in models}
    inputs, p = prev.controls(BASE)
    for g, r in p.items():
        for name, record in doc["outputs"].items():
            assert name not in r
            r[name] = np.array(record[g])
        np.testing.assert_allclose(
            direct.predict(rows, np.zeros(12288))[g], r["age_both"], atol=1e-12, rtol=0
        )
    result = {
        "run": 1297,
        "inputs": train.DIGEST,
        "source": LOCK,
        "newTargets": 0,
        "eligible": False,
    }
    if not models:
        return result | {
            "primary": "write_bilinear",
            **assess(inputs, p, list(doc["outputs"]), "write_bilinear"),
        }
    results = {}
    for m, (pred, meta) in outputs.items():
        arms = {g: r | {m: pred[g]} for g, r in p.items()}
        outcome = assess(inputs, arms, [m], m)
        results[m] = meta | outcome | {"pass": meta["valid"] and outcome["pass"]}
    complete = tuple(models) == MODELS
    return result | {
        "models": results,
        "primary": "olmo-1b",
        "complete": complete,
        "pass": complete and all(r["pass"] for r in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=(*MODELS, "all"))
    key = parser.parse_args().model
    b.decoder.print_report(report(MODELS if key == "all" else ([key] if key else [])))
