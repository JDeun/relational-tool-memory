"""R1275–82. Bind transfer proofs, observation-only decisions and scoring code."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_panel_score as score
import rtm_age_panel_seal as original
import rtm_trust_panel as trial
import rtm_trust_panel_forecast as forecast
import rtm_trust_transfer as transfer
import torch

panel = score.panel
b, digest, root, fixed = panel.b, panel.digest, panel.root, panel.fixed
sha = b.decoder.sha256_file
MODELS = fixed.MODELS
SEAL = root / "rtm-autoresearch-1275-commitment.json"
FORECASTS = root / "rtm-autoresearch-1275-internal.json.gz"


def target(v):
    return root / f"rtm-autoresearch-{v}-trust-outcomes.json.gz"


def raw(v, model):
    return root / f"rtm-autoresearch-{v}-{model}.json.gz"


def verify(model, proof, trained):
    assert proof["run"] == 1275 and proof["model"] == model
    assert (
        np.isfinite(proof["readSeconds"])
        and proof["readSeconds"] > 0
        and proof["peakBytes"] > 0
    )
    assert proof["inputs"] == transfer.DIGEST
    assert proof["trained"] == sha(trained) and proof["trainSeconds"] == 0
    data = b.fresh.read(trained)
    _, parent = fixed.verify(model, data)
    assert data["report"] == proof["report"] and data["matrix"] == proof["matrix"]
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    x = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(v.shape == (16384,) and np.isfinite(v).all() for v in x.values())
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
        "parentValid": parent["valid"],
        "valid": parent["valid"]
        and clean
        and bool(np.linalg.norm(w) > 0)
        and max(checks.values()) <= 1e-6,
        **{k: proof[k] for k in ("trainSeconds", "readSeconds", "peakBytes")},
    }


def inputs():
    doc = b.fresh.read(trial.PATH)
    held = b.fresh.read(trial.HELD)
    assert digest(held) == transfer.DIGEST and held["observations"] == digest(doc)
    assert (
        doc["training"] == transfer.TRAINING == fixed.train.DIGEST
        and doc["direct"] == fixed.FROZEN
    )
    assert held["run"] == doc["run"] == 1275
    items = doc["entries"]
    assert tuple(e["version"] for e in items) == trial.VERSIONS
    ids = [a for e in items for a in panel.attempts(e)]
    assert len(set(ids)) == len(ids) == 16384 and digest(sorted(ids)) == doc["ids"]
    old = trial.history()
    assert len(old) == 143616
    assert old.isdisjoint(ids) and digest(sorted(old)) == doc["prior"]
    x = np.array([e["x"] for e in items])
    assert x.shape == (8, 32, 64, 16)
    np.testing.assert_array_equal(x.reshape(-1, 64, 16), held["held"]["x"])
    base = np.array([e["predictions"][score.DIRECT] for e in items])
    np.testing.assert_allclose(
        panel.forecast(x, np.zeros_like(base)), base, atol=1e-12, rtol=0
    )
    for e in items:
        assert len(e["predictions"]) == 17
        valid = np.array(e["matched"], bool)
        assert (valid.reshape(2, 16).sum(1) == 8).all()
        a = np.array(e["predictions"][score.DIRECT])
        np.testing.assert_array_equal(
            a[~valid], np.array(e["predictions"]["ignore"])[~valid]
        )
        np.testing.assert_array_equal(a[valid], np.array(e["force"])[valid])
    return doc, items, x, base


def internal(items, x, base):
    shifts, models = {}, {}
    for model in MODELS:
        outputs, meta = verify(model, b.fresh.read(raw(1275, model)), raw(1041, model))
        shifts[model] = outputs
        y = panel.forecast(x, outputs["residual"])
        for c in ("removed", "retracted", "currentOnly", "restored"):
            expected = y if c == "restored" else base
            delta = float(abs(panel.forecast(x, outputs[c]) - expected).max())
            meta["checks"][c + "Forecast"] = delta
            meta["valid"] = meta["valid"] and delta <= 1e-6
        models[model] = meta
    result, _, arrays = forecast.calculate(items, x, shifts)
    assert len(result["checks"]) == 9
    for name, c in result["checks"].items():
        model = name.split("_", 1)[1]
        meta = models[model]
        meta["checks"][name] = max(c.values())
        meta["valid"] = meta["valid"] and max(c.values()) <= 1e-6
    return result | {"models": models}, arrays


def merge(left, right):
    def combine(a, b):
        assert not a.keys() & b.keys()
        return a | b

    r0, a0, p0, s0 = left
    r1, a1, p1, s1 = right
    assert p0.keys() == p1.keys() and s0.keys() == s1.keys()

    def join(x, y, field):
        merged = {}
        for n, v in x.items():
            assert {k: u for k, u in v.items() if k != field} == {
                k: u for k, u in y[n].items() if k != field
            }
            merged[n] = v | {field: combine(v[field], y[n][field])}
        return merged

    return (
        combine(r0, r1),
        combine(a0, a1),
        {"rows": join(p0, p1, "outputs")},
        join(s0, s1, "hashes"),
    )


def paths():
    files = {f for f in original.paths() if f.suffix == ".py"}
    folder = Path(__file__).resolve().parent
    files.update(
        folder / f"rtm_trust_{s}.py"
        for s in (
            "transfer",
            "fresh",
            "panel",
            "panel_seal",
            "panel_forecast",
            "panel_trial",
            "intervals",
            "mixture",
            "mixture_score",
            "carry",
            "carry_score",
            "adjacency",
            "relevance",
            "relevance_score",
        )
    )
    files.update(
        [
            trial.PATH,
            trial.HELD,
            forecast.DIRECT,
            FORECASTS,
            fixed.direct.PATH,
            fixed.direct.data.PATH,
            b.decoder.plan.WEIGHTS,
        ]
    )
    files.update(raw(v, m) for v in (1041, 1275) for m in MODELS)
    files.update(Path(m.__file__) for m in (trial.earlier, trial.previous))
    return sorted({f.resolve() for f in files})


def load(create=False):
    doc, items, x, base = inputs()
    if create:
        assert not SEAL.exists() and not FORECASTS.exists()
        assert not any(target(v).exists() for v in trial.VERSIONS)
    direct, _, left = forecast.calculate(items, x)
    assert b.fresh.read(forecast.DIRECT) == direct | {"observations": digest(doc)}
    proof, right = internal(items, x, base)
    for field in ("posterior", "mixtureError", "orders"):
        assert direct[field] == proof[field]
    arrays = merge(left, right)
    if create:
        b.fresh.write(FORECASTS, proof)
    assert b.fresh.read(FORECASTS) == proof
    files = paths()
    hashes = {p.name: sha(p) for p in files}
    assert len(hashes) == len(files)
    data = {
        "runs": list(trial.VERSIONS),
        "observations": digest(doc),
        "inputs": transfer.DIGEST,
        "attempts": doc["ids"],
        "internal": digest(proof),
        "files": hashes,
    }
    key = digest(data)
    seal = {"commitment": key, "data": data}
    if create:
        with SEAL.open("x") as stream:
            json.dump(seal, stream, sort_keys=True, indent=2)
            stream.write("\n")
    assert json.loads(SEAL.read_bytes()) == seal
    return items, (proof["models"], arrays), key


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    print(load(parser.parse_args().create)[2])
