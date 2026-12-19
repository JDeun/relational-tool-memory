"""R1044–51. Bind transfer proofs, observation-only decisions and scoring code."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_panel_score as score
import rtm_age_transfer as transfer
import torch

panel = score.panel
b, digest, root, fixed = panel.b, panel.digest, panel.root, panel.fixed
sha = b.decoder.sha256_file
MODELS = fixed.MODELS
SEAL = root / "rtm-autoresearch-1044-commitment.json"
FORECASTS = root / "rtm-autoresearch-1044-internal.json.gz"


def target(v):
    return root / f"rtm-autoresearch-{v}-age-outcomes.json.gz"


def raw(v, model):
    return root / f"rtm-autoresearch-{v}-{model}.json.gz"


def verify(model, proof, trained):
    assert proof["run"] == 1044 and proof["model"] == model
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
    doc = b.fresh.read(panel.PATH)
    held = b.fresh.read(panel.HELD)
    assert digest(held) == transfer.DIGEST and held["observations"] == digest(doc)
    assert (
        doc["training"] == transfer.TRAINING == fixed.train.DIGEST
        and doc["direct"] == fixed.FROZEN
    )
    items = [doc["entries"][str(v)] for v in panel.VERSIONS]
    assert tuple(e["version"] for e in items) == panel.VERSIONS
    ids = [a for e in items for a in panel.attempts(e)]
    assert len(set(ids)) == len(ids) == 16384 and digest(sorted(ids)) == doc["ids"]
    old = panel.history()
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


def internal(x, base):
    models = {}
    for model in MODELS:
        outputs, meta = verify(model, b.fresh.read(raw(1044, model)), raw(1041, model))
        y = panel.forecast(x, outputs["residual"])
        for control in ("removed", "retracted", "currentOnly", "restored"):
            expected = y if control == "restored" else base
            diff = float(np.abs(panel.forecast(x, outputs[control]) - expected).max())
            meta["checks"][control + "Forecast"] = diff
            meta["valid"] = meta["valid"] and diff <= 1e-6
        models[model] = meta | {"predictions": y.tolist()}
    return models


def paths():
    folder = Path(__file__).resolve().parent
    modules = (
        panel.fresh.rep,
        panel.provider,
        panel.source.plan,
        panel.source.plan.select,
        panel.source.plan.paths.audit,
        panel.b.fresh,
        transfer.train,
        transfer.write,
        transfer.cross,
        transfer.fit.base,
        *panel.fresh.FAMILIES.values(),
    )
    files = {Path(m.__file__).resolve() for m in modules}
    files.update(
        folder / f"rtm_age_{k}.py"
        for k in (
            "panel_seal",
            "panel_trial",
            "panel_score",
            "panel",
            "fresh",
            "evidence",
            "internal",
            "train",
            "transfer",
            "fit",
            "direct",
            "forecast",
            "score",
        )
    )
    files.update(
        [panel.PATH, panel.HELD, FORECASTS, fixed.direct.PATH, fixed.direct.data.PATH]
    )
    files.update(raw(v, m) for v in (1041, 1044) for m in MODELS)
    files.update(
        [
            Path(panel.source.age.__file__),
            Path(panel.evidence.freq.__file__),
            Path(fixed.direct.data.__file__),
        ]
    )
    return sorted({f.resolve() for f in files})


def load(create=False):
    doc, items, x, base = inputs()
    if create:
        assert (
            not SEAL.exists()
            and not FORECASTS.exists()
            and not any(target(v).exists() for v in panel.VERSIONS)
        )
    models = internal(x, base)
    if create:
        b.fresh.write(FORECASTS, models)
    assert b.fresh.read(FORECASTS) == models
    files = paths()
    hashes = {p.name: sha(p) for p in files}
    assert len(hashes) == len(files)
    data = {
        "runs": list(panel.VERSIONS),
        "observations": digest(doc),
        "inputs": transfer.DIGEST,
        "attempts": doc["ids"],
        "internal": digest(models),
        "files": hashes,
    }
    key = digest(data)
    seal = {"commitment": key, "data": data}
    if create:
        with SEAL.open("x") as stream:
            json.dump(seal, stream, sort_keys=True, indent=2)
            stream.write("\n")
    assert json.loads(SEAL.read_bytes()) == seal
    return items, models, key


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    print(load(parser.parse_args().create)[2])
