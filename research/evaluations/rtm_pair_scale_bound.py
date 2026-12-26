"""R853. Exact hindsight limits on shrinking bounded model corrections."""

import json

import numpy as np
import rtm_pair_confirm_gate as gate
import torch

anchored, trial, b = gate.anchored, gate.trial, gate.b
ROOT = trial.ROOT


def best(y, p, d, g):
    assert y.shape == p.shape == d.shape == g.shape
    den = np.bincount(g, weights=d * d)
    num = np.bincount(g, weights=d * (y - p))
    scale = np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0, 1)
    pred = p + scale[g] * d
    brier = float(((y - pred) ** 2).mean())
    gain = (2 * num @ scale - den @ (scale**2)) / len(y)
    np.testing.assert_allclose(((y - p) ** 2).mean() - brier, gain, atol=1e-12, rtol=0)
    assert brier <= min(((p - y) ** 2).mean(), ((p + d - y) ** 2).mean()) + 1e-12
    return {"brier": brier, "gain": float(gain), "groups": len(scale)}


def assess(rows, y, direct, models):
    y = np.asarray(y).ravel()
    assert len(y) == 1024
    flag = anchored.origins(rows).astype(int)
    idx = np.arange(len(y))
    arms = {"common": 0 * idx, "origin": flag, "originTime": 8 * flag + idx % 8, "individual": idx}
    scores = {k: float(((y - np.asarray(v)) ** 2).mean()) for k, v in direct.items()}
    p = np.asarray(direct["base"])
    result = {}
    for name, model in models.items():
        d = np.asarray(model) - p
        table = {k: best(y, p, d, g) for k, g in arms.items()}
        assert np.all(np.diff([v["brier"] for v in table.values()]) <= 1e-12)
        oracle = table["originTime"]["brier"]
        reach = min(scores.values()) - oracle
        result[name] = {
            "unscaled": float(np.mean((p + d - y) ** 2)),
            "bound": table,
            "maxVsBestDirect": reach,
            "possible": reach >= 0.001,
        }
    return {"direct": scores, "models": result}


def development():
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    y = [d["y"] for d in data[4:]]
    bilinear = anchored.control.fit(data)[0]
    report = json.loads((ROOT / "rtm-autoresearch-843-anchored.json").read_bytes())
    models = {}
    for ref in report["results"]:
        name = ref["model"]
        path = ROOT / f"rtm-autoresearch-843-{name}.json.gz"
        assert b.decoder.sha256_file(path) == ref["sha256"]
        p = b.fresh.read(path)["predictions"]
        models[name] = p["anchored"]
    direct = {"base": p["base"], "linear": p["direct"], "bilinear": bilinear}
    return assess(data[4:], y, direct, models)


def confirmation():
    s, key = gate.protocol.published()
    y = []
    for v in trial.COHORTS:
        result = b.fresh.read(gate.protocol.outcome_path(v))
        assert result["seal"] == key and result["run"] == v
        with trial.active(v):
            y.append(gate.study.run.outcomes(result | {"sealed": s["entries"][str(v)]})[:, :8])
    direct = {k: s["direct"][k] for k in ("base", "linear", "bilinear")}
    models = {k: r["predictions"]["anchored"] for k, r in s["models"].items()}
    return assess(s["batch"]["sets"], y, direct, models)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = {"843": development(), "848": confirmation()}
    possible = {name: all(r["models"][name]["possible"] for r in rows.values()) for name in trial.MODELS}
    b.decoder.print_report(
        {"run": 853, "hindsight": True, "newTargets": 0, "sets": rows, "commonPolicyNotExcluded": possible}
    )
