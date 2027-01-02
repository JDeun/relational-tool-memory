"""R818. Train a bounded use-or-ignore gate on predictive utility."""

import json

import numpy as np
import rtm_pair_internal as internal

pair, b, ROOT, lm = internal.pair, internal.b, internal.ROOT, internal.lm


def gate(train, d, residual, test):
    x = lm.flatten(train)
    mu, std = x.mean(0), x.std(0)
    std[std < 1e-10] = 1
    design = np.column_stack([np.ones(len(x)), (x - mu) / std]) * d.reshape(-1, 1)
    beta = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ residual.ravel())
    return np.clip(1 + beta[0] + ((test - mu) / std) @ beta[1:], 0, 1)


def policy(raw, features, y_train, i):
    p, original, base = internal.decode(raw)
    neutral = p[..., 0]
    direct = (p * base).sum(-1)
    d = direct - neutral
    other = 1 - i
    residual = y_train - direct[other]
    assert residual.shape == d[other].shape
    weights = {"ignore": np.zeros_like(d[i]), "compatibility": np.ones_like(d[i])}
    for name, x in (
        ("constant", np.zeros_like(raw[..., :1])),
        ("linear", raw),
        ("quadratic", lm.quadratic(raw)),
        ("internal", features),
    ):
        weights[name] = gate(x[other], d[other], residual, x[i])
    for name, ref in (
        ("off", np.zeros_like(features[i])),
        ("mean", np.broadcast_to(lm.flatten(features[other]).mean(0), features[i].shape)),
    ):
        weights[name] = gate(features[other], d[other], residual, ref)
    estimates = {k: neutral[i] + d[i] * v for k, v in weights.items()}
    estimates["dynamic"] = (p[i] * original[i]).sum(-1)
    return estimates, weights


def evaluate(sets, raw, features, i):
    train = sets[str(pair.VERSIONS[1 - i])]
    held = sets[str(pair.VERSIONS[i])]
    estimates, weights = policy(raw, features, np.array(train["labels"])[:, None, :16], i)
    y = np.array(held["labels"])[:, None, :16]
    novel = np.array(held["novel"], bool)
    scores = {}
    for k, v in estimates.items():
        loss = (v - y) ** 2
        scores[k] = {
            "early": float(loss[:, :, :8].mean()),
            "novel": float(loss[novel, :, :8].mean()),
            "wrong": float(loss[:, 3, :8].mean()),
            "sixteen": float(loss.mean()),
        }
    gain = {k: s["early"] - scores["internal"]["early"] for k, s in scores.items() if k != "internal"}
    guards = {k: scores["compatibility"][k] - scores["internal"][k] for k in ("novel", "wrong", "sixteen")}
    return {
        "scores": scores,
        "gain": gain,
        "guards": guards,
        "averageByPair": {k: v[:, :, :8].mean((0, 2)).tolist() for k, v in weights.items()},
        "advance": min(gain.values()) >= 0.001 and min(guards.values()) >= 0,
    }


def load():
    sets = pair.read()
    ref = json.loads((ROOT / "rtm-autoresearch-816-scores.json").read_bytes())
    # Retain the exact model inputs across different CPU math libraries.
    rows = b.fresh.read(ROOT / "rtm-autoresearch-816-inputs.json.gz")["rows"]
    regenerated = internal.task.rows(sets)
    assert all(ctx == 0 and value == 0.5 for ctx, _, value in rows)
    np.testing.assert_allclose([v[1] for v in rows], [v[1] for v in regenerated], rtol=0, atol=1e-12)
    assert lm.digest(rows) == ref["inputs"]
    raw = np.array([r[1] for r in rows]).reshape(2, 32, 4, 16, 16)
    features = {}
    for report in ref["reports"]:
        name = report["model"]
        path = ROOT / f"rtm-autoresearch-816-{name}.json.gz"
        assert b.decoder.sha256_file(path) == report["proof"] and report["ordinaryPreserved"]
        proof = b.fresh.read(path)
        assert proof["input"] == ref["inputs"] and proof["model"] == name
        features[name] = (np.asarray(proof["aligned"]) - np.asarray(proof["anchors"])[0, 16:]).reshape(raw.shape)
    assert sorted(features) == sorted(lm.infer.MODELS)
    return sets, raw, features


if __name__ == "__main__":
    sets, raw, features = load()
    results = {
        name: {str(v): evaluate(sets, raw, x, i) for i, v in enumerate(pair.VERSIONS)} for name, x in features.items()
    }
    b.decoder.print_report(
        {
            "run": 818,
            "newTargets": 0,
            "reports": results,
            "advance": all(s["advance"] for m in results.values() for s in m.values()),
        }
    )
