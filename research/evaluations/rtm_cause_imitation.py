"""R994. Cross-fit a bilinear surrogate for frozen internal scores, without target labels."""

import json

import numpy as np
import rtm_cause_mixture_internal as engine
import torch

direct, b, trial = engine.direct, engine.b, engine.direct.trial
ROOT = direct.full.ROOT
PATH = ROOT / "rtm-autoresearch-994-forecasts.json.gz"


def features(a, c):
    def rot(x):
        return np.stack([np.roll(x, -i, axis=-2) for i in range(3)], axis=-3).reshape(
            *x.shape[:-2], 3, 6
        )

    prev = rot(a)
    change = rot(c) - prev
    z = (change[..., None] * prev[..., None, :]).reshape(*prev.shape[:-1], 36)
    return z - z.mean(-2, keepdims=True)


def fit(x, s):
    assert x.shape[:-1] == s.shape and len(x) == 3
    fitted = []
    stats = []
    for i in range(3):
        train = np.arange(3) != i
        phi = x[train].reshape(-1, 36)
        target = s[train].ravel()
        w, _, rank, _ = np.linalg.lstsq(phi, target, rcond=1e-10)
        pred = x[i] @ w
        fitted.append(pred)
        denom = float((s[i] ** 2).sum())
        assert denom > 0
        stats.append(
            {
                "held": direct.phases.IDS[i],
                "training": [direct.phases.IDS[k] for k in np.flatnonzero(train)],
                "rank": int(rank),
                "matrix": w.reshape(6, 6).tolist(),
                "explained": 1 - float(((s[i] - pred) ** 2).sum()) / denom,
            }
        )
    return np.stack(fitted), stats


def unit(x):
    return x / x.sum((-1, -2), keepdims=True)


def build(*, normalize=False):
    data = b.fresh.read(ROOT / "rtm-autoresearch-911-inputs.json.gz")
    assert trial.digest(data) == direct.DIGEST and all(
        set(r) == {"version", "x"} for r in data["sets"][4:]
    )
    joint = np.array([r["x"] for r in data["sets"][4:]]).reshape(3, 128, 64, 3, 2)
    prev, c = direct.fit.inputs(data["sets"][4:], "cpu")
    a, z = prev.double().numpy(), c.double().numpy()
    if normalize:
        a, z = unit(a), unit(z)
    x = features(a, z).reshape(3, 128, 64, 3, 36)
    assert not x[:, :, 0].any()
    models = {}
    hashes = json.loads((ROOT / "rtm-autoresearch-912-internal.json").read_bytes())[
        "models"
    ]
    for model in engine.full.score.MODELS:
        path = ROOT / f"rtm-autoresearch-912-{model}.json.gz"
        assert b.decoder.sha256_file(path) == hashes[model]["sha256"]
        expected = b.fresh.read(ROOT / f"rtm-autoresearch-903-{model}.json.gz")[
            "report"
        ]
        scores, valid, _ = engine.validate(b.fresh.read(path), model, expected)
        assert valid
        s = scores - scores.mean(-1, keepdims=True)
        pred, stats = fit(x, s)
        residual = s - pred
        assert not residual[:, :, 0].any()
        p = {
            k: direct.forecast(joint, values)
            for k, values in {
                "internal": scores,
                "imitation": pred,
                "residual": residual,
            }.items()
        }
        np.testing.assert_allclose(
            direct.forecast(joint, pred + residual), p["internal"], rtol=0, atol=1e-12
        )
        models[model] = {
            "stats": stats,
            "proof": hashes[model]["sha256"],
            "predictions": {k: v.tolist() for k, v in p.items()},
        }
    return {"run": 995 if normalize else 994, "inputs": direct.DIGEST, "models": models}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    value = build()
    b.fresh.write(PATH, value)
    print(trial.digest(value))
    for m, v in value["models"].items():
        print(m, [(row["rank"], row["explained"]) for row in v["stats"]])
