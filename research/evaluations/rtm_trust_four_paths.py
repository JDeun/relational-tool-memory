"""R1241–42. Freeze direct and internal four-way trust writes."""

import argparse

import numpy as np
import rtm_trust_four as data
import rtm_trust_four_fit as fit
import rtm_trust_observed as observed
import torch

root, b, digest = data.root, data.b, data.digest
internal = data.surf.test.internal


def path(model):
    suffix = "1242-" + model if model else "1241"
    return root / f"rtm-autoresearch-{suffix}-forecasts.json.gz"


def inputs():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == fit.DIGEST and set(doc["held"]) == {"x"}
    return doc


def select(train, delta, info):
    assert delta.shape == (3072,) and delta.isfinite().all() and delta.abs().max() <= 1
    blocks = delta.double().reshape(768, 4)
    mass = torch.tensor(train["mass"], dtype=torch.float64)
    y = torch.tensor(train["y"], dtype=torch.float64)
    null = fit.predict(torch.zeros_like(blocks[:384]), mass)
    p = fit.predict(blocks[:384], mass)
    gain = ((null - y).square() - (p - y).square()).mean() * 0.75
    w = fit.weights(blocks[384:]).reshape(128, 3, 4)
    return w.numpy(), info | {"delta": delta.tolist(), "trainingGain": float(gain)}


def direct(doc):
    train = doc["train"]
    out, meta = {}, {}
    for k in ("bilinear", "linear", "reverse", "columns"):
        m, d, _ = fit.inputs(train["x"] + doc["held"]["x"], "cpu", k == "reverse")
        model = internal.direct.model
        fn = model.linear if k == "linear" else model.bilinear

        def signal(w, ids, reader=fn, mode=k, a=m, c=d):
            if mode == "columns":
                idx = ids.reshape(-1, 4)[:, 0]
                logits = (2 * c[idx] @ w).reshape(-1, 4, 2).sum(2).flatten()
            else:
                logits = reader(a[ids], c[ids], w)
            return logits.sigmoid() - 0.5

        w, loss = fit.fit(train, signal, "cpu")
        ids = torch.arange(len(m))
        assert not signal(torch.zeros_like(w), ids).any()
        assert not signal(w, ids, c=torch.zeros_like(d)).any()
        name = "four_" + k
        out[name], meta[name] = select(
            train, signal(w, ids), {"matrix": w.tolist(), "trainingLoss": loss}
        )
    return out, meta


def proof(doc, model):
    raw = b.fresh.read(root / f"rtm-autoresearch-1242-{model}.json.gz")
    assert raw["run"] == 1242 and raw["inputs"] == fit.DIGEST and raw["model"] == model
    assert (
        raw["report"]
        == b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(raw["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert len(raw["trainingLoss"]) == 192 and np.isfinite(raw["trainingLoss"]).all()
    ordinary = list(raw["ordinary"].values())
    assert sum(r["cases"] for r in ordinary) == 612 and all(
        r["maxLogitDelta"] == 0 for r in ordinary
    )
    x = {k: np.asarray(v) for k, v in raw["predictions"].items()}
    assert all(v.shape == (3072,) and np.isfinite(v).all() for v in x.values())
    for k in ("learned", "frozen", "prior", "withdrawn"):
        assert 0 <= x[k].min() <= x[k].max() <= 1
    np.testing.assert_allclose(
        x["learned"] - x["frozen"], x["residual"], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        x["withdrawn"] - x["prior"], x["retracted"], rtol=0, atol=1e-7
    )
    err = {k: float(abs(x[k]).max()) for k in ("removed", "retracted", "currentOnly")}
    err["restored"] = float(abs(x["restored"] - x["residual"]).max())
    err["drift"] = raw["trainingRefDrift"]
    assert all(0 <= v <= 1e-6 for v in err.values())
    info = {k: raw[k] for k in ("trainSeconds", "readSeconds", "peakBytes")}
    s, meta = select(
        doc["train"],
        torch.tensor(x["residual"]),
        info | {"checks": err, "proof": digest(raw)},
    )
    for k in ("removed", "retracted", "currentOnly", "restored"):
        v, _ = select(doc["train"], torch.tensor(x[k]), {})
        np.testing.assert_allclose(
            v, s if k == "restored" else np.zeros_like(v), rtol=0, atol=1e-6
        )
    return {model: s}, {model: meta}


def prepare(model=None):
    doc = inputs()
    weights, meta = proof(doc, model) if model else direct(doc)
    old, z, mass = observed.original()
    forecasts = {}
    for k, w in weights.items():
        v = z.copy()
        v[:, 16:] = observed.correct(mass, w / 1.6).reshape(128, 48, 4, 2)
        for i, t in enumerate(old["firstDifference"]["active"]):
            np.testing.assert_allclose(
                v[2 * i, :t], v[2 * i + 1, :t], rtol=0, atol=1e-10
            )
            mask = np.array(observed.study.CUTS) <= t
            np.testing.assert_allclose(
                w[2 * i, mask], w[2 * i + 1, mask], rtol=0, atol=1e-10
            )
        forecasts[k] = {"joint": v.tolist(), "log": w.tolist()}
    return {
        "run": 1242 if model else 1241,
        "model": model,
        "source": fit.DIGEST,
        "forecasts": forecasts,
        "meta": meta,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=internal.MODELS)
    model = parser.parse_args().model
    assert not path(model).exists()
    raw = prepare(model)
    b.fresh.write(path(model), raw)
    print(digest(raw))
