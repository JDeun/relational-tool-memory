"""R1225–26. Freeze discrete trust decisions, then replay with eight observations."""

import argparse

import numpy as np
import rtm_age_fit as age
import rtm_trust_surface_score as bounds
import rtm_trust_utility as data
import rtm_trust_utility_fit as fit
import torch

surf, prev = data.surf, data.surf.baseline.trial
plan, test, internal = prev.plan, prev.test, prev.internal
root, b, digest = prev.root, prev.b, prev.digest


def path(model):
    tag = "1226-" + model if model else "1225"
    return root / f"rtm-autoresearch-{tag}-forecasts.json.gz"


def inputs():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == fit.DIGEST and set(doc["held"]) == {"x"}
    np.testing.assert_array_equal(doc["grid"], data.GRID)
    return doc


def select(train, delta, info):
    assert delta.shape == (256,) and delta.isfinite().all() and delta.abs().max() <= 1
    index = fit.action(fit.center(delta.double())).numpy()
    return index[128:] / 200, info | {
        "delta": delta.tolist(),
        "index": index.tolist(),
        "trainingGain": float(
            np.array(train["both"])[np.arange(128), 20 + index[:128]].mean()
        ),
    }


def direct(doc):
    train = doc["train"]
    scores, meta = {}, {}
    for k in ("linear", "bilinear", "reverse", "read"):
        m, d, _ = age.inputs(train["x"] + doc["held"]["x"], "cpu", k == "reverse")
        model = internal.direct.model
        fn = model.linear if k == "linear" else model.bilinear

        def signal(w, ids, f=fn, a=m, c=d):
            return f(a[ids], c[ids], w).sigmoid() - 0.5

        w, loss = fit.fit(train, signal, "cpu", "read" if k == "read" else "both")
        assert not signal(torch.zeros_like(w), slice(None)).any()
        assert not fn(m, torch.zeros_like(d), w).any()
        name = "utility_" + k
        scores[name], meta[name] = select(
            train, signal(w, slice(None)), {"matrix": w.tolist(), "loss": loss}
        )
    mean = np.asarray(train["both"]).mean(0)
    idx = min(range(41), key=lambda j: (-mean[j], abs(j - 20), j))
    scores["utility_constant"] = np.full(128, data.GRID[idx])
    meta["utility_constant"] = {"action": idx - 20, "trainingGain": float(mean[idx])}
    return scores, meta


def proof(doc, model):
    raw = b.fresh.read(root / f"rtm-autoresearch-1226-{model}.json.gz")
    assert raw["run"] == 1226 and raw["inputs"] == fit.DIGEST and raw["model"] == model
    assert (
        raw["report"]
        == b.fresh.read(root / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(raw["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert len(raw["trainingLoss"]) == 64 and np.isfinite(raw["trainingLoss"]).all()
    ordinary = list(raw["ordinary"].values())
    assert sum(r["cases"] for r in ordinary) == 612 and all(
        r["maxLogitDelta"] == 0 for r in ordinary
    )
    x = {k: np.asarray(v) for k, v in raw["predictions"].items()}
    assert all(v.shape == (256,) and np.isfinite(v).all() for v in x.values())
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
    for k in ("removed", "retracted", "currentOnly", "restored"):
        observed = fit.action(fit.center(torch.tensor(x[k])))
        ref = (
            fit.action(fit.center(torch.tensor(x["residual"])))
            if k == "restored"
            else torch.zeros_like(observed)
        )
        assert torch.equal(observed, ref)
    info = {k: raw[k] for k in ("trainSeconds", "readSeconds", "peakBytes")}
    s, meta = select(
        doc["train"],
        torch.tensor(x["residual"]),
        info | {"checks": err, "proof": digest(raw)},
    )
    return {model: s}, {model: meta}


def check(nodes, value, row):
    surf.verify(nodes, value, row["D"]["steps"], row["D"]["p"])
    for k, log in (("B", 0), ("C", 16 * value)):
        (curve,) = [n["curve"] for n in nodes if n["steps"] == row[k]["steps"]]
        np.testing.assert_allclose(
            surf.predict(curve, log), row[k]["p"], atol=1e-10, rtol=0
        )


def prepare(model=None):
    doc = inputs()
    scores, meta = proof(doc, model) if model else direct(doc)
    curves = b.fresh.read(surf.PATH)
    assert digest(curves) == bounds.LOCK
    original = b.fresh.read(plan.PATH)
    prices = b.fresh.read(plan.price.PATH)
    assert digest(original) == test.prev.LOCK and digest(prices) == plan.PRICES
    costs = {k: np.asarray(v) for k, v in prices["prices"].items()}
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == prices["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    paths = [None] * 128
    for i, v in enumerate(plan.more.trial.versions):
        entry = entries[str(v)]
        block, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (g, args, ledger) in enumerate(
                plan.price.paths(weights, entry, family, 1)
            ):
                idx = ((block * 4 + family) * 8 + j) * 2 + side
                row = original["paths"][idx]
                allrows = row["all"]
                archive = dict(zip(allrows["steps"], allrows["replies"], strict=True))
                assert len(archive) == 32 and all(
                    archive[t] == x for t, x in ledger.items()
                )
                ref = row["active"]
                schedule = dict(zip(ref["steps"], ref["replies"], strict=True))
                values = {k: s[idx] for k, s in scores.items()}
                current = test.evaluate(
                    args,
                    rates[3],
                    costs,
                    schedule,
                    archive.__getitem__,
                    ref,
                    values,
                    cut=32,
                    metric="active",
                )
                off = current.pop("A")
                assert off["steps"] == ref["steps"] and off["replies"] == ref["replies"]
                assert off["state"] == digest(ref["joint"][32:])
                assert paths[idx] is None
                for k, value in values.items():
                    check(curves["paths"][idx]["nodes"], value, current[k])
                paths[idx] = current
        print(v, flush=True)
    prev.verify(
        paths, {k: v[:, None] for k, v in scores.items()}, 0, "active", 32, original
    )
    return {
        "run": 1226 if model else 1225,
        "model": model,
        "source": fit.DIGEST,
        "meta": meta,
        "signals": {k: v.tolist() for k, v in scores.items()},
        "paths": {"active_32": paths},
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
