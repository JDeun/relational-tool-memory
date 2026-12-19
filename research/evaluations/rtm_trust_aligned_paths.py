"""R1214–15. Apply one write at the selected point of an adaptive inspection history."""

import argparse

import numpy as np
import rtm_trust_aligned as data
import rtm_trust_aligned_gpu as gpu
import torch

b, test, root, digest = data.b, data.test, data.root, data.digest
plan = test.plan
internal = test.internal


def path(model):
    tag = "1215-" + model if model else "1214"
    return root / f"rtm-autoresearch-{tag}-aligned.json.gz"


def direct(rows):
    original = b.fresh.read(internal.direct.PATH)
    assert digest(original) == internal.trial.FROZEN
    out = {}
    for k, v in original["outputs"].items():
        m, d, _ = internal.direct.fit.inputs(rows, "cpu", k == "time_reverse")
        w = torch.tensor(v["matrix"], dtype=m.dtype)
        model = internal.direct.model
        fn = model.linear if k == "time_linear" else model.bilinear
        s = (fn(m, d, w).sigmoid() - 0.5).numpy().reshape(128, 8)
        assert not fn(m, d, torch.zeros_like(w)).any() and not s[:, 0].any()
        np.testing.assert_allclose(
            s[:, 1], np.asarray(v["s"]).reshape(192, 64)[:128, 31], rtol=0, atol=1e-6
        )
        out[k] = s
    return out, {"parent": internal.trial.FROZEN}


def proof(model, raw, previous, parent):
    assert (
        raw["run"] == 1215
        and raw["model"] == model
        and raw["inputs"] == gpu.DIGEST
        and raw["trainSeconds"] == 0
    )
    assert raw["trained"] == b.decoder.sha256_file(parent)
    trained = b.fresh.read(parent)
    assert raw["matrix"] == trained["matrix"] and raw["report"] == trained["report"]
    ordinary = list(raw["ordinary"].values())
    assert sum(r["cases"] for r in ordinary) == 612 and all(
        r["maxLogitDelta"] == 0 for r in ordinary
    )
    rows = {k: np.asarray(v) for k, v in raw["predictions"].items()}
    assert all(v.shape == (1024,) and np.isfinite(v).all() for v in rows.values())
    for k in ("learned", "frozen", "prior", "withdrawn"):
        assert rows[k].min() >= 0 and rows[k].max() <= 1
    s = rows["residual"].reshape(128, 8)
    np.testing.assert_allclose(
        rows["learned"] - rows["frozen"], s.ravel(), rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        rows["withdrawn"] - rows["prior"], rows["retracted"], rtol=0, atol=1e-7
    )
    err = {k: float(raw[k]) for k in ("same", "withdraw", "restore", "remove", "first")}
    err.update(
        {k: float(abs(rows[k]).max()) for k in ("removed", "retracted", "currentOnly")}
    )
    err["restored"] = float(abs(rows["restored"] - s.ravel()).max())
    err["initial"] = float(abs(s[:, 0]).max())
    err["old"] = float(
        abs(s[:, 1] - previous["residual"].reshape(192, 64)[:128, 31]).max()
    )
    assert all(0 <= v <= 1e-6 for v in err.values())
    return {model: s}, {
        "checks": err,
        "parent": raw["trained"],
        "proof": digest(raw),
        "readSeconds": raw["readSeconds"],
    }


def verify(rows, signals, slot, metric, cut, original):
    for i in range(0, 128, 2):
        for name, s in signals.items():
            if original["firstDifference"][metric][i // 2] >= cut:
                assert abs(s[i, slot] - s[i + 1, slot]) <= 1e-12
            for k in ("B", "C", "D"):
                arms = []
                for j in (i, i + 1):
                    rec = rows[j][name][k]
                    prefix = np.asarray(original["paths"][j][metric]["joint"][:cut])
                    arms.append(
                        rec
                        | {"joint": np.r_[prefix[:, :, 1].sum(1), rec["p"]].tolist()}
                    )
                diff = plan.verify(*arms)
                if diff > cut:
                    np.testing.assert_allclose(
                        arms[0]["r"][: diff - cut],
                        arms[1]["r"][: diff - cut],
                        rtol=0,
                        atol=1e-12,
                    )


def prepare(model=None):
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == gpu.DIGEST and set(doc["held"]) == {"x"}
    if model:
        previous, _ = internal.load_model(model)
        raw = b.fresh.read(root / f"rtm-autoresearch-1215-{model}.json.gz")
        scores, meta = proof(
            model, raw, previous, root / f"rtm-autoresearch-1041-{model}.json.gz"
        )
    else:
        scores, meta = direct(doc["held"]["x"])
    original = b.fresh.read(plan.PATH)
    prices = b.fresh.read(plan.price.PATH)
    assert digest(original) == test.prev.LOCK and digest(prices) == plan.PRICES
    costs = {k: np.asarray(v) for k, v in prices["prices"].items()}
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == prices["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    paths = {k + "_" + str(t): [None] * 128 for k, t in data.ORDER[2:]}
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
                for slot, (metric, cut) in enumerate(data.ORDER[2:], 2):
                    key = metric + "_" + str(cut)
                    ref = row[metric]
                    schedule = dict(zip(ref["steps"], ref["replies"], strict=True))
                    current = test.evaluate(
                        args,
                        rates[3],
                        costs,
                        schedule,
                        archive.__getitem__,
                        ref,
                        {k: s[idx, slot] for k, s in scores.items()},
                        cut=cut,
                        metric=metric,
                    )
                    off = current.pop("A")
                    assert (
                        off["steps"] == ref["steps"]
                        and off["replies"] == ref["replies"]
                    )
                    assert off["state"] == digest(ref["joint"][cut:])
                    assert paths[key][idx] is None
                    paths[key][idx] = current
        print(v, flush=True)
    for slot, (metric, cut) in enumerate(data.ORDER[2:], 2):
        verify(paths[metric + "_" + str(cut)], scores, slot, metric, cut, original)
    return {
        "run": 1215 if model else 1214,
        "model": model,
        "source": gpu.DIGEST,
        "meta": meta,
        "signals": {k: v.tolist() for k, v in scores.items()},
        "paths": paths,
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
