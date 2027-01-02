"""R1085–92. Joint confirmation and same-information controls with no target labels."""

import numpy as np
import rtm_age_audit_signed as signed
import torch

plan, b, root, digest = signed.plan, signed.b, signed.root, signed.digest
frozen, study = plan.frozen, plan.frozen.study
direct = frozen.direct
FORECASTS = root / "rtm-autoresearch-1085-forecasts.json.gz"
HELD = root / "rtm-autoresearch-1085-held.json.gz"


def episode(args, t, bit):
    first, prior, rows, ledger, h = args
    x0 = frozen.source.one(args)
    augmented = list(rows)
    augmented[t] = study.condition(rows[t], bit, 0.001)
    x1 = frozen.source.one((first, prior, augmented, ledger, h))
    np.testing.assert_array_equal(x0[:t], x1[:t])
    np.testing.assert_array_equal(x0, frozen.source.one(args))
    replace = ledger.copy()
    replace[t] = bit
    initial, paths, prob = study.full.paths(args)
    before = study.compact(args)[0].clip(0, 1)
    joint = study.update(args, t, bit)
    np.testing.assert_allclose((paths * prob).sum(0), before, atol=1e-10, rtol=0)
    diff = ledger[t] != bit
    values = {
        "reassess": before,
        "fixedTrust": initial @ paths,
        "both": joint,
        "sameOnly": before if diff else joint,
        "differentOnly": joint if diff else before,
        "weak": study.update(args, t, bit, 0.05),
        "newOnly": study.update(args, t, bit, omit=True),
        "replace": study.compact((first, prior, rows, replace, h))[0].clip(0, 1),
    }
    for k, p in values.items():
        if k != "fixedTrust":
            np.testing.assert_array_equal(p[:t], before[:t])
        assert p.min() >= -1e-12 and p.max() <= 1 + 1e-12
    return x0, x1, {k: v.clip(0, 1) for k, v in values.items()}


def forecast(x, residual):
    x = np.asarray(x)
    z = direct.fit.masses(torch.tensor(x, dtype=torch.float64))
    s = torch.tensor(residual, dtype=torch.float64).reshape(-1)
    assert len(s) == len(z) and s.isfinite().all() and s.abs().max() <= 1
    return direct.fit.combine(z, s).numpy().reshape(x.shape[:-1])


def expand(items, values):
    mask = np.array([e["matched"] for e in items], bool)
    p = np.array([e["predictions"]["ignore"] for e in items])
    assert mask.sum() == len(values) and values.shape[1:] == (64,)
    p[mask] = values
    return p


def prepare():
    doc = b.fresh.read(plan.PLAN)
    assert digest(doc) == signed.LOCK
    raw = signed.collect(saved=b.fresh.read(signed.RAW))
    trained = b.fresh.read(direct.PATH)
    origin = b.fresh.read(frozen.source.PATH)
    assert digest(trained) == doc["direct"] == frozen.comparison.LOCK
    assert digest(origin) == frozen.source.LOCK == trained["source"]
    h, _ = plan.panel.source.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    items = doc["entries"]
    cases = []
    for item in items:
        for (j, args), choice in zip(
            plan.cases(weights, item, h), item["choices"], strict=True
        ):
            assert choice == plan.choice(j, args)
            row = raw["records"][len(cases)]
            assert (row["version"], row["group"]) == (item["version"], j)
            cases.append(episode(args, choice["step"], row["bit"]))
        print(item["version"], len(cases), flush=True)
    assert len(cases) == 128
    before, after, values = zip(*cases, strict=True)
    predictions = {k: np.stack([v[k] for v in values]) for k in values[0]}
    x = np.stack([before, after])
    assert x.shape == (2, 128, 64, 16)
    for i, name in enumerate(("reassess", "both")):
        np.testing.assert_allclose(
            forecast(x[i], np.zeros(8192)), predictions[name], rtol=0, atol=1e-10
        )
        for key, trained_row in trained["outputs"].items():
            mode = key.removeprefix("slot_")
            s = frozen.transfer(x[i].tolist(), mode, trained_row["matrix"])
            predictions[("audit_" if i else "slot_") + mode] = forecast(x[i], s)
    estimates = {k: expand(items, p).tolist() for k, p in predictions.items()}
    archive = {
        "run": 1085,
        "plan": signed.LOCK,
        "raw": digest(raw),
        "predictions": estimates,
    }
    held = {
        "run": 1085,
        "source": frozen.source.LOCK,
        "forecasts": digest(archive),
        "bridges": origin["bridges"],
        "held": {"x": x.reshape(256, 64, 16).tolist()},
    }
    return archive, held


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not FORECASTS.exists() and not HELD.exists()
    predictions, held = prepare()
    for path, value in ((FORECASTS, predictions), (HELD, held)):
        b.fresh.write(path, value)
        print(path, digest(value), flush=True)
