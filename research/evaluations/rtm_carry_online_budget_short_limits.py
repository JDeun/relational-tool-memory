"""R4617 and R4628. Pre-label secondary analysis of bounded initial trust."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_initial_limits as limits
import rtm_carry_online_budget_short_trial as trial
import torch

seal = trial.seal
forecast = seal.forecast
ROOT = forecast.ROOT
BOUND = ROOT / "rtm-autoresearch-4617-limits-commitment.json"
MAIN = ROOT / "rtm-autoresearch-4540-short-trial.json"
REGISTER = "d4e90bedc0137079f2d4c4c9b903043f4a7e21b0"
SEEDS = (462801, 462802)
METHODS = ("internal", "direct", "off", "cappedInternal", "cappedDirect", "cappedOff")
TESTS = (
    "deltaI",
    "deltaD",
    "deltaO",
    "deltaIminusD",
    "deltaIminusO",
    "cappedIminusD",
    "cappedIminusO",
)
ENV = ("usual", "shifted")


def cap():
    assert (
        seal.sha(limits.PATH)
        == "01aefc1410b54bce34ebc9fc6bd93b587a72c6a9b7796db2b4965313453452b8"
    )
    return np.asarray(json.loads(limits.PATH.read_text())["cap"])


def forecast_sets(doc, raw, t):
    a, q, ab, ba = [doc[k][t] for k in ("one", "two", "ab", "ba")]
    u, v = doc["steps"][:, 5] + 2, doc["steps"][:, 6]
    first, last = doc["indices"][:, t]
    age = np.arange(64) - u[:, None, None]
    after = np.arange(64) - v[:, None, None]
    late = (v > u)[:, None, None] & (after >= 0)
    d, active, key = limits.cells(a, q, ab, ba, u, v)
    np.testing.assert_array_equal(active, (age >= 0) & ~late)
    bound = np.where(active, cap()[key], 1.0)
    pos = np.where(late, last[..., None], first[..., None])
    ix = 2 * np.where(late, 64 + after, age.clip(0)) + (d > 0)
    beta = doc["table"][ix]
    for seed, values in enumerate(raw):
        z = np.tanh(values)[:, pos, (d < 0).astype(int)]
        r = beta * (1 - abs(z)) + np.maximum(z, 0)
        np.testing.assert_array_equal(r[2], beta)
        pred = a + d * np.concatenate([r, np.minimum(r, bound)])
        assert pred.shape == (6, 256, 9, 64)
        assert not np.where(active, 0.0, pred[3:] - pred[:3]).any()
        np.testing.assert_array_equal(pred[0], forecast.forecasts(doc, t, seed)[0, 8])
        assert (
            np.isfinite(pred).all() and pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
        )
        yield pred


def predictions(docs):
    sets = []
    for i, doc in enumerate(docs):
        with np.load(seal.predict.output(i)) as z:
            raw = z["scores"][2][:, [0, 1, 5]]
        assert raw.shape == (5, 3, len(doc["reference"][0]), 2) and not raw[:, 2].any()
        np.testing.assert_array_equal(raw[:, 0], doc["reference"])
        sets.append(raw)
    return sets


def commitment(key, docs, signals):
    parts = []
    for doc, raw in zip(docs, signals, strict=True):
        hashes = []
        errs = []
        for t in range(2):
            for pred in forecast_sets(doc, raw, t):
                n, e = forecast.common.factor.panel.prefix.audit(
                    np.moveaxis(pred, 0, -1), doc["steps"], doc["flips"]
                )
                assert n > 0 and e < 1e-10
                hashes.append(forecast.digest(pred))
                errs.append(float(e))
        parts.append({"prefixMax": max(errs), "hashes": hashes})
    paths = [
        Path(__file__),
        Path(limits.__file__),
        Path(limits.route.__file__),
        limits.PATH,
        seal.SEAL,
    ]
    return {
        "run": 4617,
        "registration": REGISTER,
        "parent": key,
        "panels": parts,
        "files": {str(f.resolve().relative_to(seal.REPO)): seal.sha(f) for f in paths},
        "order": "panel, schedule, training order, method, history, delivery path, request",
        "methods": list(METHODS),
        "tests": list(TESTS),
        "seeds": list(SEEDS),
        "draws": 20000,
    }


def contrasts(x):
    i, d, o, ci, cd, co = x
    a, b, c = ci - i, cd - d, co - o
    return np.stack([a, b, c, a - b, a - c, ci - cd, ci - co])


def panel(doc, raw, y, masks):
    rows = {}
    series = [[], []]
    errors = []
    for t, s in enumerate(forecast.SCHEDULES):
        prob = doc["prob"][t]
        a = doc["one"][t]
        e = y[:, None] - a
        total = np.zeros((6, 256, 9, 64))
        delta = np.zeros_like(total)
        changed = []
        for pred in forecast_sets(doc, raw, t):
            total += (e**2 - (y[:, None] - pred) ** 2) / 5
            move = pred - a
            delta += move * (2 * e - move) / 5
            changed.append(
                ((abs(pred[3:] - pred[:3]) > 1e-12) & (prob[..., None] > 0)).any(2)
            )
        errors.append(float(abs(total - delta).max()))
        weighted = (total * prob[..., None]).sum(2)
        for j, env in enumerate(ENV):
            sl = slice(128 * j, 128 * (j + 1))
            counts = np.stack(changed)[:, :, sl]
            for part, mask in masks.items():
                use = mask[sl]
                assert use.any()
                g = weighted[:, sl][:, use].mean(1)
                rows[f"{env}/{s}/{part}"] = {
                    "gains": g.tolist(),
                    "count": int(use.sum()),
                    "anyOrder": counts.any(0)[:, use].sum(-1).tolist(),
                    "everyOrder": counts.all(0)[:, use].sum(-1).tolist(),
                }
            blocks = []
            for start in range(sl.start, sl.stop, 32):
                block = slice(start, start + 32)
                err = doc["error"][t, block]
                v = trial.score.joint.group(err, total[:, block].mean(3), prob[block])
                u = trial.score.checks.pairs(err, contrasts(delta[:, block].mean(3)))
                jac = contrasts(v).T
                errors.append(float(abs(jac - u).max()))
                blocks.append(jac)
            mat = np.vstack(blocks)
            errors.append(
                float(abs(mat.mean(0) - contrasts(weighted[:, sl].mean((1, 2)))).max())
            )
            series[j].append(mat)
    assert max(errors) < 2e-14
    return {"rows": rows, "maxError": max(errors)}, np.stack(
        [np.column_stack(q) for q in series]
    )


def aggregate(panels):
    data, series = zip(*panels, strict=True)
    means = {
        k: np.mean([p["rows"][k]["gains"] for p in data], axis=0)
        for k in data[0]["rows"]
    }
    x = np.stack(series)
    assert x.shape == (4, 2, 128, 14)
    samples, labels, points = [], [], []
    for j, env in enumerate(ENV):
        counts = np.random.default_rng(SEEDS[j]).multinomial(
            32, [1 / 32] * 32, (20000, 16)
        )
        m = x[:, j].reshape(512, 14)
        samples.append(counts.reshape(20000, 512) @ m / 512)
        points.extend(m.mean(0))
        labels.extend(f"{env}/{s}/{c}" for s in forecast.SCHEDULES for c in TESTS)
    draws = np.column_stack(samples)
    point = np.array(points)
    se = draws.std(0, ddof=1)
    valid = (se > 0) & (np.ptp(draws, axis=0) > 0)
    crit = (
        float(
            np.percentile(abs((draws[:, valid] - point[valid]) / se[valid]).max(1), 95)
        )
        if valid.any()
        else None
    )
    results = {}
    for j, name in enumerate(labels):
        env, s, c = name.split("/")
        assert (
            abs(point[j] - contrasts(means[f"{env}/{s}/all"])[TESTS.index(c)]) < 1e-15
        )
        results[name] = {
            "mean": float(point[j]),
            "se": float(se[j]),
            "lower": float(point[j] - crit * se[j]) if valid[j] else None,
            "upper": float(point[j] + crit * se[j]) if valid[j] else None,
        }
    assert len(results) == 28
    return {
        "panels": data,
        "means": {
            k: dict(zip(METHODS, v.tolist(), strict=True)) for k, v in means.items()
        },
        "tests": results,
        "critical": crit,
    }


def check():
    import rtm_carry_online_budget_initial_limit_score as old

    doc = forecast.replay()
    # Map R4164 raw scores to the exact fixture rows.
    _, _, (features, _, _, _) = old.inputs()
    ix = np.full(doc["reference"].shape[1], -1, dtype=int)
    valid = features["3456_refresh_use"]
    ix[doc["indices"][0].ravel()] = features["3456_initial_index"].ravel()
    ix[doc["indices"][1][:, valid].ravel()] = features["3456_refresh_index"].ravel()
    assert ix.min() >= 0
    raw = []
    for seed in limits.dual.train.SEEDS:
        with np.load(limits.exposure.output(seed)) as f:
            raw.append(f["scores"][[0, 1, 5]][:, ix])
    y = list(forecast.port.score.prior.panels())[2][4]
    masks = list(forecast.port.score.study.old.metadata())[2][2]
    p = panel(doc, np.stack(raw), y, masks)
    result = aggregate([p] * 4)
    ref = json.loads(
        (ROOT / "rtm-autoresearch-4592-initial-limit-score.json").read_text()
    )
    dif = max(
        abs(np.array(ref["rows"]["3456/" + k])[[9, 10, 11, 0, 1, 5]] - v["gains"]).max()
        for k, v in p[0]["rows"].items()
    )
    assert dif < 1e-15
    print("R3456 fixture", dif, len(result["tests"]), p[0]["maxError"])


def run(mode):
    items, key, docs = seal.load()
    signals = predictions(docs)
    bind = commitment(key, docs, signals)
    if mode == "freeze":
        assert not any(seal.target(v).exists() for v in seal.domains.VERSIONS)
        with BOUND.open("x") as f:
            print(json.dumps(bind, sort_keys=True, indent=2, allow_nan=False), file=f)
    assert bind == json.loads(BOUND.read_text())
    if mode != "report":
        print(seal.sha(BOUND))
        return
    main = json.loads(MAIN.read_text())
    head, _, targets = trial.outcomes(items, key)
    assert main["seal"] == key and head == main["publication"]
    data = aggregate(
        [panel(d, z, *p) for d, z, p in zip(docs, signals, targets, strict=True)]
    )
    for k, v in data["means"].items():
        assert abs(v["internal"] - main["means"][k]["Qwen4388"]["R4164"]) < 1e-15
    print(
        json.dumps(
            {
                "run": 4628,
                "commitment": seal.sha(BOUND),
                "publication": head,
                "primary": seal.sha(MAIN),
                **data,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "freeze", "verify", "report"))
    mode = p.parse_args().mode
    if mode == "check":
        check()
    else:
        run(mode)
