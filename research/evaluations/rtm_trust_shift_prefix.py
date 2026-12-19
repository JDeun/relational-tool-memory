"""R1445. Apply the R1444 rule to observed prefixes without any target access."""

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_shift_stopping as plan
import rtm_trust_shift_trial as trial
import torch

model, panel, b, digest = trial.model, trial.panel, trial.b, trial.digest
math, train = model.math, model.train
ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
NOISE = plan.F(1, 5)
COST = plan.F(1, 1000)
PATH = trial.root / "rtm-autoresearch-1445-forecast.json.gz"
KINDS = ("bilinear", "softmax", "permuted", "attention")


@lru_cache
def table(past):
    prior = plan.history(NOISE, past)[1]
    decisions = plan.solve(prior, NOISE, COST)[-1]
    return {(n, k): flag for n, rows in decisions.items() for k, flag in rows}


def estimate(old, n, k):
    prior = plan.history(NOISE, old)[1]
    post = [
        p * plan.likelihood(r, NOISE, n, k)
        for r, p in zip(plan.RATES, prior, strict=True)
    ]
    return float(sum(x * r for x, r in zip(post, plan.RATES, strict=True)) / sum(post))


def decide(past, recent):
    old = None if past is None else sum(int(y >= 0) for y in past)
    policy = table(old)
    k = 0
    for n in range(9):
        if policy[n, k]:
            return n, estimate(old, n, k)
        k += int(recent[ORDER[n]] >= 0)
    raise AssertionError


def history(past, recent):
    n, p = decide(past, recent)
    blind, q = decide(None, recent)
    sizes = {"stop": n, "blind": blind, "continuous": n}
    rates = {"stop": p, "blind": q}
    old = sum(int(v >= 0) for v in past)
    for j in range(9):
        prefix = [recent[g] for g in ORDER[:j]]
        k = sum(int(v >= 0) for v in prefix)
        rates[f"binary{j}"] = estimate(old, j, k)
        rates[f"continuous{j}"] = math.priors(past, prefix + [0.0] * (8 - j))[0][
            "joint"
        ]
        sizes[f"binary{j}"] = sizes[f"continuous{j}"] = j
    rates["continuous"] = rates[f"continuous{n}"]
    assert p == rates[f"binary{n}"]
    return sizes, rates


def direct(doc):
    rows = []
    x = []
    for prior, entry in zip(doc["history"], doc["entries"], strict=True):
        past = prior["logs"]
        recent = entry["calibration"]["logs"]
        sizes, rates = history(past, recent)
        t = entry["target"]
        pred = {}
        for k, r in rates.items():
            a, s = math.mix(t["odds"], t["force"], t["ignore"], r)
            pred[k] = a
            if k == "continuous":
                u = np.array(t["x"])
                u[..., 1] = np.tanh(s / 2)
                x.append(u)
        rows.append({"sizes": sizes, "rates": rates, "tool": pred})
    data = {
        field: {
            k: np.stack([r[field][k] for r in rows]).tolist() for k in rows[0][field]
        }
        for field in rows[0]
    }
    return data, torch.tensor(np.stack(x), dtype=torch.float32).reshape(-1, 8)


def confirm(doc, baseline, raw):
    assert raw["run"] == 1445 and raw["training"] == model.LOCK
    assert raw["inputs"] == digest(doc) and raw["baseline"] == digest(baseline)
    assert raw["hook"]["error"] <= 1e-5 and raw["off"] <= 1e-6
    arms = {k: np.asarray(v) for k, v in raw["tool"].items()}
    data, x = direct(doc)
    for key in ("rates", "sizes"):
        assert raw[key] == data[key]
    for k, v in data["tool"].items():
        np.testing.assert_array_equal(arms[k], v)
    assert set(arms) == set(data["tool"]) | set(KINDS)
    assert all(
        p.shape == model.SHAPE and p.min() >= 0 and p.max() <= 1 for p in arms.values()
    )
    h = raw["hook"]
    np.testing.assert_array_equal(
        h["ids"], 512 * np.arange(32) + x[:, 5].numpy().reshape(32, 512).argmax(1)
    )
    np.testing.assert_allclose(
        arms["attention"].ravel()[h["ids"]], h["full"], rtol=0, atol=1e-5
    )
    full = np.array(raw["sizes"]["stop"]) == 8
    for k in (*KINDS, "continuous8"):
        baseline_key = "joint" if k == "continuous8" else k
        pred = np.asarray(baseline["predictions"][baseline_key])
        mask = np.ones(32, dtype=bool) if k == "continuous8" else full
        np.testing.assert_allclose(arms[k][mask], pred[mask], atol=1e-6, rtol=0)
    return arms


@torch.no_grad()
def infer(doc, baseline, path):
    start = perf_counter()
    out, x = direct(doc)
    times = {"controls": perf_counter() - start}
    cfg, params = model.weights()
    # Qwen initialization uses autograd to scale the response at the origin.
    with torch.enable_grad():
        net = train.load(path)
    assert cfg == train.describe(net)
    for kind in (*KINDS, "off"):
        start = perf_counter()
        w = params.get(kind, params["attention"])
        y = torch.cat([model.predict(net, u, w, kind) for u in x.split(128)])
        times[kind] = perf_counter() - start
        if kind == "attention":
            out["hook"] = model.hooks(net, x, w, y)
        if kind == "off":
            out["off"] = float(
                abs(y.numpy() - np.array(out["tool"]["continuous"]).ravel()).max()
            )
        else:
            out["tool"][kind] = y.reshape(model.SHAPE).tolist()
    out.update(
        run=1445,
        training=model.LOCK,
        inputs=digest(doc),
        baseline=digest(baseline),
        seconds=times,
    )
    confirm(doc, baseline, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    assert not PATH.exists() and not any(
        trial.target(v).exists() for v in trial.fresh.VERSIONS
    )
    inputs, base = map(b.fresh.read, (panel.INPUT, model.PATH))
    assert base["valid"] and digest(inputs) == base["inputs"]
    result = infer(inputs, base, args.checkpoint)
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result), result["sizes"]["stop"], result["hook"]["error"])
