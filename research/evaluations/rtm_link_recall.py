"""R1176–78. Use each recalled likelihood at its address, with one optional check."""

import argparse
import json

import numpy as np
import rtm_link_value as trial
import torch

test, swap, audit = trial.test, trial.swap, trial.audit
study = audit.study
I, J = swap.I, swap.J


def path(model):
    tag = "1178-" + model if model else "1176"
    return test.root / f"rtm-autoresearch-{tag}-recall.json.gz"


def source(model):
    raw = test.b.fresh.read(test.data.PATH)
    assert test.digest(raw) == test.direct.SOURCE and set(raw["held"]) == {"x"}
    x = np.asarray(raw["held"]["x"])[:, -1]
    z = 2 * x.reshape(-1, 2, 4, 2)
    prior = z[:, 0]
    f = prior[0, 1:].sum()
    np.testing.assert_allclose(prior[:, 1:].sum((1, 2)), f, atol=1e-12, rtol=0)
    u = prior[:, 0, 1] / (1 - f)
    v = prior[:, 1:, 1].sum(1) / f
    logs = test.prior.log_change(x)
    clean = z[:, 1, :, 1].sum(1)
    plans = test.b.fresh.read(study.archive(None))
    assert test.digest(plans) == audit.stream.DIRECT
    ref = test.b.fresh.read(trial.study.PATH)
    assert test.digest(ref) == trial.score.LOCK
    rows = ref["rows"]
    codes = {
        k: (np.asarray(rows[k]["bits"]), np.asarray(rows[k]["table"]))
        for k in ("codebook", "threshold", "off")
    }
    key = trial.score.LOCK
    if model:
        prev = trial.study.data.previous
        key = json.loads(
            (test.root / f"rtm-autoresearch-1159-{model}.json").read_bytes()
        )["forecast"]
        bits = prev.read(model, key)[model]["bits"]
        np.testing.assert_array_equal(
            prev.read(None, prev.DIRECT)["off"]["bits"], codes["off"][0]
        )
        codes = {model: (np.array(bits), codes["off"][1])}
    return plans, logs, u, v, float(f), codes, key, clean


def options(obs, u, v, f, code):
    # Each row is treated independently. No original likelihoods or corruption IDs.
    q = 1 / (1 + (1 - f) / f * np.exp(-obs))
    p = u + (v - u) * q
    change = q[:, J] - q[:, I]
    left = change * (v - u)[I]
    right = -change * (v - u)[J]
    value = left**2 + right**2
    z = swap.encode(obs)
    out = {}
    for k, (bits, table) in code.items():
        a = table[bits[I], z[:, J]] * table[bits[J], z[:, I]]
        b = table[bits[I], z[:, I]] * table[bits[J], z[:, J]]
        ratio = a / b
        w = ratio / (120 + ratio.sum(1, keepdims=True))
        hit = audit.ties(w @ swap.MASK)
        best = audit.ties((w * value) @ swap.MASK)
        # D[r,i] is the change at i under swap r. Matched checks rule
        # out incident edges and retain the null's mass in the denominator.
        d = np.zeros((len(obs), 120, 16))
        d[:, np.arange(120), I] = left * w
        d[:, np.arange(120), J] = right * w
        mean = p + d.sum(1)
        miss = p[:, None, :] + ((1 - swap.MASK.T) @ d) / (1 - w @ swap.MASK)[..., None]
        out[k] = (hit, best, mean, miss)
    return p, audit.ties((value / 120) @ swap.MASK), out


def moments(p):
    return np.stack([p, p**2])


def block(log, u, v, f, code, model):
    assert len(np.unique(log)) == 16
    obs = np.vstack([log, log[swap.INDEX]])
    p, nobit, policies = options(obs, u, v, f, code)
    # Simulate the audit only after all decisions are made.
    match = obs == log
    np.testing.assert_array_equal(~match[1:], swap.MASK.astype(bool))
    partner = (obs[:, :, None] == log).argmax(1)
    r, c = np.where(~match)
    fixed = obs[r].copy()
    fixed[np.arange(len(r)), partner[r, c]] = obs[r, c]
    fixed[np.arange(len(r)), c] = log[c]
    np.testing.assert_array_equal(fixed, np.broadcast_to(log, fixed.shape))
    base = moments(p)
    prior = moments(np.broadcast_to(u + (v - u) * f, p.shape))

    def hard(a):
        h = (a * ~match).sum(1)
        return base + (base[:, :1] - base) * h[:, None]

    predictions = (
        {}
        if model
        else {
            "keep": base,
            "ignore": prior,
            "no_bit": hard(nobit),
            "uniform": hard(np.ones_like(p) / 16),
        }
    )
    choices = {} if model else {"no_bit": nobit}
    for k, (hit, best, mean, miss) in policies.items():
        choices.update({k + "_hit": hit, k + "_value": best})
        soft = np.where(match[..., None], miss, p[0])
        predictions.update(
            {
                k + "_hit": hard(hit),
                k + "_value": hard(best),
                k + "_before": moments(mean),
                k + "_soft": (moments(soft) * best[..., None]).sum(2),
            }
        )
    for a in predictions.values():
        assert a.shape == (2, 121, 16) and a.min() >= -1e-12 and a.max() <= 1 + 1e-12
        assert (a[1] - a[0] ** 2).min() >= -1e-12
    return predictions, choices, p[0]


def generate(model):
    plans, logs, u, v, f, codes, key, clean = source(model)
    blocks = []
    drift = 0.0
    for plan in plans["plans"]:
        order = np.asarray(plan["layouts"]["blocked"]["order"])
        for idx in np.asarray(plan["take"])[order].reshape(8, 16):
            code = {k: (b[idx], t) for k, (b, t) in codes.items()}
            pred, choices, p = block(logs[idx], u[idx], v[idx], f, code, model)
            drift = max(drift, float(abs(p - clean[idx]).max()))
            assert drift <= 1e-10
            meta = {
                "ids": idx.tolist(),
                "seed": plan["seed"],
                "audit": {k: study.sha(a) for k, a in choices.items()},
                "forecasts": {k: study.sha(a) for k, a in pred.items()},
            }
            blocks.append((meta, pred, choices, p))
    assert len(blocks) == 256
    return {
        "run": 1178 if model else 1176,
        "model": model,
        "inputs": key,
        "plans": audit.stream.DIRECT,
        "maxDrift": drift,
        "blocks": [b[0] for b in blocks],
    }, blocks


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    model = parser.parse_args().model
    assert not path(model).exists()
    doc, _ = generate(model)
    test.b.fresh.write(path(model), doc)
    print(model, test.digest(doc), doc["maxDrift"])
