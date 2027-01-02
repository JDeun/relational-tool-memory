"""R1186–87. Allocate one record check across four concurrent groups of sixteen."""

import argparse

import numpy as np
import rtm_link_window as trial
import torch

test, swap = trial.test, trial.swap
I, J = trial.I, trial.J
MASS = np.r_[0.5, np.full(120, 0.5 / 120)]


def path(model):
    tag = "1187-" + model if model else "1186"
    return test.root / f"rtm-autoresearch-{tag}-allocation.json.gz"


def lottery(values, mass):
    # Coefficient j = probability that exactly j competitors tie and none wins.
    n, k = values.shape
    assert n == 4 and mass.shape == (k,) and abs(mass.sum() - 1) < 1e-12
    vals = np.round(values, 12)
    p = np.zeros_like(vals, dtype=float)
    for i in range(n):
        order = np.argsort(vals[i])
        xs = vals[i, order]
        cum = np.r_[0.0, mass[order].cumsum()]
        lo = cum[np.searchsorted(xs, vals, side="left")]
        tied = cum[np.searchsorted(xs, vals, side="right")] - lo
        lo[i] = 1
        tied[i] = 0
        if i == 0:
            coeff = np.zeros((n + 1, n, k))
            coeff[0] = 1.0
        coeff[1:] = coeff[1:] * lo + coeff[:-1] * tied
        coeff[0] *= lo
    for j in range(n):
        p += coeff[j] / (j + 1)
    assert np.max(abs(coeff[-1])) == 0 and abs((p @ mass).sum() - 1) < 1e-11
    return p


def scores(obs, u, v, f, code, base):
    assert np.all(np.diff(np.sort(obs, axis=1), axis=1) != 0)
    q = 1 / (1 + (1 - f) / f * np.exp(-obs))
    p = u + (v - u) * q
    value = (q[:, I] - q[:, J]) ** 2 * ((v - u)[I] ** 2 + (v - u)[J] ** 2)
    rows = {}

    def add(k, g, w=1.0):
        val = g @ swap.MASK
        rows[k] = (val.max(1) * w, swap.audit.ties(val))

    if base:
        add("no_bit", value / 120, 0.5)
    z = swap.encode(obs)
    for k, (bits, table) in code.items():
        a = table[bits[I], z[:, J]] * table[bits[J], z[:, I]]
        b = table[bits[I], z[:, I]] * table[bits[J], z[:, J]]
        ratio = a / b
        weight = ratio / (120 + ratio.sum(1, keepdims=True))
        add(k + "_value", weight * value)
    return p, rows


def allocate(groups):
    out = {}
    audit = {}
    for name in groups[0][1]:
        value, actions = map(
            np.stack, zip(*(group[1][name] for group in groups), strict=True)
        )
        chance = lottery(value, MASS)
        hit = (actions[:, 1:] * swap.MASK).sum(2)
        # After locking actions, integrate the response to an original lookup.
        pred = np.stack([p for p, _ in groups])
        raw = trial.old.moments(pred)
        delta = raw[:, :, :1] - raw[:, :, 1:]
        keep = (raw * MASS[:, None]).sum(2)
        full = (delta * hit[..., None]).mean(2) / 2
        chosen = (delta * (hit * chance[:, 1:])[..., None]).mean(2) / 2
        out[name] = np.stack([keep, keep + full, keep + full / 4, keep + chosen])
        audit[name] = np.stack([value, chance], axis=0)
    return out, audit


def stream(model):
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE and set(doc["held"]) == {"x"}
    plans = test.b.fresh.read(trial.old.study.archive(None))
    assert test.digest(plans) == swap.audit.stream.DIRECT
    codes, key = trial.codes(model, False)
    train = test.prior.log_change(np.array(doc["train"]["x"])[:, 32:]).reshape(128, 32)
    x = np.array(doc["held"]["x"])[:, 32:]
    logs = test.prior.log_change(x).reshape(192, 32)
    z = 2 * x.reshape(192, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    for plan in plans["plans"]:
        order = np.array(plan["layouts"]["blocked"]["order"])
        for batch in np.array(plan["take"])[order].reshape(2, 4, 16):
            preds = []
            checks = []
            for t in range(32):
                cat = swap.encode(train[:, t])
                tables = {n: trial.lookup(tr, cat) for n, (tr, _) in codes.items()}
                groups = []
                for ids in batch:
                    links = {
                        n: (bits[ids], tables[n]) for n, (_, bits) in codes.items()
                    }
                    l = logs[ids, t]
                    obs = np.vstack([l, l[swap.INDEX]])
                    groups.append(
                        scores(obs, u[ids, t], v[ids, t], f[t], links, not model)
                    )
                result, allocation = allocate(groups)
                preds.append(result)
                checks.append(allocation)
            data = {n: np.stack([row[n] for row in preds]) for n in preds[0]}
            meta = {
                "seed": plan["seed"],
                "ids": batch.tolist(),
                "source": key,
                "predictions": {n: trial.old.study.sha(a) for n, a in data.items()},
                "allocation": {
                    n: trial.old.study.sha(np.stack([row[n] for row in checks]))
                    for n in data
                },
            }
            yield meta, data


def generate(model):
    blocks = [m for m, _ in stream(model)]
    assert len(blocks) == 64
    return {
        "run": 1187 if model else 1186,
        "model": model,
        "plans": swap.audit.stream.DIRECT,
        "source": test.direct.SOURCE,
        "blocks": blocks,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    m = parser.parse_args().model
    assert not path(m).exists()
    doc = generate(m)
    test.b.fresh.write(path(m), doc)
    print(m, test.digest(doc))
