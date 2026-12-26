"""R3451–3453. Independently check the seal, quadratic gains and pooled bootstrap."""

import json

import numpy as np
import rtm_carry_online_budget_trial as trial
import torch

seal = trial.seal
PATH = seal.SEAL.with_name("rtm-autoresearch-3456-trust-trial.json")


def moments(doc, y, t):
    p = doc["one"][t]
    delta = doc["two"][t] - p
    linear = 2 * (y[:, None] - p) * delta
    square = delta**2
    after = np.arange(64) >= doc["steps"][:, 6, None, None]
    raw = np.zeros((10, *linear.shape))
    for k in range(10):
        initial = doc["first"][:, :, t]
        updated = doc["last"][:, :, t]
        a, b = initial[:, min(k, 5)], updated[:, min(k, 5)]
        if k == 6:
            a = b = initial[:, 0]
        elif k == 7:
            a, b = initial[:, 0], np.ones_like(a)
        elif k >= 8:
            a = b = np.full_like(a, 1.0 if k == 8 else 0.2)
        for mask, x in ((~after, a), (after, b)):
            raw[k] += mask * (
                linear * x.mean(0)[..., None] - square * (x**2).mean(0)[..., None]
            )
    return raw


def pairs(err, effect):
    # Directly average both decisions for every unordered pair, including ties.
    w = trial.joint.data.a.W
    i, j = np.triu_indices(32, 1)
    choice = err[i, :, None] - err[j, None, :]
    weight = np.outer(w, w)
    left = ((choice > 0) + 0.5 * (choice == 0)) * weight
    right = weight - left
    value = (
        np.einsum("mip,ip->mi", effect[:, i], left.sum(-1))
        + np.einsum("miq,iq->mi", effect[:, j], right.sum(-2))
    ) / 2
    mean = value.mean(1)
    return np.stack(
        [32 * mean - 31 * value[:, (i != k) & (j != k)].mean(1) for k in range(32)]
    )


def check(doc, y, masks, result, seeds=seal.SEEDS):
    errors = []
    mu = []
    samples = []
    keys = []
    for j, env in enumerate(("usual", "shifted")):
        sl = slice(j * 128, (j + 1) * 128)
        columns = []
        for t, s in enumerate(trial.SCHEDULES):
            raw = moments(doc, y, t)
            tag = f"{env}/{s}"
            g = (raw[:, sl] * doc["prob"][t, sl, :, None]).sum(2)
            for name, mask in masks.items():
                row = result["rows"][tag + "/" + name]
                assert row["count"] == mask[sl].sum()
                values = g[:, mask[sl]].mean(-1)
                errors.extend(abs(values - [row["mean"][m] for m in trial.NAMES]))
            jack = np.concatenate(
                [
                    pairs(doc["error"][t, h : h + 32], raw[:, h : h + 32].mean(-1))
                    for h in range(sl.start, sl.stop, 32)
                ]
            )
            columns.append(jack[:, :1] - jack[:, 1:])
            keys.extend(tag + "/internal/" + name for name in trial.NAMES[1:])
        x = np.column_stack(columns)
        mu.extend(x.mean(0))
        ns = np.random.default_rng(seeds[j]).multinomial(
            32, np.ones(32) / 32, (20000, 4)
        )
        samples.append(sum(ns[:, k] @ b for k, b in enumerate(np.split(x, 4))) / 128)
    assert len(errors) == 240 and max(errors) < 1e-15
    mu = np.array(mu)
    draws = np.column_stack(samples)
    sd = draws.std(0, ddof=1)
    assert len(keys) == 36 and draws.shape == (20000, 36)
    if (sd <= 0).any():
        assert result["critical"] is None and all(
            v["lower"] is None for v in result["tests"].values()
        )
        positive = False
    else:
        quantile = np.percentile(((draws - mu) / sd).max(1), 95)
        assert abs(quantile - result["critical"]) < 1e-9
        lower = mu - quantile * sd
        for i, key in enumerate(keys):
            assert abs(result["tests"][key]["mean"] - mu[i]) < 1e-15
            assert abs(result["tests"][key]["lower"] - lower[i]) < 1e-15
        positive = bool((lower > 0).all())
    protected = sum(
        row["mean"]["internal"] >= 0
        for key, row in result["rows"].items()
        if not key.endswith("/all")
    )
    assert protected == result["protected"]
    assert (positive and protected == 20) == result["pass"]
    print(
        "checked 240 means, 36 simultaneous bounds and decision, max row error",
        max(errors),
    )


def audit():
    items, key, doc = seal.load()
    result = json.loads(PATH.read_text())
    assert (
        result["seal"] == key and result["requests"] == 16384 and result["run"] == 3456
    )
    rows = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert result["sources"][str(v)] == seal.sha(path)
        block = seal.panel.b.fresh.read(path)
        assert result["publication"] == block["publication"]
        rows.append(trial.decode(item, block, key))
    y, phase = map(np.concatenate, zip(*rows, strict=True))
    check(doc, y, trial.masks(y, phase, items), result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
