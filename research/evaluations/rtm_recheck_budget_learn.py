"""R922. Uniform continuing-policy action advantages from training targets alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_horizon_score as model
import rtm_recheck_budget_fit as fit
import rtm_recheck_budget_score as score
import torch

policy, b, trial, ROOT = score.policy, score.b, score.trial, score.ROOT
ACTIVE = [i for i, n in enumerate(policy.NODES) if policy.active(*n)]
assert len(ACTIVE) == 27
PATHS = ROOT / "rtm-autoresearch-921-paths.json.gz"
LOCK = ROOT / "rtm-autoresearch-921-choices.json.gz"


def advantage(loss):
    result = []
    for idx in ACTIVE:
        first, j = policy.NODES[idx]
        prefix = () if first < 0 else (first,)
        possible = [tuple(i for i in pair if i < j) == prefix for pair in policy.PAIRS]
        take = np.array([j in pair for pair in policy.PAIRS])
        result.append(
            loss[:, possible & ~take].mean(1) - loss[:, possible & take].mean(1)
        )
    return np.stack(result, -1)


def encode(x):
    m = x.sum(-2).reshape(*x.shape[:-3], 6)
    c = x[..., 1, :].reshape(m.shape)
    q = c.sum(-1, keepdims=True)
    prior = np.concatenate([m, 1 - q, q], -1)
    after = np.concatenate([m + c - q * m, 1 - q, q], -1)
    vector = np.concatenate([prior, after], -1) / 4
    assert vector.min() >= 0 and np.isfinite(vector).all()
    np.testing.assert_allclose(vector.sum(-1), 1, atol=1e-12, rtol=0)
    rec = after[..., :6] - prior[..., :6] + prior[..., 7:8] * prior[..., :6]
    reconstructed = (
        np.stack([m - rec, rec], -2).reshape(*x.shape[:-3], 2, 3, 2).swapaxes(-2, -3)
    )
    np.testing.assert_allclose(reconstructed, x, atol=1e-12, rtol=0)
    return vector


def prepare():
    key, rows, x, y = policy.load(PATHS)
    doc = b.fresh.read(LOCK)
    assert (
        key == doc["inputs"]
        and trial.digest(doc)
        == "57cff4f883485d9a5e1ac458df14563e2d551961398b620d01d88adb35f7f43f"
    )
    price = policy.expected(x[:128])
    assert {k: v.tolist() for k, v in price.items()} == doc["training"]["prices"]
    margin = policy.margins(x, price)["value"][:, ACTIVE]
    states = encode(x[:, ACTIVE])
    pred = np.asarray([r["p"] for r in rows[:128]])
    loss = ((pred - y[:, None, :]) ** 2).sum(-1)
    values = advantage(loss)
    rng = np.random.default_rng(92201)
    order = np.stack([rng.permutation(3456) for _ in range(2)]).reshape(216, 32)
    src = b.fresh.read(ROOT / "rtm-autoresearch-911-inputs.json.gz")
    return {
        "run": 922,
        "from": key,
        "order": order.tolist(),
        "bridges": src["bridges"],
        "train": {
            "x": states[:128].tolist(),
            "margin": margin[:128].tolist(),
            "value": values.tolist(),
        },
        "held": {"x": states[128:].tolist()},
    }


def expand(x, prices, residual):
    base = policy.margins(x, prices)["value"].copy()
    assert residual.shape == (len(x), len(ACTIVE))
    base[:, ACTIVE] += residual
    return policy.rank(base)


def direct(data, x, prices):
    memory, delta = fit.tensors(data["held"]["x"], "cpu")
    choices, proof = {}, {}
    for name, func in (("linear", model.linear), ("bilinear", model.bilinear)):

        def fn(m, d, w, func=func):
            return func(m, d, w).sigmoid() - 0.5

        w, loss = fit.fit(data, fn, "cpu")
        assert w.norm() > 0 and w.isfinite().all()
        assert (
            not fn(memory, delta, torch.zeros_like(w)).any()
            and not fn(memory, torch.zeros_like(delta), w).any()
        )
        residual = fn(memory, delta, w).numpy().reshape(len(x), 27)
        choices[name] = expand(x, prices, residual)
        proof[name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "range": [float(residual.min()), float(residual.max())],
        }
    return choices, proof


def lock(folder):
    data = prepare()
    _, _, x, _ = policy.load(PATHS)
    prices = policy.expected(x[:128])
    choice, proof = direct(data, x[128:], prices)
    original = b.fresh.read(LOCK)["choice"]["value"]
    np.testing.assert_array_equal(
        expand(x[128:], prices, np.zeros((384, 27))), original
    )
    ballot = {
        "run": 922,
        "inputs": trial.digest(data),
        "training": proof,
        "choices": {k: v.tolist() for k, v in choice.items()},
    }
    b.fresh.write(folder / "r922.json.gz", data)
    b.fresh.write(folder / "r922-choices.json.gz", ballot)
    print(ballot["inputs"], trial.digest(ballot))


def report():
    data = b.fresh.read(ROOT / "rtm-autoresearch-922-inputs.json.gz")
    assert data == prepare()
    ballot = b.fresh.read(ROOT / "rtm-autoresearch-922-choices.json.gz")
    assert ballot["inputs"] == trial.digest(data)
    _, _, x, _ = policy.load(PATHS)
    choices, proof = direct(data, x[128:], policy.expected(x[:128]))
    assert (
        proof == ballot["training"]
        and {k: v.tolist() for k, v in choices.items()} == ballot["choices"]
    )
    rows, ref, key = score.replay(PATHS, LOCK)
    errors, counts, t, novel, phase = score.results(rows, ref | choices)
    original = json.loads((ROOT / "rtm-autoresearch-921-budget.json").read_bytes())
    assert original["choices"] == key
    result = {}
    for name, selected in choices.items():
        comp = score.compare(errors, name, "value", novel, t, phase)
        for i, k in enumerate(score.PANELS):
            row = comp["panels"][k]
            bank = original["brier"][k]
            loss = float(errors[name][i].mean())
            best = min(bank[j] for j in (*ref, "random"))
            row.update(
                brier=loss,
                vsBest=best - loss,
                changes=int((selected != ref["value"]).reshape(3, 128)[i].sum()),
            )
            row["pass"] = row["pass"] and row["novel"] >= 0 and best - loss >= 0.0005
        comp.update(selection=counts[name])
        comp["pass"] = all(r["pass"] for r in comp["panels"].values())
        result[name] = comp
    return {
        "run": 922,
        "inputs": ballot["inputs"],
        "lock": trial.digest(ballot),
        "heldTargets": 24576,
        "newTargets": 0,
        "results": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.folder:
        lock(args.folder)
    else:
        b.decoder.print_report(report())
