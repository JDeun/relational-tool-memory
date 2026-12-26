"""R761. Is provenance recoverable from a compressed predictive memory?"""

import argparse
from pathlib import Path

import numpy as np
import rtm_regime_trial as regime
import torch

from rtm_model.revision_evidence import digest

b, trial, delayed = regime.b, regime.trial, regime.delayed
ROOT = Path("research/results")


def reference(data, weights, *, components=None):
    logs = []
    for run in regime.RUNS:
        trial.select_fixture(run)
        logs.extend(regime.streams(weights, data["groups"][str(run)], None))
    order, masks = regime.assignments()
    selected = [logs[j][0][int(swap)] for j, swap in zip(order, masks["fall"], strict=True)]
    last = np.array([[trace[-1, 3] for trace, _ in selected]])
    starts = regime.population.mixture(last)[0]
    keyed = {}
    for block, (_, points), prior, swap in zip(order, selected, starts, masks["fall"], strict=True):
        for i, (chance, a, c) in points.items():
            posterior = prior * chance / (prior * chance + (1 - prior) * (1 - chance))
            keyed[int(block), i] = (not swap, posterior, a, c)
    identities, beliefs = [], []
    for test in data["tests"]:
        correct, p, a, c = keyed[tuple(test["index"])]
        raw = torch.lerp(c, a, float(p))
        if components is not None:
            components.append((a, c))
        torch.testing.assert_close(raw, raw.new_tensor(test["row"][1]), rtol=0, atol=1e-10)
        identities.append(float(correct))
        beliefs.append(p)
    return np.array(identities), np.array(beliefs)


def ridge(x, context, y, off=False):
    result = x.new_full((256,), torch.nan)
    for k in range(4):
        a, c = context[:256] == k, context[256:] == k
        center, scale, coeff, bias = delayed.probe.fit(x[:256][a], y[a], "linear", 0.01)
        features = x[256:][c]
        if off:
            features = torch.zeros_like(features)
        result[c] = (bias + ((features - center) / scale) @ coeff).clamp(0, 1)
    assert torch.isfinite(result).all()
    return result.numpy()


def evaluate(archive):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    older = b.fresh.read(ROOT / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(older["sealed"]) == older["seal"]
    training = delayed.collect(b.RETRIEVAL, weights)
    cases = older["sealed"]["data"]["cases"]
    y = torch.tensor([not c["swapped"] for c in cases if c["selected"]], dtype=torch.float64)
    data = sealed["data"]
    test = data["tests"]
    labels, belief = reference(data, weights)
    assert y.sum() == labels.sum() == 128
    ctx = torch.tensor([s["row"][0] for s in training + test])
    raw = torch.tensor([s["row"][1] for s in training + test], dtype=torch.float64)
    novel = np.array([s["novel"] for s in test])
    predictions = {
        "half": np.full(256, 0.5),
        "historyOdds": belief,
        "raw": ridge(raw, ctx, y),
        "marginal": ridge(raw[:, 1::2].sum(1, keepdim=True), ctx, y),
    }
    for model in regime.MODELS:
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{model}.json.gz")
        proof = sealed["proofs"][model]
        assert ref["calibration"] == proof["calibration"]
        assert proof["input"] == digest([s["row"] for s in test])
        assert digest([s["row"] for s in training]) == digest([s["row"] for s in sealed["training"][256:]])
        for j, arm in enumerate(("random", "aligned")):
            pieces = []
            for source, context in ((ref, ctx[:256]), (proof, ctx[256:])):
                baseline = torch.tensor(source["anchors"], dtype=torch.float64)[context, 16 * j : 16 * j + 16]
                pieces.append(torch.tensor(source[arm][-256:], dtype=torch.float64) - baseline)
            x = torch.cat(pieces)
            predictions[model + "/" + arm] = ridge(x, ctx, y)
            if j:
                predictions[model + "/off"] = ridge(x, ctx, y, True)
    loss = {k: (v - labels) ** 2 for k, v in predictions.items()}
    reports = {}
    for model in regime.MODELS:
        deltas = {
            k: delayed.compare(loss[k] - loss[model + "/aligned"], novel) for k in ("half", model + "/off", "raw")
        }
        reports[model] = {
            "comparisons": deltas,
            "provenancePass": all(deltas[k]["gain"] >= 0.01 and deltas[k]["pass"] for k in ("half", model + "/off")),
        }
    return {
        "run": 761,
        "source": archive["seal"],
        "train": 256,
        "test": 256,
        "scopes": 32,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "reports": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    torch.set_num_threads(1)
    b.decoder.print_report(evaluate(b.fresh.read(p.parse_args().archive)))
