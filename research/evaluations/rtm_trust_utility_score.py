"""R1227. Compare precommitted downstream writes at the same observation cutoff."""

import argparse
import json

import numpy as np
import rtm_trust_utility_paths as trial
import torch

b, root, digest, plan = trial.b, trial.root, trial.digest, trial.plan
base = trial.surf.baseline
earlier = base.earlier


def link(model, key):
    doc = b.fresh.read(trial.path(model))
    assert (
        digest(doc) == key
        and doc["source"] == trial.fit.DIGEST
        and doc["model"] == model
    )
    data = trial.inputs()
    scores, meta = trial.proof(data, model) if model else trial.direct(data)
    assert meta == doc["meta"] and doc["signals"] == {
        k: v.tolist() for k, v in scores.items()
    }
    slot = trial.prev.data.ORDER.index(("active", 32))
    # Adapt the one actual decision point to the legacy scorer's time index.
    padded = {}
    for k, v in scores.items():
        padded[k] = np.zeros((128, len(trial.prev.data.ORDER)))
        padded[k][:, slot] = v
    return doc | {"signals": padded}


def report(direct, model=None, internal=None):
    docs = [base.link(None, trial.surf.DIRECT), link(None, direct)]
    if model:
        docs.append(link(model, internal))
    old = b.fresh.read(plan.PATH)
    more = b.fresh.read(earlier.prior.PATH)
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert digest(old) == earlier.prev.LOCK and digest(more) == ref["forecasts"]
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    controls = {}
    for name, rec in ref["arms"].items():
        data = more if name in earlier.prior.NAMES else old
        x = np.array([v[name]["joint"] for v in data["paths"]])
        loss = (x[:, :, :, 1].sum(2) - y) ** 2
        assert abs(loss.mean() - rec["tool"]) < 1e-12
        controls[name] = loss
    limit = json.loads((root / "rtm-autoresearch-1222-coupled.json").read_bytes())
    assert limit["source"] == trial.bounds.LOCK
    ceiling = limit["radii"]["0.1"]
    result = base.analyze("active", 32, docs, old, controls, y, phase)
    for doc in docs[1:]:
        for k, meta in doc["meta"].items():
            row = result["arms"][k]
            s = doc["signals"][k][:, trial.prev.data.ORDER.index(("active", 32))]
            row["trainingGain"] = meta["trainingGain"]
            row["increase"] = int((s > 0).sum())
            row["decrease"] = int((s < 0).sum())
            row["maxStrength"] = int((np.abs(s) == 0.1).sum())
            row["fraction"] = row["vsZero"]["tool"] / ceiling["tied"]["grid"]
            assert row["fraction"] <= 1 + 1e-9
            p = np.array([v[k]["D"]["p"] for v in doc["paths"]["active_32"]])
            gain = (controls["active"][:, 32:] - (p - y[:, 32:]) ** 2).reshape(
                64, 2, 32
            ).mean((1, 2)) / 2
            np.testing.assert_allclose(
                gain.mean(), row["vsZero"]["tool"], rtol=0, atol=1e-12
            )
            assert np.all(gain <= np.array(ceiling["byPair"])[:, 2] + 1e-12)
            row["byPair"] = gain.tolist()
    return {
        "run": 1227,
        "direct": direct,
        "internal": internal,
        "model": model,
        "original": trial.surf.DIRECT,
        "pairs": 64,
        "newTargets": 0,
        "primary": model or "utility_bilinear",
        "results": result,
        "pass": result["arms"][model or "utility_bilinear"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True)
    parser.add_argument("--model", choices=trial.internal.MODELS)
    parser.add_argument("--internal")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal)
    b.decoder.print_report(report(args.direct, args.model, args.internal))
