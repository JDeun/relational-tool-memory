"""R922. Recompute every reached decision before scoring the three fixed backbones."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_recheck_budget_learn as learn
import rtm_recheck_internal_train as train
import torch

score, b, ROOT, trial = learn.score, learn.b, learn.ROOT, learn.trial
MODELS = ("olmo-1b", "qwen-2b", "gemma-e2b")


def inputs():
    data = b.fresh.read(ROOT / "rtm-autoresearch-922-inputs.json.gz")
    assert trial.digest(data) == train.DIGEST and data == learn.prepare()
    _, _, x, _ = learn.policy.load(learn.PATHS)
    prices = learn.policy.expected(x[:128])
    margins = learn.policy.margins(x[128:], prices)["value"][:, learn.ACTIVE].tolist()
    assert trial.digest(margins) == train.MARGINS
    assert train.NODES == [learn.policy.NODES[i] for i in learn.ACTIVE]
    return data, x[128:], prices, margins


def chronological(margins, trace):
    seq = iter(trace)

    def query(ids):
        result = []
        for idx in ids:
            actual, score = next(seq)
            assert actual == idx and np.isfinite(score)
            result.append(score)
        return result

    pairs, _ = train.sequential(margins, query)
    assert next(seq, None) is None
    return np.array(pairs)


def validate(proof, model, x, prices, margins):
    assert proof["run"] == 922 and proof["inputs"] == train.DIGEST
    assert proof["model"] == model and proof["margins"] == train.MARGINS
    assert (
        proof["report"]
        == b.fresh.read(ROOT / f"rtm-autoresearch-903-{model}.json.gz")["report"]
    )
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert (
        len(proof["trainingLoss"]) == 216 and np.isfinite(proof["trainingLoss"]).all()
    )
    pred = {k: np.asarray(v) for k, v in proof["predictions"].items()}
    assert all(v.shape == (10368,) and np.isfinite(v).all() for v in pred.values())
    assert all(((pred[k] >= 0) & (pred[k] <= 1)).all() for k in ("learned", "frozen"))
    diff = pred["learned"] - pred["frozen"]
    np.testing.assert_allclose(diff, pred["residual"], atol=1e-7, rtol=0)
    trace = proof["trace"]
    pairs = chronological(margins, trace)
    np.testing.assert_array_equal(pairs, proof["pairs"])
    checks = {k: proof[k] for k in ("withdraw", "restore", "same", "remove")}
    checks["reached"] = float(max(abs(pred["residual"][idx] - v) for idx, v in trace))
    assert all(0 <= v < np.inf for v in checks.values())
    ordinary = list(proof["ordinary"].values())
    preserved = sum(v["cases"] for v in ordinary) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary
    )

    def choices(name):
        return learn.expand(x, prices, pred[name].reshape(384, 27))

    original = learn.expand(x, prices, np.zeros((384, 27)))
    identical = all(
        np.array_equal(original, choices(k)) and np.abs(pred[k]).max() <= 1e-6
        for k in ("currentOnly", "retracted", "removed")
    )
    consistent = all(
        np.array_equal(pairs, choices(k)) for k in ("residual", "restored")
    )
    valid = bool(
        preserved
        and identical
        and consistent
        and np.linalg.norm(w) > 0
        and max(checks.values()) <= 1e-6
    )
    return pairs, {
        "valid": valid,
        "ordinary": preserved,
        "controlPairs": identical,
        "prefixPairs": consistent,
        "reads": len(trace),
        "checks": checks,
    }


def report(folder):
    data, x, prices, margins = inputs()
    rows, ref, key = score.replay(learn.PATHS, learn.LOCK)
    assert (
        key
        == json.loads((ROOT / "rtm-autoresearch-921-budget.json").read_bytes())[
            "choices"
        ]
    )
    direct, training = learn.direct(data, x, prices)
    ballot = b.fresh.read(ROOT / "rtm-autoresearch-922-choices.json.gz")
    assert ballot["training"] == training and ballot["choices"] == {
        k: v.tolist() for k, v in direct.items()
    }
    choices = ref | direct
    controls = [*choices, "random"]
    models = {}
    for model in MODELS:
        path = folder / f"r922-{model}.json.gz"
        proof = b.fresh.read(path)
        choices[model], meta = validate(proof, model, x, prices, margins)
        models[model] = meta | {
            "sha256": b.decoder.sha256_file(path),
            **{
                k: proof[k]
                for k in ("trainSeconds", "readSeconds", "prefixSeconds", "peakBytes")
            },
        }
    errors, counts, t, novel, phase = score.results(rows, choices)
    for model, meta in models.items():
        comp = score.compare(errors, model, "value", novel, t, phase)
        for i, k in enumerate(score.PANELS):
            row = comp["panels"][k]
            best = min(controls, key=lambda n: errors[n][i].mean())
            gain = float((errors[best][i] - errors[model][i]).mean())
            row.update(
                best=best,
                vsBest=gain,
                brier=float(errors[model][i].mean()),
                changes=int((choices[model] != ref["value"]).reshape(3, 128)[i].sum()),
            )
            row["pass"] = row["pass"] and gain >= 0.0005 and row["novel"] >= 0
        meta.update(comp, selection=counts[model])
        meta["pass"] = meta["valid"] and all(v["pass"] for v in comp["panels"].values())
    return {
        "run": 922,
        "inputs": train.DIGEST,
        "heldTargets": 24576,
        "newTargets": 0,
        "models": models,
        "pass": all(v["pass"] for v in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.export:
        data, _, _, margins = inputs()
        b.fresh.write(args.folder / "r922.json.gz", data)
        b.fresh.write(args.folder / "r922-margins.json.gz", margins)
    else:
        b.decoder.print_report(report(args.folder))
