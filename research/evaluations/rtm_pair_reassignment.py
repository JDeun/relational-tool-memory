"""R817. Blind bijective reassignment of two sets of past episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_trust as pair
import torch

b, trial, ROOT = pair.b, pair.trial, pair.ROOT


def collect(version, rng):
    run, x, y, novel, seal = pair.direction.data(version)
    arc = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-notice-evidence.json.gz")
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    traces, compatibility, order = [], [], []
    with run.fresh_domains():
        for v in run.study.RUNS:
            trial.select_fixture(v)
            scopes = arc["sealed"]["data"]["groups"][str(v)]
            records = {
                (s["split"], s["group"]): trial.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            offset = len(order)
            for i in (0, 1, 2, 3, 8, 9, 10, 11):
                for j in (i, i + 4):
                    s = scopes[j]
                    split, g = s["split"], s["group"]
                    assert g == j % 8
                    other = records[split, (g + 4) % 8]
                    supplied = {
                        (split, g): records[split, g],
                        (split, (g + 3) % 8): other,
                        (split, (g + 5) % 8): other,
                    }
                    trace, c = pair.group(run.study.regime.ret, weights, s, supplied)
                    order.append(offset + j)
                    np.testing.assert_allclose(trace[0, 0], x[offset + j, 0, :, 1], rtol=0, atol=1e-10)
                    np.testing.assert_allclose(trace[3, 0], x[offset + j, 0, :, 0], rtol=0, atol=1e-10)
                    traces.append(trace)
                    compatibility.append(c)
    assert sorted(order) == list(range(32))
    truth = rng.integers(0, 2, (16, 2)) @ np.array([2, 1])
    # Candidate k denotes the records assigned to the left stream. The right takes their complements.
    # Both traces already use the local order (own, other).
    idx = truth[:, None, None] ^ np.arange(4)[None, None, :]
    c = np.take_along_axis(np.asarray(compatibility).reshape(16, 2, 4), idx, axis=2)
    np.testing.assert_allclose(c[:, 0], c[:, 1, ::-1], rtol=1e-12, atol=1e-12)
    raw = np.stack(traces)[:, pair.INDEX[:, 3]].reshape(16, 2, 4, 2, 64)
    aligned = np.take_along_axis(raw, idx[..., None, None], axis=2)
    return {
        "seal": seal,
        "order": order,
        "truth": truth.tolist(),
        "paths": aligned.tolist(),
        "compatibility": c.tolist(),
        "neutral": np.stack(traces)[:, 0, 0].reshape(16, 2, 64).tolist(),
        "labels": y[order].reshape(16, 2, 64).tolist(),
        "novel": novel[order].reshape(16, 2).tolist(),
    }


def predict(paths, c):
    p, z = paths.transpose(3, 0, 1, 4, 2)
    common = np.log(c).sum(1, keepdims=True)[:, :, None, :]
    both = z + z[:, ::-1]
    return {k: pair.mix(p, v) for k, v in (("local", z + common), ("joint", both + common), ("noAgreement", both))}


def score(data):
    paths = np.asarray(data["paths"])
    c = np.asarray(data["compatibility"])
    truth = np.asarray(data["truth"])
    y = np.asarray(data["labels"])
    novel = np.asarray(data["novel"], bool)
    estimates = predict(paths, c)
    reference = paths[np.arange(len(paths)), :, truth, 0, :]
    assert reference.shape == y.shape
    estimates.update(ignore=(np.asarray(data["neutral"]), None), reference=(reference, None))
    results = {}
    for name, (pred, w) in estimates.items():
        errors = (pred - y) ** 2
        row = {
            "early": float(errors[:, :, :8].mean()),
            "novel": float(errors[novel, :8].mean()),
            "all": float(errors.mean()),
        }
        if w is not None:
            correct = w[np.arange(len(paths)), :, :, truth]
            row["confidence"] = float(correct[:, :, :8].mean())
            row["last"] = float(correct[:, :, -1].mean())
        results[name] = row
    joint = results["joint"]
    gain = {k: results[k]["early"] - joint["early"] for k in ("local", "ignore", "noAgreement")}
    passed = (
        min(gain.values()) >= 0.001
        and joint["confidence"] > results["local"]["confidence"]
        and all(results["local"][k] >= joint[k] for k in ("novel", "all"))
    )
    return {"scores": results, "gain": gain, "advance": passed}


def read():
    path = ROOT / "rtm-autoresearch-817-paths.json.gz"
    report = json.loads((ROOT / "rtm-autoresearch-817-reassignment.json").read_bytes())
    assert report["sha256"] == b.decoder.sha256_file(path)
    return b.fresh.read(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(81701)
    data = {str(v): collect(v, rng) for v in pair.VERSIONS}
    results = {k: score(d) for k, d in data.items()}
    b.fresh.write(args.output, data)
    b.decoder.print_report(
        {
            "run": 817,
            "sha256": b.decoder.sha256_file(args.output),
            "newTargets": 0,
            "sets": results,
            "advance": all(v["advance"] for v in results.values()),
        }
    )
