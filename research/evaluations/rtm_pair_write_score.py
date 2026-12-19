"""R840. Check frozen readouts, direct replay and the matched held-data comparison."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_write_data as source
import rtm_pair_write_train as train
import torch

study = source.study
audit = source.update.second.audit


def replay(data):
    memory, delta = train.tensors(data[:4], "cpu")
    labels = train.labels(data[:4], "cpu")
    matrix, loss = train.train(train.direct, memory, delta, labels)
    return matrix, loss


def evaluate(data, path, trained):
    r = source.b.fresh.read(path)
    assert r["run"] == 840 and r["inputs"] == study.digest(data) and r["seed"] == train.SEED
    name = r["model"]
    ref = source.b.fresh.read(source.ROOT / f"rtm-autoresearch-834-{name}.json.gz")
    assert r["bridge"] == ref["bridge"] and r["public"] == ref["public"]
    assert all(len(v) == 64 and np.isfinite(v).all() for v in r["trainingLoss"].values())
    assert all(np.array(x).shape == (8, 8) and np.isfinite(x).all() for x in r["matrices"].values())
    matrix, loss = trained
    np.testing.assert_allclose(r["trainingLoss"]["direct"], loss, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(matrix.numpy(), r["matrices"]["direct"], atol=1e-5, rtol=1e-5)
    y = np.asarray([d["y"] for d in data[4:]])
    novel = np.array([d["novel"] for d in data[4:]], bool)
    p = {k: np.array(v).reshape(y.shape) for k, v in r["predictions"].items()}
    assert all(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in p.values())
    x = np.array([d["x"] for d in data[4:]])
    before = x[..., :8]
    after = x[..., 8:]
    np.testing.assert_allclose(2 * before[..., 1::2].sum(-1), p["prior"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(2 * after[..., 1::2].sum(-1), p["base"], atol=2e-7, rtol=0)
    projected = after + (after - before) @ np.array(r["matrices"]["direct"])
    np.testing.assert_allclose(np.clip(2 * projected[..., 1::2].sum(-1), 0, 1), p["direct"], atol=2e-7, rtol=0)
    errors = {k: (v - y) ** 2 for k, v in p.items()}
    brier = {k: float(v.mean()) for k, v in errors.items()}
    gain = {k: v - brier["internal"] for k, v in brier.items() if k != "internal"}
    blocks = (errors["direct"] - errors["internal"]).reshape(4, 4, 8, 8).mean((2, 3))
    bounds = audit.bootstrap(blocks)
    unseen = float((errors["base"] - errors["internal"])[novel].mean())
    clean = sum(v["cases"] for v in r["ordinary"].values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in r["ordinary"].values()
    )
    recovered = max(r["restore"], r["withdraw"]) <= 1e-6
    passed = min(gain.values()) >= 0.001 and bounds[0] > 0 and unseen >= 0 and clean and recovered
    return {
        "model": name,
        "sha256": source.b.decoder.sha256_file(path),
        "costs": r["costs"],
        "brier": brier,
        "gain": gain,
        "bounds": bounds,
        "blocks": blocks.tolist(),
        "novelVsBase": unseen,
        "ordinaryPreserved": clean,
        "reversible": recovered,
        "pass": passed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = source.b.fresh.read(args.inputs)["sets"]
    assert data == source.prepare()
    trained = replay(data)
    results = [evaluate(data, path, trained) for path in args.proofs]
    assert sorted(r["model"] for r in results) == ["olmo-1b", "qwen-2b"]
    source.b.decoder.print_report(
        {
            "run": 840,
            "newTargets": 0,
            "heldTargets": 1024,
            "trainingTargets": 1024,
            "results": results,
            "advance": all(r["pass"] for r in results),
        }
    )
