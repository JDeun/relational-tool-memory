"""R5266. Cyclic cause misbinding and inverse repair through frozen Qwen writes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_wait_predict as pred
import torch

REG = "321bcb9a41a5807c8429fe9bc3bd2cf95be648a6"
SEAL = pred.ROOT / "rtm-autoresearch-5119-wait-commitment.json"
LOCK = "d7b823977458855812ed81f58b575f503d1204a28c055ab48bb47261f26c5c07"
PATH = pred.ROOT / "rtm-autoresearch-5266-cause-repair.npz"
KINDS = ("internal", "direct")
ORDERS = ("restored", "forward", "backward")


def rotate(x, direction):
    assert x.ndim == 3 and x.shape[1:] == (2, 8) and direction in (-1, 1)
    q = x[:, 0, 4:7]
    assert np.isfinite(x).all() and q.min() >= 0 and q.sum(1).max() <= 1 + 1e-12
    changed = x.copy()
    changed[:, 0, 4:7] = np.roll(q, direction, axis=1)
    np.testing.assert_allclose(changed[:, 0, 4:7].sum(1), q.sum(1), rtol=0, atol=1e-15)
    return changed


def versions(x):
    a, b = rotate(x, 1), rotate(x, -1)
    reconstructed = rotate(a, -1)
    np.testing.assert_array_equal(reconstructed, x)
    np.testing.assert_array_equal(rotate(b, 1), reconstructed)
    return reconstructed, a, b


def original(i):
    assert pred.sha(SEAL) == LOCK and pred.sha(pred.NORMAL) == pred.NORMAL_LOCK
    path = pred.output(i)
    assert (
        pred.sha(path)
        == json.loads(SEAL.read_text())["files"]["research/results/" + path.name]
    )
    with np.load(path) as data, np.load(pred.NORMAL) as normal:
        np.testing.assert_array_equal(data["weights"], pred.locks())
        x = pred.transform(data["x"], normal)
        scores = data["scores"][:2, :, :2]
    assert scores.shape == (2, 5, 2, len(x), 2)
    return x, scores


def check(i, doc):
    x, scores = original(i)
    result = doc[f"panel{i}"]
    assert result.shape == (3, *scores.shape) and np.isfinite(result).all()
    gap = np.max(abs(result[0] - scores))
    assert gap < 1e-8
    np.testing.assert_array_equal(doc[f"writes{i}"], np.stack(versions(x)))
    audits = doc[f"checks{i}"]
    assert audits.shape == (2, 5, 3, 3) and audits.max() < 1e-8
    assert str(doc["registration"]) == REG and str(doc["archive"]) == LOCK
    return float(gap)


@torch.no_grad()
def evaluate(reader, i, doc):
    x, scores = original(i)
    writes = np.stack(versions(x))
    batch = torch.from_numpy(writes)
    results = np.empty((3, *scores.shape))
    checks = np.zeros((2, 5, 3, 3))
    for j, training in enumerate(pred.MODELS[:2]):
        for k, seed in enumerate(pred.dual.train.SEEDS):
            with np.load(training.output(seed)) as src:
                weights = [torch.from_numpy(src["w_" + name]) for name in KINDS]
            for pos, rows in enumerate(batch):
                for c, (w, name) in enumerate(zip(weights, KINDS, strict=True)):
                    values = torch.cat(
                        [pred.dual.read(reader, b, w, name) for b in rows.split(256)]
                    )
                    results[pos, j, k, c] = values.numpy()
                # Check both output slots against a full forward on each intervention.
                probe = rows[torch.linspace(0, len(rows) - 1, 4).long()]
                z = pred.model.write(probe, weights[0])
                corners = pred.model.net.corners(z)
                raw = reader.full(corners)
                ref = pred.model.net.joint(raw) / reader.scale[False]
                off = pred.dual.read(reader, probe, weights[0], "relationOff")
                current = pred.dual.read(reader, probe, weights[0], "internal")
                checks[j, k, pos] = [
                    (raw - reader.logits(corners)).abs().max().item(),
                    (ref[:, pred.dual.SLOTS] - current).abs().max().item(),
                    off.abs().max().item(),
                ]
                assert checks[j, k, pos].max() < 1e-8
            np.testing.assert_allclose(
                results[0, j, k], scores[j, k], atol=1e-8, rtol=0
            )
    doc[f"writes{i}"], doc[f"panel{i}"], doc[f"checks{i}"] = writes, results, checks
    return check(i, doc)


def run(path):
    start = perf_counter()
    reader = pred.model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    doc = {"registration": np.array(REG), "archive": np.array(LOCK)}
    for i in range(4):
        gap = evaluate(reader, i, doc)
        print("panel", i, gap, perf_counter() - start, flush=True)
    assert torch.equal(before, reader.base.net.ordinary())
    doc["ordinary"] = np.array([len(before), 0])
    pred.model.save(PATH, doc)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model", type=Path, required=True)
    run(parser.parse_args().model)
