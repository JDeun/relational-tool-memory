"""R1004. Exact hindsight bounds for binary internal correction at two checks."""

import argparse
import json

import numpy as np
import rtm_recheck_information as task
import torch

learn, b, root = task.learn, task.b, task.root
PAIRS = learn.policy.PAIRS
NODES = task.engine.train.NODES


def enumerate_paths(take, skip):
    # Each path fixes the entire prefix until its second check.
    paths = np.ones((len(take), 28), bool)
    for a, (first, last) in enumerate(PAIRS):
        for j in range(last + 1):
            node = (-1 if j <= first else first, j)
            on = j in (first, last)
            if node in NODES:
                paths[:, a] &= (take if on else skip)[:, NODES.index(node)]
            else:
                assert on
    return paths


def backward(take, skip):
    # Work backwards using bitsets, with one bit for each possible final pair.
    result = {}
    for j in reversed(range(8)):
        for i in range(-1, j):
            if i < 0 and j == 7:
                continue
            node = i, j
            advance = result[j, j + 1] if i < 0 else 1 << PAIRS.index(node)
            if node in NODES:
                k = NODES.index(node)
                result[node] = take[:, k] * advance | skip[:, k] * result[i, j + 1]
            else:
                result[node] = advance
    return (result[-1, 0][:, None] & (1 << np.arange(28))) != 0


def reachable(m, s, gate):
    on = m >= 0
    alternate = m + np.where(gate, s, 0) >= 0
    take, skip = on | alternate, ~on | ~alternate
    paths = enumerate_paths(take, skip)
    np.testing.assert_array_equal(paths, backward(take, skip))
    assert paths.any(1).all()
    return paths


def bound(paths, loss, base, novel, states, extra):
    n = paths.sum(1)

    def gain(mask):
        assert mask.shape == base.shape and mask.any()
        gain = ((base[:, None, :] - loss) * mask[:, None, :]).sum(-1)
        return float(np.where(paths, gain, -np.inf).max(1).sum() / mask.sum())

    overall = gain(np.ones_like(base, bool))
    assert overall >= -1e-12
    return {
        "movable": int((n > 1).sum()),
        "reachable": int(n.sum()),
        "histogram": np.bincount(n, minlength=29).tolist(),
        "vsRemoved": overall,
        "vsBest": overall - extra,
        "novel": gain(np.broadcast_to(novel[:, None], base.shape)),
        "phases": {
            name: gain(states == k)
            for k, name in enumerate(learn.score.check.phases.NAMES)
        },
    }


def report(model):
    doc = b.fresh.read(task.path(model))
    src = json.loads((root / f"rtm-autoresearch-1002-{model}.json").read_bytes())
    assert task.trial.digest(doc) == src["decisions"]
    _, x, prices, margins = task.engine.inputs()
    proof = b.fresh.read(root / f"rtm-autoresearch-922-{model}.json.gz")
    _, meta = task.engine.validate(proof, model, x, prices, margins)
    assert meta["valid"]
    s = np.asarray(proof["predictions"]["residual"]).reshape(384, 27)
    m = np.asarray(margins)
    first = task.base.PRIOR[None, :]
    change = task.base.gap(x[:, learn.ACTIVE]) > task.TOL
    masks = {
        "first": first,
        "second": ~first,
        "afterChange": (~first) & change,
        "either": True,
    }
    sets = {k: reachable(m, s, v) for k, v in masks.items()}
    sets["anyPair"] = np.ones_like(sets["either"])
    rows, controls, _ = learn.score.replay(learn.PATHS, learn.LOCK)
    single = reachable(m, s, False)
    assert np.all(single.sum(1) == 1)
    np.testing.assert_array_equal(single.argmax(1), controls["value"])
    for a, c in (("afterChange", "second"), ("first", "either"), ("second", "either")):
        assert np.all(~sets[a] | sets[c])
    prior = b.fresh.read(task.base.path(model))
    assert task.trial.digest(prior) == doc["source"]
    for k, idx in [
        ("afterChange", prior["choices"]["afterChange"]),
        ("either", doc["choices"][task.PRIMARY]),
        ("either", proof["pairs"]),
    ]:
        assert sets[k][np.arange(384), idx].all()
    _, y, phase, novel, ids = learn.policy.budget.audit.load()
    assert ids == b.fresh.read(root / "rtm-autoresearch-911-inputs.json.gz")["heldIDs"]
    loss = (np.array([r["p"] for r in rows]) - y.reshape(384, 1, 64)) ** 2
    base = loss[np.arange(384), controls["value"]]
    ref = src["results"][task.PRIMARY]["panels"]
    panels = {}
    for i, k in enumerate(learn.score.PANELS):
        sl = slice(128 * i, 128 * (i + 1))
        item = ref[str(k)]
        candidate = loss[np.arange(384), doc["choices"][task.PRIMARY]]
        assert abs((base[sl] - candidate[sl]).mean() - item["gain"]) <= 1e-12
        extra = item["gain"] - min(0.0, item["vsBest"])
        panels[k] = {
            "best": item["best"] if item["vsBest"] <= 0 else task.PRIMARY,
            "bestGain": extra,
            "bounds": {
                name: bound(paths[sl], loss[sl], base[sl], novel[i], phase[i], extra)
                for name, paths in sets.items()
            },
        }
    return {
        "run": 1004,
        "model": model,
        "source": src["decisions"],
        "newTargets": 0,
        "heldTargets": 24576,
        "diagnosticOnly": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=task.engine.MODELS, required=True)
    b.decoder.print_report(report(parser.parse_args().model))
