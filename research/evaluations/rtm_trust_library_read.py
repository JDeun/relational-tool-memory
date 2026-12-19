"""R1292. Evaluate the learned temporary-rule prior on held evidence only."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_library as lib
import torch

replay, b, digest, score = lib.replay, lib.b, lib.digest, lib.score
LOCK = "d9826ecdc00f6af273fcd14f8add394fbd1c79061e40e2c0ea94ab8e9190fcb6"
PATH = score.root / "rtm-autoresearch-1292-library.json.gz"


def tables():
    doc = b.fresh.read(lib.PATH)
    assert digest(doc) == LOCK
    a, l, p = (np.array(doc[k]) for k in ("a", "likelihood", "prior"))
    t, _ = lib.learn(a, l, p)
    for k, v in t.items():
        np.testing.assert_allclose(v, doc["tables"][k], atol=1e-12, rtol=0)
    return {k: np.array(v) for k, v in doc["tables"].items()}


def read(args, t):
    a, prior, rows, ledger, h = args
    np.testing.assert_allclose(prior, t["frozen"][0], atol=1e-12, rtol=0)
    result = {}
    times = {}
    for k, v in t.items():
        start = perf_counter()
        p = a @ v
        assert p.min() > 0 and abs(p.sum() - 1) < 1e-10
        result[k] = replay.age.filter_age(a, p, rows, ledger, 0.01, h)[0]
        times[k] = perf_counter() - start
        np.testing.assert_allclose(
            result[k][0], result["frozen"][0], atol=1e-12, rtol=0
        )
    return result, times


def prepare():
    t = tables()
    answers = {k: [] for k in t}
    elapsed = {k: [] for k in t}
    for i, ((panel, j), args) in enumerate(replay.cases(range(20))):
        assert i == (8 * panel if panel < 16 else 128 + 16 * (panel - 16)) + j
        state, cost = read(args, t)
        for k in t:
            answers[k].append(state[k])
            elapsed[k].append(cost[k])
        if (i + 1) % 32 == 0:
            print(i + 1, file=sys.stderr, flush=True)
    ref = score.frozen()
    z = np.stack(answers["frozen"])
    assert z.shape == (192, 64, 4, 2)
    r = np.concatenate(
        [
            ref["pairs"]
            .transpose(0, 3, 1, 2, 4, 5, 6, 7)
            .reshape(128, 4, 64, 4, 2)[:, 3],
            ref["mixed"].reshape(64, 4, 64, 4, 2)[:, 3],
        ]
    )
    error = float(abs(z - r).max())
    assert error < 1e-10
    return {
        "run": 1292,
        "source": LOCK,
        "base": score.SOURCE,
        "maxError": error,
        "states": {k: np.stack(v).tolist() for k, v in answers.items()},
    }, elapsed


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost", type=Path)
    args = parser.parse_args()
    doc, elapsed = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    if args.cost:
        with args.cost.open("x") as stream:
            json.dump(
                {"run": 1292, "predictions": digest(doc), "secondsPerHistory": elapsed},
                stream,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
    print(digest(doc), doc["maxError"])
    for k, v in elapsed.items():
        print(k, len(v), float(np.mean(v)), float(np.median(v)))
