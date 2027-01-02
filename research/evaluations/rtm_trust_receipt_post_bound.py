"""R1515. Simultaneous bounds over arbitrary labels and one answer per history."""

import argparse
from itertools import combinations

import numpy as np
import rtm_trust_receipt_post_score as score
import torch

post = score.post


def endpoints(p, q):
    assert p.shape == q.shape and p.ndim == 3 and p.shape[1] == 2
    return np.stack((q * q - p * p, (1 - q) ** 2 - (1 - p) ** 2), -1)


def upper(g):
    return float(g.max(-1).mean(-1).max(-1).mean() + 1e-12)


def bounds(pred):
    p = pred["rtm"]
    gains = {k: endpoints(p, q) for k, q in pred.items() if k != "rtm"}
    singles = {k: upper(g) for k, g in gains.items()}
    grid = [
        (upper((i * gains[a] + (16 - i) * gains[b]) / 16), a, b, i)
        for a, b in combinations(sorted(set(gains) - {"sum"}), 2)
        for i in range(17)
    ]
    ceiling, a, b, i = min(grid)
    assert ceiling <= min(v for k, v in singles.items() if k != "sum") + 1e-12
    return {
        "single": singles,
        "upper": ceiling,
        "pair": [a, b],
        "firstWeight": i / 16,
        "pairsWithWeights": len(grid),
    }


def run(lock):
    doc = post.b.fresh.read(post.PATH)
    _, info = score.audit(doc, lock)
    sig = doc["signals"]
    joint = np.asarray(sig["rtm"])
    add = np.asarray(sig["episode"]) + np.asarray(sig["relation"])
    pred = score.prepare(info, sig | {"sum": add})
    results = {}
    for k, sl in (("usual", slice(128)), ("shifted", slice(128, 256))):
        parts = {key: v[sl] for key, v in pred.items()}
        results[k] = bounds(parts)
        results[k]["interactionRatio"] = float(
            np.linalg.norm(joint[sl] - add[sl]) / np.linalg.norm(joint[sl])
        )
    return {"run": 1515, "newTargets": 0, "lock": lock, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    post.b.decoder.print_report(run(parser.parse_args().lock))
