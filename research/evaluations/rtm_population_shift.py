"""R753. Change of retrieval quality between scopes, without target feedback."""

import json
from pathlib import Path

import numpy as np
import rtm_population_trust as pop
import torch

from rtm_model.revision_evidence import digest

b, regions = pop.b, pop.regions


def reset(last, hazard=1 / 16, points=17):
    assert 0 <= hazard <= 1
    x, w = np.polynomial.legendre.leggauss(points)
    x = (x + 1) / 2
    weights = np.broadcast_to(w / 2, (len(last), points)).copy()
    starts = []
    for p in last.T:
        starts.append((weights * x).sum(1))
        weights *= x * p[:, None] + (1 - x) * (1 - p[:, None])
        weights /= weights.sum(1, keepdims=True)
        weights = (1 - hazard) * weights + hazard * w / 2
    return np.stack(starts, axis=1)


def window(last):
    values = []
    for j in range(last.shape[1]):
        values.append(pop.starting_trust(last[:, max(0, j - 8) : j + 1], 6)[:, -1])
    return np.stack(values, axis=1)


def study(archive, records):
    rng = np.random.default_rng(75301)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    change = rng.integers(8, 25, (len(order), 1))
    index = np.arange(32)
    switched = index >= change
    early = switched & (index < change + 8)
    labels = pop.observed(archive)[order]
    table = {}
    for key, mask in (
        ("fall", switched),
        ("rise", ~switched),
        ("original", np.zeros_like(switched)),
        ("swapped", np.ones_like(switched)),
    ):
        panel = np.asarray(records)[order, mask.astype(int)]
        last = panel[:, :, -1, 3]
        starts = {
            "constant": pop.starting_trust(last),
            "half": np.full(last.shape, 0.5),
            "reset": reset(last),
            "window": window(last),
        }
        np.testing.assert_allclose(starts["constant"], reset(last, 0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(starts["half"], reset(last, 1), atol=1e-12, rtol=0)
        np.testing.assert_allclose(starts["reset"], reset(last, points=34), atol=1e-12, rtol=0)
        loss = {k: ((pop.estimate(panel, v) - labels) ** 2).mean(-1) for k, v in starts.items()}
        full = {k: float(v.mean()) for k, v in loss.items()}
        item = {"brier": full, "gainOverConstant": full["constant"] - full["reset"]}
        if key in ("fall", "rise"):
            first = {k: float(v[early].mean()) for k, v in loss.items()}
            item["firstEight"] = first
            item["earlyGain"] = first["constant"] - first["reset"]
            item["initialTrustAfterFour"] = {k: float(v[index == change + 4].mean()) for k, v in starts.items()}
            item["pass"] = item["earlyGain"] >= 0.002 and full["half"] >= full["reset"]
        else:
            item["pass"] = item["gainOverConstant"] >= -0.0005
        table[key] = item
    return {
        "run": 753,
        "seal": archive["seal"],
        "scopes": 32,
        "cases": 2048,
        "rearrangements": 512,
        "conditions": table,
        "advance": all(v["pass"] for v in table.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-747-budget-evidence.json.gz"))
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    records = regions.paths(data)
    assert regions.seal(data, records) == json.loads(regions.commitment.read_bytes())
    b.decoder.print_report(study(archive, records))
