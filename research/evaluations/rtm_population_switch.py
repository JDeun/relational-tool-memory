"""R754. Track two opposing reliability states under abrupt and partial changes."""

import json
from pathlib import Path

import numpy as np
import rtm_population_shift as shift
import torch

from rtm_model.revision_evidence import digest

pop, b, regions = shift.pop, shift.b, shift.regions


def switching(last):
    high = np.full(len(last), 0.5)
    result = []
    for p in last.T:
        result.append(0.05 + 0.9 * high)
        good = high * (0.95 * p + 0.05 * (1 - p))
        bad = (1 - high) * (0.05 * p + 0.95 * (1 - p))
        high = (15 * good + bad) / (16 * (good + bad))
    return np.stack(result, axis=1)


def panels():
    rng = np.random.default_rng(75301)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    change = rng.integers(8, 25, (len(order), 1))
    switched = np.arange(32) >= change
    u = np.random.default_rng(75401).random(order.shape)
    masks = {
        "fall": switched,
        "rise": ~switched,
        "original": np.zeros_like(switched),
        "swapped": np.ones_like(switched),
        "partialFall": u < np.where(switched, 0.9, 0.1),
        "partialRise": u < np.where(switched, 0.1, 0.9),
        "mixed": u < 0.5,
    }
    return order, change, masks


def study(archive, records, policy=switching, run=754):
    order, change, masks = panels()
    labels = pop.observed(archive)[order]
    table = {}
    for key, mask in masks.items():
        panel = records[order, mask.astype(int)]
        last = panel[:, :, -1, 3]
        starts = {
            "constant": pop.starting_trust(last),
            "half": 0.5,
            "reset": shift.reset(last),
            "candidate": policy(last),
        }
        loss = {k: ((pop.estimate(panel, v) - labels) ** 2).mean(-1) for k, v in starts.items()}
        full = {k: float(v.mean()) for k, v in loss.items()}
        item = {"brier": full}
        if key in ("original", "swapped", "mixed"):
            against = "half" if key == "mixed" else "constant"
            item["pass"] = full["candidate"] <= full[against] + 0.0005
        else:
            first = (np.arange(32) >= change) & (np.arange(32) < change + 8)
            early = {k: float(v[first].mean()) for k, v in loss.items()}
            gain = early["constant"] - early["candidate"]
            item.update(firstEight=early, earlyGain=gain)
            item["pass"] = (
                gain > 0 if key.startswith("partial") else gain >= 0.002 and full["candidate"] <= full["half"]
            )
        table[key] = item
    return {
        "run": run,
        "seal": archive["seal"],
        "scopes": 32,
        "cases": 2048,
        "rearrangements": 512,
        "conditions": table,
        "advance": all(v["pass"] for v in table.values()),
    }


def inputs():
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-747-budget-evidence.json.gz"))
    assert digest(archive["sealed"]) == archive["seal"]
    data = archive["sealed"]["data"]
    records = regions.paths(data)
    assert regions.seal(data, records) == json.loads(regions.commitment.read_bytes())
    return archive, np.asarray(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(study(*inputs()))
