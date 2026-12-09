import argparse
import hashlib
import json
import re
import sys
from itertools import combinations
from pathlib import Path
from time import monotonic

import torch

from paired_exchangeability import rounded


FAMILIES = {"train": (0, 1, 2, 4, 7, 8, 11, 15), "search": (3, 5, 10, 12)}
RESETS = 4096
CALLS = 16
STEPS = 128
STATES = 512
CLASSES = 5
METHODS = ("additive", "unit_pair", "all_pairs")


def state_index(x):
    assert len(x) == 9 and all(type(value) is int and value in (2, 3) for value in x)
    return sum((value - 2) << (8 - i) for i, value in enumerate(x))


def read_observed(stream):
    counts = {family: [[0] * (CLASSES + 1) for _ in range(STATES)] for split in FAMILIES.values() for family in split}
    seen = set()
    indices = dict.fromkeys(FAMILIES, 0)
    digest = hashlib.sha256()
    for line in stream:
        digest.update(line)
        record = json.loads(line)
        assert record.keys() == {"manifest", "observations"}
        manifest, rows = record["manifest"], record["observations"]
        assert manifest.keys() == {"id", "family", "reset", "split", "calls"}
        split = manifest["split"]
        assert split in FAMILIES
        index = indices[split]
        assert index < RESETS and manifest["id"] == f"{split}-{index}"
        assert manifest["calls"] == len(rows) == CALLS
        family_set = FAMILIES[split]
        family = family_set[index % len(family_set)]
        assert manifest["family"] == f"descriptor-{family}"
        reset = manifest["reset"]
        assert re.fullmatch(r"[a-f0-9]{64}", reset) and reset not in seen
        indices[split] += 1
        seen.add(reset)
        shared = rows[0]["x"][5:7]
        for row in rows:
            assert row.keys() == {"x", "y"}
            x, y = row["x"], row["y"]
            assert x[5:7] == shared
            assert y is None or type(y) is int and 0 <= y < CLASSES
            if split == "train":
                assert (x[4], x[7], x[8]) != (2, 3, 3)
            key = state_index(x)
            assert key >> 5 == family
            counts[family][key][CLASSES if y is None else y] += 1
    assert all(n == RESETS for n in indices.values()) and len(seen) == 2 * RESETS
    return {k: torch.tensor(v, dtype=torch.float64) for k, v in counts.items()}, digest.hexdigest()


def features():
    binary = torch.arange(STATES).unsqueeze(1) >> torch.arange(8, -1, -1)
    signs = (2 * (binary & 1) - 1).to(torch.float64)
    pairs = list(combinations(range(9), 2))
    cross = torch.stack([signs[:, i] * signs[:, j] for i, j in pairs], dim=1)
    dense = torch.cat((torch.ones((STATES, 1), dtype=torch.float64), signs, cross), dim=1)
    active = {"additive": list(range(10)), "unit_pair": [*range(10), 10 + pairs.index((1, 2))], "all_pairs": list(range(46))}
    mask = torch.tensor([[i in active[name] for i in range(46)] for name in METHODS], dtype=torch.float64)
    assert dense.shape == (STATES, 46)
    return dense.unsqueeze(0) * mask.unsqueeze(1)


def fit(design, rows):
    known = rows[:, :CLASSES]
    counts = known.sum(dim=0) + 1
    prior = 0.01 + 0.95 * counts / counts.sum()
    observed = known.sum()
    assert observed > 0
    weights = torch.zeros((len(design), design.shape[-1], CLASSES), dtype=torch.float64, requires_grad=True)

    def predictions():
        return 0.99 * (design @ weights + prior.log()).softmax(dim=-1) + 0.01 * prior

    for _ in range(STEPS):
        forecast = predictions()
        loss = -(known * forecast.log()).sum(dim=(1, 2)) / observed
        loss += 1e-4 * weights.square().mean(dim=(1, 2)) / 2
        loss.sum().backward()
        with torch.no_grad():
            assert torch.isfinite(weights.grad).all()
            weights.sub_(0.5 * weights.grad).clamp_(-5, 5)
            weights.grad = None
    return torch.cat((prior.expand(1, STATES, CLASSES), predictions().detach()), dim=0)


def totals(prediction, counts):
    observed, missing = counts[:, :CLASSES], counts[:, CLASSES]
    brier = prediction.square().sum(dim=-1, keepdim=True) + 1 - 2 * prediction
    difference = brier[1] - brier[2]
    delta = (difference * observed).sum()
    return {"calls": counts.sum().item(), "known": observed.sum().item(), "brier": (brier * observed).sum(dim=(1, 2)).tolist(),
            "nll": (-(prediction.log() * observed).sum(dim=(1, 2))).tolist(),
            "minimum": (delta + (difference.min(dim=1).values * missing).sum()).item(),
            "maximum": (delta + (difference.max(dim=1).values * missing).sum()).item()}


def summarize(rows):
    calls, known = (sum(row[key] for row in rows) for key in ("calls", "known"))
    methods = {}
    for i, name in enumerate(("prior", *METHODS)):
        methods[name] = {"brier": sum(row["brier"][i] for row in rows) / known,
                         "nll": sum(row["nll"][i] for row in rows) / known}
    return {"calls": int(calls), "known": int(known), "scores": methods,
            "unit_gain_bounds": [sum(row[bound] for row in rows) / calls for bound in ("minimum", "maximum")]}


def run(stream):
    started = monotonic()
    torch.set_num_threads(4)
    counts, digest = read_observed(stream)
    design = features()
    train = sum(counts[family] for family in FAMILIES["train"])
    search_counts = sum(counts[family] for family in FAMILIES["search"])
    search = summarize([totals(fit(design, train), search_counts)])
    by_family = {}
    matched, mismatched = [], []
    for family in FAMILIES["train"]:
        rows = counts[family]
        data = train - rows
        assert rows.sum().item() == RESETS * CALLS // len(FAMILIES["train"])
        prediction = fit(design, data)
        metrics = totals(prediction, rows)
        (matched if (family >> 2 & 1) == (family >> 1 & 1) else mismatched).append(metrics)
        by_family[str(family)] = summarize([metrics])
    alternate = {"matched": summarize(matched), "mismatched": summarize(mismatched)}
    center = alternate["matched"]["scores"]
    gain = center["additive"]["brier"] - center["unit_pair"]["brier"]
    search_scores = search["scores"]
    search_penalty = search_scores["unit_pair"]["brier"] - search_scores["additive"]["brier"]
    assert monotonic() - started <= 120
    return {"run": "088", "fixture_sha256": digest, "resets_per_split": RESETS, "calls_per_reset": CALLS,
            "scalar_parameters_per_method": 46 * CLASSES, "steps_per_fit": STEPS, "fits_per_method": 1 + len(by_family),
            "train_known": int(train[:, :CLASSES].sum().item()), "search": search, "by_family": by_family,
            "auxiliary": alternate, "matched_gain": gain, "search_penalty": search_penalty,
            "keep_unit_pair": gain >= 0.01 and search_penalty <= 0.02}


def predict_unit(payload):
    torch.set_num_threads(4)
    assert payload.keys() == {"train", "queries"}
    assert len(payload["train"]) == 40 and len(payload["queries"]) == 256
    counts = torch.zeros((STATES, CLASSES + 1), dtype=torch.float64)
    for row in payload["train"]:
        assert row.keys() == {"x", "y"}
        y = row["y"]
        assert y is None or type(y) is int and 0 <= y < CLASSES
        counts[state_index(row["x"]), CLASSES if y is None else y] += 1
    prior, unit = fit(features()[1:2], counts)
    assert prior.shape == unit.shape == (STATES, CLASSES)
    return {"predictions": unit[[state_index(x) for x in payload["queries"]]].tolist(),
            "allocated_parameters": 46 * CLASSES, "steps": STEPS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--pilot-predict", action="store_true")
    args = parser.parse_args()
    if args.pilot_predict:
        print(json.dumps(predict_unit(json.load(sys.stdin))))
    elif args.verify:
        report = run(sys.stdin.buffer)
        assert rounded(report) == rounded(json.loads(args.verify.read_text()))
    else:
        print(json.dumps(run(sys.stdin.buffer), indent=2))
