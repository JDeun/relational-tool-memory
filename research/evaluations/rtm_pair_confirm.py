"""R848–851. Collect four new unlabelled cohorts with the R827–830 parser families."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_pair_replication as rep
import rtm_pair_update as update
import torch

b, ROOT, study = update.b, update.ROOT, rep.protocol
COHORTS = dict(zip(range(848, 852), rep.families.values(), strict=True))
MODELS = ("olmo-1b", "qwen-2b")


@contextmanager
def active(v):
    # Point the MCP subprocess at this entry point so it accepts the new cohort IDs.
    with patch.object(rep, "families", COHORTS), patch.object(rep, "__file__", __file__), rep.activate(v):
        yield


def features(v, weights, data):
    with active(v):
        raw = rep.base.pilot.build(weights, data["groups"])[0, :, :, :8]
        flags = study.check.receipts(study.probe, {"data": data})
    g = np.arange(32)
    i = v - 848 + 4
    h = (g + i) % 4
    a = (g // 4 + i) % 2
    x = update.encode(raw[g, h], flags[g, h, None, :])[g, :, a, 1]
    assert x.shape == (32, 8, 16)
    return {"version": v, "x": x.tolist(), "novel": data["novel"]}, raw, flags


def frozen():
    result = {}
    report = json.loads((ROOT / "rtm-autoresearch-843-anchored.json").read_bytes())
    for model, ref in zip(MODELS, report["results"], strict=True):
        path = ROOT / f"rtm-autoresearch-843-{model}.json.gz"
        assert model == ref["model"] and b.decoder.sha256_file(path) == ref["sha256"]
        r = b.fresh.read(path)
        result[model] = {k: r[k] for k in ("bridge", "public", "layer", "matrices")}
    return result


def prepare(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = []
    for v in COHORTS:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        rows.append(features(v, weights, data)[0])
    return {"sets": rows, "frozen": frozen()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=tuple(COHORTS))
    parser.add_argument("--folder", type=Path)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            rep.base.main()
    elif args.cohort:
        with active(args.cohort):
            weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
            data = rep.base.study.collect(weights, {}, True)
            b.fresh.write(args.folder / f"r{args.cohort}-unlabelled.json.gz", data)
            print(args.cohort, data["attempts"], flush=True)
    else:
        batch = prepare(args.folder)
        b.fresh.write(args.folder / "r848.json.gz", batch)
        print(study.digest(batch))
