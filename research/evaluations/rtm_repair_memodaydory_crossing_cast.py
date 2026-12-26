"""Distinguish arithmetic precision from different synthetic backbone draws."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_crossing as trial
import torch
from rtm_repair_memodaydory_crossing_effect import effect

REG = "527388a456a4e355dc451a378beb4bcd0bb21a04"
SOURCE = "bbb9af112d40a75b1f3248c35a3e6ca320b598826c17955d21a6de174d8eb492"
PAIRS = {"fp32": "fp64", "fp64": "fp32"}


def metadata():
    return {
        "registration": REG,
        "reference": SOURCE,
        "pairs": PAIRS,
        "study": trial.protocol(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def cast_run(src, dst, dense=False):
    """Replace only the toy backbone. Draw the two heads at the original precision."""
    factory = trial.readers
    source = trial.TOLS[src][0]
    target = trial.TOLS[dst][0]

    def matched(dtype, end):
        if dtype != target or src == dst:
            raise ValueError("Unexpected calculation precision")
        net = factory(source, end)[0]
        if any(t.dtype != source for t in net.w.values()):
            raise ValueError("Unexpected source precision")
        w = {k: t.to(dtype) for k, t in net.w.items()}
        return SimpleNamespace(c=net.c, w=w), None, None

    with patch.object(trial, "readers", matched):
        return trial.run(target, dense=dense)


def collect(path):
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = {}
    for src, dst in PAIRS.items():
        for k, a in cast_run(src, dst).items():
            raw[src + "_" + k] = a
    io.save(path, metadata(), raw)


def differences():
    counts = {}
    for end in trial.ENDS:
        a, b = (trial.readers(p, end)[0] for p in (torch.float32, torch.float64))
        if a.c != b.c or a.w.keys() != b.w.keys():
            raise ValueError("Architecture drift")
        different = {}
        for k, x in a.w.items():
            y = b.w[k]
            if x.shape != y.shape:
                raise ValueError("Weight shape changed")
            different[k] = int((x != y.to(x.dtype)).sum())
        if counts and counts != different:
            raise ValueError("Unexpected end-specific weights")
        counts = different
    return {
        "names": len(counts),
        "differentNames": sum(v > 0 for v in counts.values()),
        "differentElementsByName": counts,
        "differentElements": sum(counts.values()),
    }


def compare(before, after, first, second):
    changed = {}
    for key in trial.KEYS[:3]:
        if (
            before[key].shape != after[key].shape
            or before[key].dtype != after[key].dtype
        ):
            raise ValueError("Incomparable event traces")
        changed[key] = {
            m: np.argwhere(before[key][:, j] != after[key][:, j]).tolist()
            for j, m in enumerate(trial.MODES)
        }
    same = not any(rows for key in changed.values() for rows in key.values())
    return {
        "changed": changed,
        "before": first["exclusiveEarlier"],
        "after": second["exclusiveEarlier"],
        "match": same and first["exclusiveEarlier"] == second["exclusiveEarlier"],
    }


def score(path, digest, prior):
    new = io.load(path, digest)
    old = io.load(prior, SOURCE)
    info = json.loads(path.read_text())
    for k, v in metadata().items():
        if k not in ("torch", "numpy") and info.get(k) != v:
            raise ValueError("Protocol mismatch")
    reports = {}
    for src, dst in PAIRS.items():
        a = {k: old.pop(src + "_" + k) for k in trial.KEYS}
        b = {k: new.pop(src + "_" + k) for k in trial.KEYS}
        if a["h42"].dtype.name != src.replace("fp", "float") or b[
            "h42"
        ].dtype.name != dst.replace("fp", "float"):
            raise ValueError("Unexpected dtype")
        first, second = effect(a), effect(b)
        checks = trial.audit(
            b, cast_run(src, dst), cast_run(src, dst, dense=True), trial.TOLS[dst][1]
        )
        reports[src] = {
            "execution": dst,
            "audit": checks,
            "work": second["workCandidate"],
            "rowLayers": {k: v["row_layers"] for k, v in second["paths"].items()},
            **compare(a, b, first, second),
        }
    if new or old:
        raise ValueError("Unexpected archive fields")
    return {
        "registration": REG,
        "seal": digest,
        "reference": SOURCE,
        "draws": differences(),
        "reports": reports,
        "stable": all(x["audit"]["validated"] and x["match"] for x in reports.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "score"))
    p.add_argument("path", type=Path)
    p.add_argument("--seal")
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "collect":
        if args.seal or args.prior:
            p.error("Collect without viewing the previous outputs")
        collect(args.path)
    elif args.seal and args.prior:
        print(
            json.dumps(
                score(args.path, args.seal, args.prior), allow_nan=False, sort_keys=True
            )
        )
    else:
        p.error("Expected --seal and --prior")
