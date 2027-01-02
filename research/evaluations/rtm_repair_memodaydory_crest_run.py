"""Localize the first live-tensor peak without conditioning on any labels."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_capsule_model import Capsule
from rtm_repair_memodaydory_crest_trace import Located
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_seam_trace import LiveStorage

REG = "754aa5bd071097425dffd1cc1a5c5f7100fd3f89"
SEEDS = tuple(range(987201, 987209))
TOL = {"float32": 2e-5, "float64": 1e-12}
CHUNKS = (2, 1)


def metadata():
    return {
        "registration": REG,
        "seeds": list(SEEDS),
        "chunks": list(CHUNKS),
        "threads": 1,
        "tolerances": TOL,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "mode": "pair",
        "writer": False,
    }


class Probe(Capsule):
    trace = None

    def layer(self, x, j, cond=None):
        if self.trace is not None:
            self.trace.set_stage(j)
        out = super().layer(x, j, cond)
        if self.trace is not None and j == 51:
            self.trace.set_stage(52)
        return out


def sample(net, ids, loc):
    with LiveStorage() as plain:
        reference = net.capsule(ids, loc, None, "pair").numpy().copy()
    with Located() as scan:
        net.trace = scan
        try:
            result = net.capsule(ids, loc, None, "pair").numpy().copy()
        finally:
            net.trace = None
    return {
        "reference": reference,
        "result": result,
        "width": int(ids.shape[1]),
        "plain": int(plain.peak),
        "located": int(scan.peak),
        "events": json.dumps(scan.rows(), sort_keys=True, allow_nan=False),
    }


def collect(folder):
    folder.mkdir()
    torch.set_num_threads(1)
    out = {}
    with patch.object(core, "YN", (1, 2)):
        for kind in TOL:
            dtype = getattr(torch, kind)
            data = []
            for seed in SEEDS:
                config, weights, ids, loc, _ = fixture(dtype, seed)
                data.append(
                    [sample(Probe(config, weights, chunk=c), ids, loc) for c in CHUNKS]
                )
            for key in data[0][0]:
                out[kind + "_" + key] = np.asarray(
                    [[r[key] for r in row] for row in data]
                )
    io.save(folder / "peak.json", metadata(), out)


def describe(archive):
    summaries = {}
    for kind, tol in TOL.items():
        records = []

        def get(key, kind=kind):
            return archive[kind + "_" + key]

        for k, seed in enumerate(SEEDS):
            ref, alt = get("result")[k]
            if (
                ref.dtype != np.dtype(kind)
                or ref.shape != (8,)
                or not np.isfinite([ref, alt]).all()
            ):
                raise ValueError("Wrong precision or result")
            reference = get("reference")[k]
            err = abs(ref.astype(float) - alt.astype(float)) / (
                1 + abs(ref.astype(float))
            )
            item = {
                "seed": seed,
                "width": 16 + 4 * (seed % 4),
                "maxScaledError": float(err.max()),
                "signMismatches": int((np.sign(ref) != np.sign(alt)).sum()),
                "chunks": {},
            }
            for i, chunk in enumerate(CHUNKS):
                rows = json.loads(get("events")[k, i])
                if (
                    [v["stage"] for v in rows] != list(range(-1, 53))
                    or item["width"] != get("width")[k, i]
                    or any(r["peak"] < 0 or not r["op"] for r in rows)
                ):
                    raise ValueError("Unexpected stage, size or operator")
                maximum = max(r["peak"] for r in rows)
                winners = [r for r in rows if r["peak"] == maximum]
                item["chunks"][str(chunk)] = {
                    "first": winners[0],
                    "tiedStages": [r["stage"] for r in winners],
                    "traceMatches": bool(
                        maximum == get("plain")[k, i] == get("located")[k, i]
                        and reference[i].tobytes() == get("result")[k, i].tobytes()
                    ),
                }
            a, b = item["chunks"]["2"]["first"], item["chunks"]["1"]["first"]
            item.update(
                firstAtZero=a["stage"] == 0 and a["op"] != "inherited",
                bytesSaved=a["peak"] - b["peak"],
                verified=all(x["traceMatches"] for x in item["chunks"].values())
                and item["signMismatches"] == 0
                and item["maxScaledError"] <= tol,
            )
            records.append(item)
        summaries[kind] = records
    all_rows = [r for entries in summaries.values() for r in entries]
    valid = all(r["verified"] for r in all_rows)
    return {
        "syntheticOnly": True,
        "verified": valid,
        "allFirstAtZero": valid and all(r["firstAtZero"] for r in all_rows),
        "allSmaller": valid and all(r["bytesSaved"] > 0 for r in all_rows),
        "records": summaries,
    }


def report(folder, seal):
    path = folder / "peak.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **metadata(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected synthetic recording")
    return {"seal": seal, **describe(raw)}


if __name__ == "__main__":
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]))
    elif len(sys.argv) == 3:
        print(
            json.dumps(
                report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
            )
        )
    else:
        raise ValueError("Supply a folder and optional seal")
