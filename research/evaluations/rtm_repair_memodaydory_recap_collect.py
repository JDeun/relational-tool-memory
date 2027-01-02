"""Read seven passive endpoints and the final margin from training histories only."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_probe_pass import prepare
from rtm_repair_memodaydory_site_model import Sites

QUESTIONS = "46d29c7fec8baba7b861c245d910c3a77c42f62d15ab3825201bb16b6396d82b"
REG = "b8b39fafc77982790c75f97b7dfe95cef166c2f1"
LAYERS = (16, 20, 22, 25, 27, 31, 42)


def expected():
    return {
        "registration": REG,
        "questions": QUESTIONS,
        "checkpoint": core.REV,
        "trainingOnly": True,
        "panels": 2,
        "layers": list(LAYERS),
        "backend": "cpu",
        "runtime": "PackedLast",
        "threads": 6,
        "dtype": "float32",
        "chunk": 2,
        "loops": 1,
        "margin": "Yes minus No",
    }


def text_only(path):
    if io.sha(path) != QUESTIONS:
        raise ValueError("Changed training inputs")
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["text"]:
            raise ValueError("Only training text is permitted")
        t = f["text"]
    if (
        t.shape != (2, 32, 3)
        or t.dtype.kind != "U"
        or not all(x.strip() for x in t.flat)
    ):
        raise ValueError("Expected two panels of 32 text triples")
    return t


@torch.no_grad()
def capture(net, ids, loc, width=3072):
    margin, trace = net.sites(ids, loc, LAYERS)
    data = {
        "states": torch.stack([trace[j] for j in LAYERS]).numpy(),
        "margin": margin.numpy(),
        "lengths": loc[:, 0].numpy() + 1,
    }
    for key, shape, dtype in (
        ("states", (len(LAYERS), 8, width), np.float32),
        ("margin", (8,), np.float32),
        ("lengths", (8,), np.int64),
    ):
        v = data[key]
        if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
            raise ValueError("Invalid capture: " + key)
    if (data["lengths"] <= 0).any() or (data["lengths"] > ids.shape[1]).any():
        raise ValueError("Invalid prompt lengths")
    return data


def collect(path, dest, preflight=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and empty output required")
    torch.set_num_threads(1)
    panels = [prepare(path, t) for t in text_only(dest.parent / "questions.npz")]
    if any(len(p) != 8 for p in panels):
        raise ValueError("Expected eight physical batches per training panel")
    print("physical inputs verified", core.REV, flush=True)
    if preflight:
        return
    net = Sites.load(path, chunk=2)
    torch.set_num_threads(6)
    rows = []
    for i, panel in enumerate(panels):
        for b, (ids, loc) in enumerate(panel):
            rows.append(capture(net, ids, loc))
            print("completed batch", i, b, flush=True)
    io.save(
        dest / "recap.json",
        {**expected(), "torch": str(torch.__version__)},
        {
            k: np.stack([r[k] for r in rows]).reshape(2, 8, *v.shape)
            for k, v in rows[0].items()
        },
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and empty output, optionally --preflight")
    collect(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
