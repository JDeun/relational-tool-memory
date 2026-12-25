"""Label-free physical Dory 0-1 prefix measurements, with or without frozen shifts."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_run as train
import torch
from rtm_repair_memodaydory_sprout_model import Sprout, pool

REG = "1f651c1db3c7a44719af4d2ebf4aa6c6030cdf28"
ARMS = ("base", "write", "reverse", "erase", "reapply")


def expected(parent):
    return {
        "registration": REG,
        "questions": train.TRAIN,
        "checkpoint": train.bridge.core.REV,
        "stage": "features" if parent is None else "response",
        "parent": parent,
        "panel": "training A",
        "backend": "cpu",
        "dtype": "float32",
        "layers": [0, 1],
        "threads": 6,
        "chunk": 2,
        "arms": [] if parent is None else list(ARMS),
    }


def _same(a, b):
    return a.numpy().tobytes() == b.numpy().tobytes() and a.shape == b.shape


def _digest(h):
    return np.frombuffer(hashlib.sha256(h.numpy().tobytes()).digest(), np.uint8).copy()


def _pairs(net, ids, loc, delta):
    pieces = []
    for pos in range(0, 8, 2):
        sl = slice(pos, pos + 2)
        pieces.append(net.front(ids[sl], loc[sl], None if delta is None else delta[sl]))
    return [torch.cat(x) for x in zip(*pieces, strict=True)]


@torch.no_grad()
def measure(net, ids, loc, delta=None):
    if len(ids) != 8:
        raise ValueError("Four pairs required")
    if delta is None:
        table = net.w["model.embed_tokens.weight"]
        a, b = pool(table, ids, loc)
        before, h0, h1 = net.front(ids, loc)
        pre, p0, p1 = _pairs(net, ids, loc, None)
        if not _same(pre, before):
            raise ArithmeticError("Endpoint embedding changed")
        return {
            "preHash": _digest(before),
            "norm": torch.linalg.vector_norm(before.double(), dim=1).numpy(),
            "record": a.numpy(),
            "question": b.numpy(),
            "h0": h0.numpy(),
            "h1": h1.numpy(),
            "pair0": p0.numpy(),
            "pair1": p1.numpy(),
        }

    if (
        delta.dtype != torch.float32
        or delta.shape != (8, net.w["model.embed_tokens.weight"].shape[1])
        or not torch.isfinite(delta).all()
    ):
        raise ValueError("Expected frozen FP32 displacement")
    rows = []
    for arm in ARMS:
        d = delta.clone()
        if arm == "base":
            d = None
        elif arm == "reverse":
            d.neg_()
        elif arm in ("erase", "reapply"):
            d.zero_()
            if arm == "reapply":
                d.copy_(delta)
        pre, h0, h1 = _pairs(net, ids, loc, d)
        actual = torch.zeros_like(delta) if d is None else d
        moved = torch.where(actual != 0, pre + actual, pre)
        rows.append(
            {
                "preHash": _digest(pre),
                "movedHash": _digest(moved),
                "deltaHash": _digest(actual),
                "h0": h0.numpy(),
                "h1": h1.numpy(),
            }
        )
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def shifts(path, digest):
    if digest is None:
        if path.exists():
            raise ValueError("No shifts allowed during feature collection")
        return None
    if io.sha(path) != digest:
        raise ValueError("Unexpected displacement archive")
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["delta"]:
            raise ValueError("Only frozen displacements can be sent")
        x = f["delta"]
    if x.shape != (8, 8, 3072) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Unexpected FP32 displacement layout")
    return torch.from_numpy(x)


def collect(checkpoint, dest, parent=None):
    tokenizer, tok, marks, spans, records, meta = train.inputs(
        checkpoint, dest, train.TRAIN
    )
    d = shifts(dest.parent / "delta.npz", parent)
    net = Sprout.load(checkpoint, chunk=2)
    torch.set_num_threads(6)
    rows = []
    for i in range(8):
        ids, loc, raw = train.compact(tokenizer, tok[i], marks[i], spans[i], records[i])
        row = measure(net, ids, loc, None if d is None else d[i])
        row.update(lengths=raw[:, 0].numpy() + 1, briefLengths=loc[:, 0].numpy() + 1)
        if not np.array_equal(
            row["lengths"], meta["lengths"][1, i]
        ) or not np.array_equal(row["briefLengths"], meta["briefLengths"][i]):
            raise ValueError("Changed token budget")
        rows.append(row)
        print("completed batch", i, flush=True)
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ArithmeticError("Nonfinite data")
    info = expected(parent)
    io.save(
        dest / (info["stage"] + ".json"),
        {**info, "torch": str(torch.__version__)},
        data,
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise ValueError(
            "Supply checkpoint, empty destination and optional shift digest"
        )
    collect(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
