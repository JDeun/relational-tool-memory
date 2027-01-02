"""Selective second passes. CPU only, implicit answers never enter the predictor."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_core as c
import rtm_repair_memodaydory_data as m
import torch
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_pilot import rss, work
from rtm_repair_memodaydory_read import params, run

REG = "85298fa84b5c0afb8a62c3dc7ab66631e11b5a97"
ARMS = ("base", "directX", "directZ", "rtm")
ROOT = m.io.ROOT / "rtm-dory2-cpu-dev-9790f9049"


def draws():
    rng = np.random.default_rng(975801)
    flip = rng.integers(2, size=8)
    # Each situation visits all four language/source combinations once.
    slot = np.array([rng.permutation(4) for _ in range(8)])
    layout = np.stack([4 * np.arange(8) + column for column in slot.T])
    for row in layout:
        rng.shuffle(row)
    order = np.stack([rng.permutation(8) for _ in range(4)])
    return flip, layout, order


def prepare(path):
    from rtm_repair_memodaydory_conflicts import ROWS

    flip, layout, order = draws()
    rows = np.asarray(ROWS)
    if rows.shape != (8, 2, 3):
        raise ValueError("Unexpected conflict bank")
    text = []
    for i, context in enumerate(rows):
        text.append([[q, q, *((b, a) if flip[i] else (a, b))] for q, a, b in context])
    np.savez(path, rows=np.array(text), layout=layout, order=order)


def uncertain(score):
    return int(score.abs().argmin())


def measure(net, x, loc, tag, weights, loops, file):
    torch.set_num_threads(6)
    base = rss()
    tick = perf_counter_ns()
    scores = run(net, x, loc, loops, tag, weights[loops - 1])
    primary = perf_counter_ns() - tick
    peak = max(base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {}
    if loops == 1:
        tick = perf_counter_ns()
        i = uncertain(scores)
        repeat = run(net, x[i : i + 1], loc[i : i + 1], 2, tag, weights[1])
        duration = perf_counter_ns() - tick
        extra = {
            "pick": i,
            "repeat": repeat.item(),
            "extra": duration,
            "joint": max(
                peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            ),
        }
    np.savez(file, scores=scores.numpy(), ns=primary, peak=peak, baseline=base, **extra)


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Requires CPU isolation")
    torch.set_num_threads(1)
    src = dest.parent / "conflicts.npz"
    with np.load(src) as f:
        ids, loc = c.pack(path, f["rows"], np.tile([[[0, 1]]], (32, 1, 1)))
        layout, order = f["layout"], f["order"]
    idx = np.arange(64).reshape(8, 2, 2, 2)[:, 0].ravel()[layout]
    tok, pos = [torch.from_numpy(x[idx]) for x in (ids, loc)]
    file = dest.parent / "fit.npz"
    with np.load(file) as f:
        weights = {arm: [params(f, arm, k, "cpu") for k in (0, 1)] for arm in ARMS}
    print("CPU-only", tok.shape, flush=True)
    net = Dory.load(path, device="cpu")
    ctx = mp.get_context("fork")

    def launch(fn, *args):
        proc = ctx.Process(target=fn, args=args)
        proc.start()
        proc.join()
        if proc.exitcode:
            raise RuntimeError("Measurement failed")

    launch(work, net, tok[0], pos[0], "base", None, 1, dest / "warm.npz")
    results = {
        name: np.empty((2, 4, 4), np.int64) for name in ("ns", "peak", "baseline")
    }
    results.update(
        {name: np.empty((4, 4), np.int64) for name in ("extra", "pick", "joint")}
    )
    results.update(
        repeat=np.empty((4, 4), np.float32), scores=np.empty((2, 4, 4, 8), np.float32)
    )
    for batch, steps in enumerate(order):
        for j in steps:
            i, a = divmod(int(j), 4)
            tag = ARMS[a]
            output = dest / f"batch-{batch}-{j}.npz"
            launch(
                measure, net, tok[batch], pos[batch], tag, weights[tag], i + 1, output
            )
            with np.load(output) as record:
                for key, v in record.items():
                    slot = (a, batch) if results[key].ndim == 2 else (i, a, batch)
                    results[key][slot] = v
                print(
                    batch, tag, i + 1, round(record["ns"].item() / 1e9, 3), flush=True
                )
    assert all(np.isfinite(t).all() for t in results.values())
    m.io.save(
        dest / "adaptive.json",
        {
            "registration": REG,
            "fit": m.io.sha(file),
            "checkpoint": c.REV,
            "inputs": m.io.sha(src),
            "arms": ARMS,
            "torch": str(torch.__version__),
            "seed": 975801,
            "backend": "cpu",
            "threads": 6,
        },
        {
            **results,
            "layout": layout,
            "order": order,
            "lengths": pos[:, :, 0].numpy() + 1,
        },
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
