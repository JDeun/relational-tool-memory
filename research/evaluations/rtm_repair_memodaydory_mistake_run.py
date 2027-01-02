"""One-loop CPU benchmark. No training labels or evaluation keys are read."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_compact import Compact
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_pair import apply as standard
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_read import run

REG = "db514a2a152e19db47778d2baf1ddfccb2740a78"
TRAIN = "ad51a417e418c3f5a6b5703cb92165a0a780d1b868ca0c6e004a2c33481b5461"
QUESTIONS = "23d5a2bcd8319db4d87a595e1f50d1d8058771c0e463d6dae245215571ae13b9"
GROUPS = ("prior", "ridge", "margin")
KINDS = ("directX", "directZ", "rtm", "strongX")
ARMS = ("base", *(g + "_" + k for g in GROUPS for k in KINDS), "margin_noRelation")


def expected(digest):
    return {
        "registration": REG,
        "checkpoint": REV,
        "questions": QUESTIONS,
        "weights": digest,
        "arms": list(ARMS),
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "order_seed": 976903,
    }


def schedule():
    rng = np.random.default_rng(976903)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def parameters(arrays):
    params = {"base": None}
    for group in GROUPS:
        for kind in KINDS[:3]:
            key = group + "_" + kind
            w, v = (torch.from_numpy(arrays[key + j]) for j in ("W", "V"))
            rank = 4 if kind == "rtm" else 1
            if (
                w.shape != (6145, rank)
                or v.shape != (rank, 3072 if rank == 4 else 1)
                or any(
                    t.dtype != torch.float32 or not torch.isfinite(t).all()
                    for t in (w, v)
                )
            ):
                raise ValueError("Bad fitted parameters")
            params[key] = (w, v)
        params[group + "_strongX"] = params[group + "_directX"]
    params["margin_noRelation"] = params["margin_rtm"]
    if len(arrays) != 18:
        raise ValueError("Only frozen weights are permitted")
    return params


@torch.no_grad()
def apply(net, tok, marks, name, w):
    if name not in ARMS:
        raise ValueError("Unknown path")
    ids = net.prepare(tok, marks)
    tag = name.split("_")[-1]
    if tag == "noRelation":
        return run(net, ids, marks, 1, tag, w)
    return standard(net, ids, marks, tag, w)


def measure(net, tok, loc, name, params, file):
    torch.set_num_threads(6)
    base = rss()
    start = perf_counter_ns()
    scores = apply(net, tok, loc, name, params)
    ns = perf_counter_ns() - start
    peak = max(base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    with file.open("xb") as f:
        np.savez(
            f, scores=scores.numpy().reshape(4, 2), ns=ns, peak=peak, baseline=base
        )


def main(path, dest, digest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise ValueError("Require a fresh CPU-only run")
    torch.set_num_threads(1)
    q, w = dest.parent / "questions.npz", dest.parent / "weights.npz"
    if io.sha(q) != QUESTIONS or io.sha(w) != digest:
        raise ValueError("Changed inference inputs")
    with np.load(q) as f:
        if f.files != ["text"] or f["text"].shape != (32, 3):
            raise ValueError("Require only displayed text")
        tok, loc = pack(path, f["text"])
    with np.load(w) as f:
        params = parameters(f)
    net = Compact.load(path, chunk=2)
    print("CPU 1 loop", tok.shape, QUESTIONS, digest, flush=True)
    ctx = mp.get_context("fork")

    def launch(b, j, output):
        name = ARMS[j]
        child = ctx.Process(
            target=measure, args=(net, tok[b], loc[b], name, params[name], output)
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed batch {b} {name}")

    launch(0, 0, dest / "warm.npz")
    order = schedule()
    arrays = {
        key: np.empty((len(ARMS), 8), np.int64) for key in ("ns", "peak", "baseline")
    }
    arrays["scores"] = np.empty((len(ARMS), 8, 4, 2), np.float32)
    for b, perm in enumerate(order):
        for j in perm.tolist():
            file = dest / f"batch-{b}-{j}.npz"
            launch(b, j, file)
            with np.load(file) as record:
                for key, dst in arrays.items():
                    dst[j, b] = record[key]
            print(b, ARMS[j], round(arrays["ns"][j, b] / 1e9, 4), flush=True)
    if not np.isfinite(arrays["scores"]).all():
        raise ValueError("Nonfinite output")
    io.save(
        dest / "mistake.json",
        {**expected(digest), "torch": str(torch.__version__)},
        {**arrays, "order": order, "lengths": loc[:, :, 0].numpy() + 1},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
