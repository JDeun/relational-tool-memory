"""CPU-only paired 4B inference using locked training parameters and question text."""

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
from rtm_repair_memodaydory_pair import FIT, pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_twostate_apply import ARMS, apply

EXPECTED = {
    "registration": "298d86319065f31837b5f3eadc23e4e3c592baa4",
    "questions": "a191b5b7e5dcd5d782df8bcf9048f9d019fb4575c1232ba39f9e8cd4be4d9f83",
    "weights": "3e0dd2347dc4b6ad95c54501524f6ecc883c08fac5309c4b037f9fbc647b4fb4",
    "training": FIT,
    "checkpoint": REV,
    "arms": list(ARMS),
    "backend": "cpu",
    "threads": 6,
    "loops": 1,
    "chunk": 2,
    "order_seed": 976602,
}


def schedule():
    rng = np.random.default_rng(EXPECTED["order_seed"])
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def weights(arrays):
    # Enhancements and explicit ablations reuse the identical learned map.
    values = {"base": None}
    reuse = {"strongX": "directX", "pairStrongX": "pairX", "pairNoRelation": "pairRTM"}
    for name in ARMS[1:]:
        if name in reuse:
            values[name] = values[reuse[name]]
            continue
        w, v, mu = (torch.from_numpy(arrays[name + tag]) for tag in ("W", "V", "Mu"))
        if any(
            a.dtype != torch.float32 or not torch.isfinite(a).all() for a in (w, v, mu)
        ):
            raise ValueError("Expected finite FP32 parameters")
        d = len(mu)
        rank = 4 if name in ("rtm", "rowRTM", "pairRTM") else 1
        if (
            w.shape != (2 * d + 1, rank)
            or v.shape != (rank, d if rank == 4 else 1)
            or mu.shape != (d,)
        ):
            raise ValueError("Unexpected parameter dimensions")
        values[name] = (w, v, mu)
    return values


def inputs(folder):
    for key in ("questions", "weights"):
        if io.sha(folder / (key + ".npz")) != EXPECTED[key]:
            raise ValueError("Changed input: " + key)
    with np.load(folder / "questions.npz") as q:
        if q.files != ["text"] or q["text"].shape != (32, 3):
            raise ValueError("Worker requires only displayed text")
        text = q["text"]
    with np.load(folder / "weights.npz") as w:
        params = weights(w)
    return text, params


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


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise ValueError("Require a fresh CPU-only run")
    torch.set_num_threads(1)
    text, params = inputs(dest.parent)
    tok, loc = pack(path, text)
    net = Compact.load(path, chunk=2)
    print(
        "CPU 1 loop", tok.shape, EXPECTED["questions"], EXPECTED["weights"], flush=True
    )
    ctx = mp.get_context("fork")

    def run(b, j, output):
        name = ARMS[j]
        child = ctx.Process(
            target=measure, args=(net, tok[b], loc[b], name, params[name], output)
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed batch {b} {name}")

    run(0, 0, dest / "warm.npz")
    order = schedule()
    arrays = {
        key: np.empty((len(ARMS), 8), np.int64) for key in ("ns", "peak", "baseline")
    }
    arrays["scores"] = np.empty((len(ARMS), 8, 4, 2), np.float32)
    for b, perm in enumerate(order):
        for j in perm.tolist():
            file = dest / f"batch-{b}-{j}.npz"
            run(b, j, file)
            with np.load(file) as record:
                for key, dst in arrays.items():
                    dst[j, b] = record[key]
            print(b, ARMS[j], round(arrays["ns"][j, b] / 1e9, 4), flush=True)
    if not np.isfinite(arrays["scores"]).all():
        raise ValueError("Nonfinite model response")
    io.save(
        dest / "twostate.json",
        {**EXPECTED, "torch": str(torch.__version__)},
        {**arrays, "order": order, "lengths": loc[:, :, 0].numpy() + 1},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
