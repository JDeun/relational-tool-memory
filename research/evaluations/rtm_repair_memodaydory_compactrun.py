"""Physical CPU prefill comparison on the same paired text. No target join."""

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
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_pair import ARMS as ALL_ARMS
from rtm_repair_memodaydory_pair import FIT, pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_read import params, run

REG = "8889c333f3479544bf4ee06ae33922ecc3f2845a"
INPUT = "aaaf493035fa6040ff17e16b4d44da9edcb38dc0eb014781d6caa27bc0f3331a"
ARMS = ALL_ARMS[:4]
EXPECTED = {
    "registration": REG,
    "inputs": INPUT,
    "fit": FIT,
    "checkpoint": REV,
    "arms": list(ARMS),
    "implementations": ["standard", "compact"],
    "threads": 6,
    "backend": "cpu",
    "loops": 1,
    "seed": 976201,
    "chunk": 2,
}


def schedule():
    rng = np.random.default_rng(976201)
    return np.stack([rng.permutation(8) for _ in range(8)])


def common(tok, marks):
    # Separate reference count only. Neither implementation gets these offsets.
    lengths = marks[:, :, 0].numpy() + 1
    arr = tok.numpy()
    shared = np.zeros((len(arr), 4), np.int64)
    for (b, j), _ in np.ndenumerate(shared):
        stop = min(lengths[b, 2 * j : 2 * j + 2]) - 1
        for i in range(stop):
            if arr[b, 2 * j, i] != arr[b, 2 * j + 1, i]:
                break
            shared[b, j] += 1
    return lengths, shared


def measure(net, tok, loc, arm, weights, out):
    torch.set_num_threads(6)
    compact = isinstance(net, Compact)
    start = rss()
    tick = perf_counter_ns()
    ids = net.prepare(tok, loc) if compact else tok
    score = run(net, ids, loc, 1, arm, weights)
    ns = perf_counter_ns() - tick
    peak = max(start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if compact:
        counts = [net.n_full, net.n_trimmed, net.n_valid, net.n_unique]
    else:
        total = tok.numel()
        counts = [total, total, int((loc[:, 0] + 1).sum()), total]
    np.savez(
        out,
        scores=score.numpy().reshape(4, 2),
        ns=ns,
        peak=peak,
        baseline=start,
        counts=np.asarray(counts, dtype=np.int64),
    )


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    src = dest.parent / "paired.npz"
    fit = dest.parent / "fit.npz"
    if io.sha(src) != INPUT or io.sha(fit) != FIT:
        raise ValueError("Changed inputs")
    with np.load(src) as f:
        tokens, marks = pack(path, f["text"])
    with np.load(fit) as f:
        weights = [params(f, name, 0, "cpu") for name in ARMS]
    lengths, shared = common(tokens, marks)
    print("CPU-only", tokens.shape, INPUT, flush=True)
    base = Dory.load(path, device="cpu")
    # Both implementations use exactly the same resident model, without a second copy.
    models = (base, Compact(base.c, base.w, chunk=2))
    ctx = mp.get_context("fork")

    def launch(b, comb, file):
        if file.exists():
            raise FileExistsError(file)
        impl, j = divmod(int(comb), 4)
        child = ctx.Process(
            target=measure,
            args=(models[impl], tokens[b], marks[b], ARMS[j], weights[j], file),
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Stopped at {b}, {comb} with status {child.exitcode}")

    for i in range(2):
        launch(0, 4 * i, dest / f"warm-{i}.npz")
    order = schedule()
    data = {k: np.empty((2, 4, 8), np.int64) for k in ("ns", "peak", "baseline")}
    data["counts"] = np.empty((2, 4, 8, 4), np.int64)
    data["scores"] = np.empty((2, 4, 8, 4, 2), np.float32)
    for b, choices in enumerate(order):
        for comb in choices:
            file = dest / f"batch-{b}-{comb}.npz"
            launch(b, comb, file)
            impl, j = divmod(int(comb), 4)
            with np.load(file) as capture:
                for name, target in data.items():
                    target[impl, j, b] = capture[name]
            print(
                b,
                EXPECTED["implementations"][impl],
                ARMS[j],
                round(data["ns"][impl, j, b] / 1e9, 4),
                flush=True,
            )
    if not np.isfinite(data["scores"]).all():
        raise ValueError("Nonfinite output")
    io.save(
        dest / "compact.json",
        {
            **EXPECTED,
            "torch": str(torch.__version__),
            "layout": "Implementation, arm, batch. Raw ns and resident bytes. Counts full, trimmed, valid, projected. No answers.",
        },
        {
            **data,
            "order": order,
            "width": np.array(tokens.shape[-1]),
            "lengths": lengths,
            "shared": shared,
            "ids": tokens.numpy(),
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
