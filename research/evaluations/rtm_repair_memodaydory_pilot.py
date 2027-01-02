"""GB10 CPU-only development split. No SQL or held-out GPU test data."""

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
from rtm_repair_memodaydory_fit import fit
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_read import params, run
from rtm_repair_memodaydory_train import gradients

REG = "9790f9049262abd0c966ecebfde12d8587b32c45"


def picks():
    return np.array(
        [(4 * j + 2 * (j % 2) + j // 2 % 2) * 8 + i for j in range(8) for i in range(4)]
    )


def prepare(path):
    d = m.read(9749)
    np.savez(path, rows=d["train"], index=d["train_index"], y=d["y"][picks()[:16]])


def rss():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
        "SC_PAGE_SIZE"
    )


def work(net, tokens, loc, tag, values, loops, dest):
    torch.set_num_threads(6)
    start = rss()
    t = perf_counter_ns()
    if tag == "train":
        out = gradients(net, tokens, loc, loops)
    else:
        out = [run(net, tokens, loc, loops, tag, values).numpy()]
    elapsed = perf_counter_ns() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    np.savez(dest, *out, ns=elapsed, peak=max(peak, start), baseline=start)


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    with np.load(dest.parent / "pilot.npz") as f:
        ids, loc = c.pack(path, f["rows"], f["index"])
        y = f["y"]
    tok, mark = [torch.from_numpy(t[picks()]) for t in (ids, loc)]
    print("loading", tok.shape, flush=True)
    net = Dory.load(path, device="cpu")
    ctx = mp.get_context("fork")
    counter = 0

    def child(tag, i, j, n, weights=None):
        nonlocal counter
        counter += 1
        file = dest / f"part-{counter}.npz"
        proc = ctx.Process(
            target=work,
            args=(net, tok[j : j + n], mark[j : j + n], tag, weights, i + 1, file),
        )
        proc.start()
        proc.join()
        if proc.exitcode:
            raise RuntimeError(f"Child failed {proc.exitcode}")
        with np.load(file) as f:
            res = dict(f)
        print(counter, tag, i + 1, round(res["ns"].item() / 1e9, 3), flush=True)
        return res

    byloop = []
    for i in range(2):
        parts = [child("train", i, j, 4) for j in range(0, 16, 4)]
        byloop.append(
            [np.concatenate([r[f"arr_{a}"] for r in parts]) for a in range(5)]
        )
    raw = {
        name: np.stack(v)
        for name, v in zip(
            ("x", "z", "pre", "late", "base"), zip(*byloop, strict=True), strict=True
        )
    }
    fits = fit(raw, y)
    np.savez_compressed(dest / "fit.npz", **raw, **fits)
    child("base", 0, 0, 8)
    rng = np.random.default_rng(975301)
    order = np.stack([rng.permutation(5) for _ in range(4)]).reshape(2, 2, 5)
    times = {key: np.empty((2, 5, 2), np.int64) for key in ("ns", "peak", "baseline")}
    pred = np.empty((2, 5, 2, 8), np.float32)
    for i, b in np.ndindex(2, 2):
        for arm in order[i, b]:
            tag = m.TIMED[arm]
            result = child(tag, i, 16 + 8 * b, 8, params(fits, tag, i, "cpu"))
            pred[i, arm, b] = result["arr_0"]
            for key, t in times.items():
                t[i, arm, b] = result[key]
    assert np.isfinite(pred).all()
    m.io.save(
        dest / "pilot.json",
        {
            "registration": REG,
            "checkpoint": c.REV,
            "torch": str(torch.__version__),
            "inputs": m.io.sha(dest.parent / "pilot.npz"),
            "fit": m.io.sha(dest / "fit.npz"),
            "arms": m.TIMED,
            "threads": 6,
            "backend": "cpu",
            "order_seed": 975301,
        },
        {"pred": pred, "order": order, **times},
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
