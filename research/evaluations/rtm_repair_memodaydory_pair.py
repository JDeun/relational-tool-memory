"""Paired source-difference enhancement. Keep the common component unchanged."""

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
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_read import params, run

REG = "179bbbb33a5687e5c906c0c54970b9df3cf00e5f"
ARMS = ("base", "directX", "directZ", "rtm", "strongX", "strongZ", "strongRTM")
SOURCE = ("base", "directX", "directZ", "rtm", "directX", "directZ", "rtm")
FIT = "f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85"


def design():
    rng = np.random.default_rng(976001)
    constant = rng.permutation(np.repeat([0, 1], 4))
    flip = rng.integers(2, size=(8, 2))
    layout = rng.permutation(32).reshape(8, 4)
    return constant, flip, layout


def schedule():
    rng = np.random.default_rng(976002)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def prepare(path):
    from rtm_repair_memodaydory_relay import ALTERNATES, ROWS

    fixed, flip, layout = design()
    items = []
    for number in layout.ravel():
        j, mode, lang = int(number // 4), int(number // 2 % 2), int(number % 2)
        q, *pair = ROWS[j][lang]
        if mode:
            pair = [pair[fixed[j]], ALTERNATES[j][lang][fixed[j]]]
        if flip[j, mode]:
            pair.reverse()
        items.append([q, *pair])
    # Nothing but the two displayed reports and the question enters inference.
    np.savez(path, text=np.asarray(items))


def pack(path, text):
    if text.shape != (32, 3):
        raise ValueError("Expected 32 pairs")
    rows = text[:, [0, 0, 1, 2]].reshape(16, 2, 4)
    ids, marks = c.pack(path, rows, np.tile([[[0, 1]]], (64, 1, 1)))
    idx = np.arange(128).reshape(16, 2, 2, 2)[:, 0].reshape(8, 8)
    return torch.from_numpy(ids[idx]), torch.from_numpy(marks[idx])


def enhance(feat):
    if feat.ndim != 2 or len(feat) % 2:
        raise ValueError("Need adjacent A/B pairs")
    pairs = feat.reshape(-1, 2, feat.shape[1])
    return (pairs + 0.5 * (pairs - pairs.flip(1))).reshape_as(feat)


@torch.no_grad()
def apply(net, tok, pos, arm, w):
    if arm in ARMS[:4]:
        return run(net, tok, pos, 1, arm, w)
    where = c.positions(pos)
    x = net.encode(tok)
    state = x
    if arm == "strongRTM":
        feat = enhance(c.features(x, where))
        state = c.shifted(x, where, c.writer(x, where, feat, w))
    elif arm not in ("strongX", "strongZ"):
        raise ValueError(arm)
    z = net.finish(x, 1, state)
    scores = c.margin(net, z, where)
    if arm != "strongRTM":
        feat = enhance(c.features(x if arm == "strongX" else z, where))
        scores = scores + (feat @ w[0]).squeeze(-1)
    return scores


def measure(net, tok, pos, arm, w, file):
    torch.set_num_threads(6)
    base = rss()
    tick = perf_counter_ns()
    scores = apply(net, tok, pos, arm, w)
    elapsed = perf_counter_ns() - tick
    peak = max(base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    np.savez(
        file, scores=scores.numpy().reshape(4, 2), ns=elapsed, peak=peak, baseline=base
    )


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    src = dest.parent / "paired.npz"
    with np.load(src) as f:
        tok, marks = pack(path, f["text"])
    fit = dest.parent / "fit.npz"
    if m.io.sha(fit) != FIT:
        raise ValueError("Expected frozen pilot")
    with np.load(fit) as f:
        weights = [params(f, name, 0, "cpu") for name in SOURCE]
    print("CPU-only", tok.shape, m.io.sha(src), flush=True)
    net = Dory.load(path, device="cpu")
    ctx = mp.get_context("fork")

    def launch(b, j, file):
        if file.exists():
            raise FileExistsError(file)
        proc = ctx.Process(
            target=measure, args=(net, tok[b], marks[b], ARMS[j], weights[j], file)
        )
        proc.start()
        proc.join()
        if proc.exitcode:
            raise RuntimeError("Measurement failed")

    launch(0, 0, dest / "warm.npz")
    order = schedule()
    arrays = {
        field: np.empty((len(ARMS), 8), np.int64)
        for field in ("ns", "peak", "baseline")
    }
    arrays["scores"] = np.empty((len(ARMS), 8, 4, 2), np.float32)
    for b, perm in enumerate(order):
        for j in perm:
            f = dest / f"batch-{b}-{j}.npz"
            launch(b, int(j), f)
            with np.load(f) as record:
                for field, t in arrays.items():
                    t[j, b] = record[field]
            print(b, ARMS[j], round(arrays["ns"][j, b] / 1e9, 3), flush=True)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite capture")
    m.io.save(
        dest / "pair.json",
        {
            "registration": REG,
            "fit": FIT,
            "checkpoint": c.REV,
            "inputs": m.io.sha(src),
            "arms": ARMS,
            "torch": str(torch.__version__),
            "seeds": [976001, 976002],
            "backend": "cpu",
            "threads": 6,
            "loops": 1,
        },
        {**arrays, "order": order, "lengths": marks[:, :, 0].numpy() + 1},
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
