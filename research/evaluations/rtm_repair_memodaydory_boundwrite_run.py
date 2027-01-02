"""One-loop CPU benchmark. No training labels or evaluation keys are read."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_compact import Compact
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_pair import enhance, pack
from rtm_repair_memodaydory_pilot import rss

REG = "f154c418f8c18a7ec60c15b5c8c1c90873769255"
QUESTIONS = "47b5933bcd709e731dae395b53c30e910b7f0ec0958d2b08e9dccab492b6c410"
GROUPS = ("prior", "priorDrop", "bounded", "boundedDrop")
KINDS = ("directX", "directZ", "rtm")
ARMS = (
    "base",
    *(g + "_" + k for g in GROUPS for k in KINDS),
    "meanDirection",
    "otherDirection",
    "strongDropX",
    "strongDropZ",
)
DIRECT = (1, 2, 4, 5, 7, 8, 10, 11, 15, 16)
SOURCE = (*range(13), 12, 12, 4, 5)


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
        "order_seed": 977102,
    }


def schedule():
    rng = np.random.default_rng(977102)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def parameters(arrays):
    required = {"sigma", *(f"{p}{i}" for i in range(1, 13) for p in "wv")}
    if set(arrays) != required:
        raise ValueError("Unexpected frozen keys")
    sigma = torch.from_numpy(arrays["sigma"])
    if (
        sigma.shape != (1,)
        or sigma.dtype != torch.float32
        or not torch.isfinite(sigma).all()
        or sigma.item() <= 0
    ):
        raise ValueError("Invalid training scale")
    params = {"base": None}
    for j in range(1, 13):
        w, v = (torch.from_numpy(arrays[f"{p}{j}"]) for p in "wv")
        width = 3073 if j in (4, 5, 6, 10, 11, 12) else 6145
        rank = 4 if j % 3 == 0 else 1
        if (
            w.shape != (width, rank)
            or v.shape != (rank, 3072 if rank == 4 else 1)
            or any(
                t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (w, v)
            )
        ):
            raise ValueError("Invalid frozen map")
        params[ARMS[j]] = (w, v, sigma)
    for j in range(13, len(ARMS)):
        params[ARMS[j]] = params[ARMS[SOURCE[j]]]
    return params


def steer(delta, index):
    """Rotate a write without changing how far it moves the answer state."""
    if index not in (13, 14) or delta.ndim != 2 or not len(delta) or len(delta) % 2:
        raise ValueError("Expected a direction control with complete source pairs")
    pairs = delta.reshape(-1, 2, delta.shape[1])
    new = pairs.flip(1) if index == 14 else pairs.mean(1, keepdim=True).expand_as(pairs)
    direction = new.reshape_as(delta)
    size = delta.norm(dim=1, keepdim=True)
    target = direction.norm(dim=1, keepdim=True)
    if ((target == 0) & (size != 0)).any():
        raise ValueError("Undefined alternate direction")
    return direction * (size / torch.where(target > 0, target, torch.ones_like(target)))


def features(state, pos, j):
    if j in (4, 5, 6, 10, 11, 12):
        unit = torch.nn.functional.normalize(state[pos[:2]], dim=-1)
        return torch.cat([unit, torch.ones_like(unit[:, :1])], 1)
    return core.features(state, pos)


@torch.no_grad()
def apply(net, tok, marks, name, w):
    index = ARMS.index(name)
    j = SOURCE[index]
    ids = net.prepare(tok, marks)
    pos = core.positions(marks)
    x = net.encode(ids)
    state = x
    diagnostic = None
    if j in (3, 6, 9, 12):
        step = core.writer(x, pos, features(x, pos, j), w[:2])
        if index in (13, 14):
            moved = steer(step, index)
            diagnostic = (step, moved)
            step = moved
        state = core.shifted(x, pos, step)
    z = net.finish(x, 1, state)
    scores = core.margin(net, z, pos)
    if index in DIRECT:
        f = features(x if j % 3 == 1 else z, pos, j)
        if index in (15, 16):
            f = enhance(f)
        change = (f @ w[0]).squeeze(-1)
        if j >= 7:
            limit = 0.05 * w[2] * x[pos[:2]].norm(dim=-1)
            change = change.clamp(-limit, limit)
        scores = scores + change
    return scores, diagnostic


def alignment(original, moved):
    orig, used = original.double(), moved.double()
    a, b = orig.norm(dim=-1), used.norm(dim=-1)
    prod = a * b
    cosine = (orig * used).sum(-1) / torch.where(prod > 0, prod, torch.ones_like(prod))
    cosine = torch.where((a == 0) & (b == 0), torch.ones_like(prod), cosine)
    err = (a - b).abs()
    if (
        not torch.isfinite(cosine).all()
        or not torch.isfinite(err).all()
        or err.max() > 1e-5
    ):
        raise ValueError("Unmatched write norm")
    return {"cosine": cosine.numpy(), "normError": err.numpy()}


def measure(net, tok, loc, name, params, file):
    torch.set_num_threads(6)
    base = rss()
    start = perf_counter_ns()
    scores, diagnostic = apply(net, tok, loc, name, params)
    ns = perf_counter_ns() - start
    peak = max(base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {} if diagnostic is None else alignment(*diagnostic)
    with file.open("xb") as f:
        np.savez(
            f,
            scores=scores.numpy().reshape(4, 2),
            ns=ns,
            peak=peak,
            baseline=base,
            **extra,
        )


def main(path, dest, digest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise ValueError("Require a fresh CPU-only run")
    torch.set_num_threads(1)
    q, w = dest.parent / "questions.npz", dest.parent / "frozen.npz"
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
    diag = {key: np.full((2, 8, 8), np.nan) for key in ("cosine", "normError")}
    for b, perm in enumerate(order):
        for j in perm.tolist():
            file = dest / f"batch-{b}-{j}.npz"
            launch(b, j, file)
            with np.load(file) as record:
                for key, dst in arrays.items():
                    dst[j, b] = record[key]
                if j in (13, 14):
                    for key, dst in diag.items():
                        dst[j - 13, b] = record[key]
            print(b, ARMS[j], round(arrays["ns"][j, b] / 1e9, 4), flush=True)
    if any(not np.isfinite(a).all() for a in (arrays["scores"], *diag.values())):
        raise ValueError("Nonfinite output")
    io.save(
        dest / "boundwrite.json",
        {**expected(digest), "torch": str(torch.__version__)},
        {**arrays, **diag, "order": order, "lengths": loc[:, :, 0].numpy() + 1},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
