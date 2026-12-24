"""Compare single-loop Dory, direct readouts and report routing on identical text."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_boundwrite_run import apply as bound_apply
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_mistake_run import apply as prior_apply
from rtm_repair_memodaydory_mistake_run import parameters as prior_params
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_model import Pulse
from rtm_repair_memodaydory_pulse_run import WEIGHTS, check_choice
from rtm_repair_memodaydory_route import Routed
from rtm_repair_memodaydory_routespans import locate

REG = "9c89de8342345abb39b950f6a2a3fed62e710dad"
QUESTIONS = "f8a933bb86d5039e6b54855fa5dcdbe6ef1abe4a7b47cf01d12f1a088c4b0485"
FROZEN = "ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31"
ARMS = (
    "base",
    "ridge_directX",
    "ridge_directZ",
    "ridge_strongX",
    "ridge_rtm",
    "bounded_directX",
    "boundedDrop_rtm",
    "firstTarget",
    "lastTarget",
    "suffixTarget",
    "balanced",
    "other",
    "readout",
    "retain",
)
DIRECT = (1, 2, 3, 5, 12)
LAYERS = (19, 33, 42, 33, 33, 33)
POLICIES = ("target", "target", "target", "balanced", "other", "target")


def expected():
    return {
        "registration": REG,
        "checkpoint": REV,
        "questions": QUESTIONS,
        "weights": WEIGHTS,
        "frozen": FROZEN,
        "arms": list(ARMS),
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "order_seed": 977602,
        "layers": list(LAYERS),
        "policies": list(POLICIES),
        "diag": ["selectedMean", "otherMean", "cap", "rawLength", "ratio"],
        "vectorArms": [8, 12],
    }


def schedule():
    rng = np.random.default_rng(977602)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    if j < 5:
        scores = prior_apply(net, tokens, marks, ARMS[j], params)
    elif j < 7:
        scores = bound_apply(net, tokens, marks, ARMS[j], params)[0]
    elif j < 13:
        scores, mass, delta, diag = net.route(
            tokens, marks, spans, LAYERS[j - 7], POLICIES[j - 7], j == 12
        )
    else:
        scores = net.evaluate(tokens, marks, 9, None)[0]
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {}
    if 7 <= j <= 12:
        extra.update(mass=mass.numpy(), diag=diag.numpy())
        if j in (8, 12):
            extra["vectors"] = delta.numpy()
    with file.open("xb") as handle:
        np.savez(
            handle,
            scores=scores.numpy().reshape(4, 2),
            ns=elapsed,
            peak=peak,
            baseline=baseline,
            **extra,
        )


def main(path, dest, preflight=False):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and fresh output required")
    torch.set_num_threads(1)
    q, w, frozen = (
        dest.parent / (name + ".npz") for name in ("questions", "weights", "frozen")
    )
    if io.sha(q) != QUESTIONS or io.sha(w) != WEIGHTS or io.sha(frozen) != FROZEN:
        raise ValueError("Changed physical inputs")
    with np.load(q, allow_pickle=False) as f:
        if (
            f.files != ["text"]
            or f["text"].shape != (32, 3)
            or f["text"].dtype.kind != "U"
        ):
            raise ValueError("Require only report text")
        text = f["text"]
    tok, marks = pack(path, text)
    position = check_choice(path, tok, marks)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    spans = locate(tokenizer, text, tok.reshape(64, -1), marks.reshape(64, 3)).reshape(
        8, 8, 2, 2
    )
    with np.load(w, allow_pickle=False) as f:
        prior = prior_params(f)
    with np.load(frozen, allow_pickle=False) as f:
        bounded = bw_params(f)
    params = [
        prior[name] if j < 5 else bounded[name] if j < 7 else None
        for j, name in enumerate(ARMS)
    ]
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHTS, FROZEN, flush=True)
    if preflight:
        return
    net = Routed.load(path, chunk=2)
    previous = Pulse(net.c, net.w, chunk=2)
    ctx = mp.get_context("fork")

    def launch(b, j, out):
        selected = previous if j == 13 else net
        child = ctx.Process(
            target=measure,
            args=(selected, tok[b], marks[b], spans[b], j, params[j], out),
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed batch {b} arm {j}")

    launch(0, 0, dest / "warm.npz")
    raw = {k: np.empty((14, 8), np.int64) for k in ("ns", "peak", "baseline")}
    raw["scores"] = np.empty((14, 8, 4, 2), np.float32)
    trace = {
        "mass": np.empty((6, 8, 8, 24, 2), np.float32),
        "diag": np.empty((6, 8, 8, 5), np.float32),
        "vectors": np.empty((2, 8, 8, 3072), np.float32),
    }
    order = schedule()
    for b, perm in enumerate(order):
        for j in perm.tolist():
            out = dest / f"batch-{b}-{j}.npz"
            launch(b, j, out)
            with np.load(out, allow_pickle=False) as record:
                for key, target in raw.items():
                    target[j, b] = record[key]
                if 7 <= j <= 12:
                    for key in ("mass", "diag"):
                        trace[key][j - 7, b] = record[key]
                    if j in (8, 12):
                        trace["vectors"][int(j == 12), b] = record["vectors"]
            print(b, ARMS[j], round(raw["ns"][j, b] / 1e9, 4), flush=True)
    raw.update(
        trace,
        lengths=marks[:, :, 0].numpy() + 1,
        order=order,
        position=position,
        spans=spans.numpy(),
    )
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    io.save(dest / "route.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
