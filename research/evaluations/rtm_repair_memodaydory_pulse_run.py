"""Isolated GB10 CPU measurement. Inputs are text, frozen coefficients and weights."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_mistake_run import parameters
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_model import ARMS, Pulse

REG = "b6ba311459f4c6fddc2482c764a578dbab6c7edd"
QUESTIONS = "905c9a4cc2ca67ce9d401033726b9cc49a64912ea871213d8a1866ce9b251914"
WEIGHTS = "cf66916ca18f64298945f37ba0417218bdae93ba27481b6a1f8a4ad677e4d227"


def expected():
    return {
        "registration": REG,
        "checkpoint": REV,
        "questions": QUESTIONS,
        "weights": WEIGHTS,
        "arms": list(ARMS),
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "order_seed": 977302,
        "layer": "first recurrent linear_attention",
        "diag": ["fractionOfCap", "last", "event", "sequence", "position"],
    }


def schedule():
    rng = np.random.default_rng(977302)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def measure(net, tokens, marks, j, params, file):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    scores, diag = net.evaluate(tokens, marks, j, params)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = (
        {"last_vector": net.final_delta.numpy().reshape(8, -1)} if j in (8, 9) else {}
    )
    with file.open("xb") as handle:
        np.savez(
            handle,
            scores=scores.numpy().reshape(4, 2),
            diag=diag.numpy(),
            ns=elapsed,
            peak=peak,
            baseline=baseline,
            trace_ns=getattr(net, "diagnostic_ns", 0),
            **extra,
        )


def check_choice(path, tokens, marks):
    """Identify the changed record token, not the answer token or report text."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = tokens.reshape(64, -1)
    flat = marks.reshape(64, 3)
    different = rows[::2] != rows[1::2]
    pos = different.long().argmax(1).repeat_interleave(2)
    if (
        (pos <= flat[:, 1:].amax(1)).any()
        or (pos >= flat[:, 0]).any()
        or not different.any(1).all()
    ):
        raise ValueError("No source intervention between reports and answer")
    for i, idx in enumerate(pos.tolist()):
        first = int(flat[i, 1:].max()) + 1
        fragment = tokenizer.decode(rows[i, first : idx + 1].tolist()).strip()
        if fragment.rstrip(".") != "Use only record " + "AB"[i % 2]:
            raise ValueError("Unexpected source tokenization")
    return pos.reshape(8, 8).numpy()


def main(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and fresh output required")
    torch.set_num_threads(1)
    q = dest.parent / "questions.npz"
    w = dest.parent / "weights.npz"
    if io.sha(q) != QUESTIONS or io.sha(w) != WEIGHTS:
        raise ValueError("Changed physical inputs")
    with np.load(q, allow_pickle=False) as f:
        if (
            f.files != ["text"]
            or f["text"].shape != (32, 3)
            or f["text"].dtype.kind != "U"
        ):
            raise ValueError("Require only report text")
        tok, marks = pack(path, f["text"])
    expected_pos = check_choice(path, tok, marks)
    with np.load(w, allow_pickle=False) as f:
        prior = parameters(f)
    params = [
        prior[name] if j < 5 else prior["ridge_strongX"] if j == 11 else None
        for j, name in enumerate(ARMS)
    ]
    net = Pulse.load(path, chunk=2)
    layer = next(
        j
        for j in range(net.start, net.end)
        if net.c["layer_types"][j] == "linear_attention"
    )
    print("CPU 1 loop", tok.shape, "GDP", layer, QUESTIONS, WEIGHTS, flush=True)
    ctx = mp.get_context("fork")

    def launch(b, j, out):
        child = ctx.Process(
            target=measure, args=(net, tok[b], marks[b], j, params[j], out)
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed batch {b} arm {j}")

    launch(0, 0, dest / "warm.npz")
    raw = {
        k: np.empty((12, 8), np.int64) for k in ("ns", "peak", "baseline", "trace_ns")
    }
    raw["scores"] = np.empty((12, 8, 4, 2), np.float32)
    raw["diag"] = np.empty((12, 8, 8, 5), np.float32)
    vectors = [[], []]
    order = schedule()
    for b, perm in enumerate(order):
        for j in perm.tolist():
            out = dest / f"batch-{b}-{j}.npz"
            launch(b, j, out)
            with np.load(out, allow_pickle=False) as record:
                for key, target in raw.items():
                    target[j, b] = record[key]
                if j in (8, 9):
                    vectors[j - 8].append(record["last_vector"])
            print(b, ARMS[j], round(raw["ns"][j, b] / 1e9, 4), flush=True)
    raw["last_vector"] = np.asarray(vectors)
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    np.testing.assert_array_equal(
        raw["diag"][5:, :, :, -1], np.broadcast_to(expected_pos, (7, 8, 8))
    )
    io.save(
        dest / "pulse.json",
        {**expected(), "torch": str(torch.__version__), "layerIndex": layer},
        {
            **raw,
            "lengths": marks[:, :, 0].numpy() + 1,
            "order": order,
            "position": expected_pos,
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
