"""Compare raw and unit-normalized questions under a single Dory loop."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_contrast_model import amplify
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_holdback_model import Holdback
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_mistake_run import apply as prior_apply
from rtm_repair_memodaydory_mistake_run import parameters as prior_params
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_run import WEIGHTS, check_choice
from rtm_repair_memodaydory_routespans import locate
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "b7b2df5684c0455231d3aa72d9aa29bc6ea676a4"
QUESTIONS = "037e3e2d8142b2a5b0ff517befa6997effc8051379611d5f3cf5be00c0626236"
FROZEN = "ea39483685d58c90d963d3bad7c314a4a46c26e4fb4702d6b6d3f994f1d71c31"
NAMES = (
    "base",
    "isolatedBase",
    "isolatedMemory",
    "isolatedGated",
    "isolatedReadout",
    "late",
    "latePlain",
    "tailPlain",
    "tailBound",
    "isolatedBoundX",
    "isolatedPairedBoundX",
)
ARMS = tuple(f"{tag}_{name}" for tag in ("raw", "unit") for name in NAMES)
DIRECT = (1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21)
HELD = (5, 6, 7, 8, 16, 17, 18, 19)
VECTORS = (3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19)
ISOLATED = tuple(i for i in range(22) if i not in (0, 11))
POLICIES = (
    "base",
    "memory",
    "gated",
    "readout",
    "late",
    "latePlain",
    "tailPlain",
    "tailBound",
    "boundedX",
    "boundedX",
) * 2
SOURCES = (0, 0, 6, 6, 6, 6, 0, 0, 5, 5, 5) * 2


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
        "order_seed": 979202,
        "layer": Holdback.LAYER,
        "policies": list(POLICIES),
        "isolated": list(ISOLATED),
        "diag": ["probe", "gate", "cap", "length", "written", "fraction"],
        "vectorArms": list(VECTORS),
        "heldArms": list(HELD),
        "applyAfter": 50,
        "scoreSources": list(SOURCES),
    }


def schedule():
    rng = np.random.default_rng(979202)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file, tokenizer, questions):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    if j >= 11:
        tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    if j not in ISOLATED:
        scores = prior_apply(net, tokens, marks, "base", params)
    else:
        ids, loc = select(tokens, marks, spans)
        policy = POLICIES[ISOLATED.index(j)]
        if j in HELD:
            scores, delta, diag, h42 = net.holdback(ids, loc, policy, params)
        else:
            scores, delta, diag = net.isolate(ids, loc, policy, params)
        if j in (10, 21):
            scores = amplify(scores)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {"lengths": (marks[:, 0] + 1).numpy()}
    if j in HELD:
        extra["h42"] = h42.numpy()
    if j in VECTORS:
        extra["diag"] = diag.numpy()
        extra["vectors"] = delta.numpy()
    if j in ISOLATED:
        extra["isolatedLengths"] = (loc[:, 0] + 1).numpy()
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
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    questions = [tuple(map(str, a)) for a in text[:, 0].reshape(8, 4)]
    normalized = np.asarray(
        [(normalize(str(question)), str(a), str(b)) for question, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    if numeric.sum() != 16:
        raise ValueError("Expected half the questions to have quantities")

    def inputs(data):
        tok, marks = pack(path, data)
        position = check_choice(path, tok, marks)
        spans = locate(
            tokenizer, data, tok.reshape(64, -1), marks.reshape(64, 3)
        ).reshape(8, 8, 2, 2)
        verify(
            tokenizer,
            data,
            tok.reshape(64, -1),
            marks.reshape(64, 3),
            spans.reshape(64, 2, 2),
        )
        _, single = select(
            tok.reshape(64, -1), marks.reshape(64, 3), spans.reshape(64, 2, 2)
        )
        return tok, marks, position, spans, single[:, 0].reshape(8, 8).numpy() + 1

    tok, marks, position, spans, rawlength = inputs(text)
    new, loc, point, body, unitlength = inputs(normalized)
    if not torch.equal(body, spans) or not np.array_equal(point, position):
        raise ValueError("Normalization must preserve report and choice positions")
    for i, q in enumerate(questions):
        ids, m = retokenize(tokenizer, q, tok[i], marks[i])
        width = ids.shape[1]
        if (
            not torch.equal(m, loc[i])
            or not torch.equal(ids, new[i, :, :width])
            or new[i, :, width:].any()
        ):
            raise ValueError("Suffix differs from independent tokenization")
        for row in np.flatnonzero(~np.repeat(numeric[i], 2)):
            end = int(m[row, 0]) + 1
            if not torch.equal(ids[row, :end], tok[i, row, :end]):
                raise ValueError("Changed nonnumeric prompt")
    lengths = np.stack([t[:, :, 0].numpy() + 1 for t in (marks, loc)])
    isolated_lengths = np.stack([rawlength, unitlength])
    if (isolated_lengths >= lengths).any():
        raise ValueError("Unexpected isolated lengths")
    with np.load(w, allow_pickle=False) as f:
        prior = prior_params(f)
    with np.load(frozen, allow_pickle=False) as f:
        bounded = bw_params(f)
    weights = {
        0: prior["base"],
        5: bounded["bounded_directX"],
        6: bounded["boundedDrop_rtm"],
    }
    params = [weights[num] for num in SOURCES]
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHTS, FROZEN, flush=True)
    if preflight:
        return
    net = Holdback.load(path, chunk=2)
    ctx = mp.get_context("fork")

    def launch(b, j, out):
        child = ctx.Process(
            target=measure,
            args=(
                net,
                tok[b],
                marks[b],
                spans[b],
                j,
                params[j],
                out,
                tokenizer,
                questions[b],
            ),
        )
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f"Failed batch {b} arm {j}")

    launch(0, 0, dest / "warm.npz")
    raw = {k: np.empty((len(ARMS), 8), np.int64) for k in ("ns", "peak", "baseline")}
    raw["scores"] = np.empty((len(ARMS), 8, 4, 2), np.float32)
    trace = {
        "diag": np.empty((len(VECTORS), 8, 8, 6), np.float32),
        "vectors": np.empty((len(VECTORS), 8, 8, 3072), np.float32),
    }
    h42 = np.empty((len(HELD), 8, 8, 3072), np.float32)
    order = schedule()
    for b, perm in enumerate(order):
        for j in perm.tolist():
            out = dest / f"batch-{b}-{j}.npz"
            launch(b, j, out)
            with np.load(out, allow_pickle=False) as record:
                for key, target in raw.items():
                    target[j, b] = record[key]
                if not np.array_equal(record["lengths"], lengths[j // 11, b]):
                    raise ValueError("Measured and verified prompt lengths differ")
                if j in ISOLATED and not np.array_equal(
                    record["isolatedLengths"], isolated_lengths[j // 11, b]
                ):
                    raise ValueError("Measured lengths disagree with verified paths")
                if j in HELD:
                    h42[HELD.index(j), b] = record["h42"]
                if j in VECTORS:
                    for key, buf in trace.items():
                        buf[VECTORS.index(j), b] = record[key]
            print(b, ARMS[j], round(raw["ns"][j, b] / 1e9, 4), flush=True)
    raw.update(
        trace,
        h42=h42,
        isolatedLengths=isolated_lengths,
        lengths=lengths,
        numeric=numeric,
        order=order,
        position=position,
        spans=spans.numpy(),
    )
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    io.save(dest / "unit.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
