"""Compare verbose and symbolic numerical questions with fixed-offset controls."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_brief_tokens as brief
import rtm_repair_memodaydory_equal_run as equal
import rtm_repair_memodaydory_formula_tokens as formula
import torch
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_equal_model import Equal
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_mistake_run import apply as prior_apply
from rtm_repair_memodaydory_mistake_run import parameters as prior_params
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_run import WEIGHTS, check_choice
from rtm_repair_memodaydory_routespans import locate
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "403bbd3bce4a7aae094e2b64ae9dbfa68c2db5e9"
QUESTIONS = "3408c8a23087be7f65fc67e5060ede9a76c7af77d96ed6b6fd32183c052d7d72"
FROZEN = equal.FROZEN
BLOCK = (2, 3, 4, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18)
OFFSET = (2, 7, 15, 20)
PATHS = (0, 1, *BLOCK, *BLOCK, 2, 10, 2, 10)
FULL = (*range(2, 15), 28, 29)
SHORT = (*range(15, 28), 30, 31)
PLAIN = tuple(
    ("brief_" if i in SHORT else "formula_" if i in FULL else "") + equal.ARMS[p]
    for i, p in enumerate(PATHS[:28])
)
ARMS = (*PLAIN, *("offset_" + PLAIN[p] for p in OFFSET))
DIRECT = (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31)
HELD = tuple(i for i, p in enumerate(PATHS) if p in equal.HELD)
VECTORS = tuple(i for i, p in enumerate(PATHS) if p in equal.VECTORS)
ISOLATED = tuple(range(2, 32))
MATCHED = tuple(i for i, p in enumerate(PATHS) if p >= 12)
SOURCES = tuple(equal.SOURCES[p] for p in PATHS)
POLICIES = tuple(equal.POLICIES[p - 2] for p in PATHS[2:])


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
        "order_seed": 979802,
        "layer": Equal.LAYER,
        "policies": list(POLICIES),
        "isolated": list(ISOLATED),
        "diag": ["probe", "signedGate", "cap", "length", "written", "fraction"],
        "vectorArms": list(VECTORS),
        "heldArms": list(HELD),
        "lateAfter": 50,
        "matchingArms": list(MATCHED),
        "priorArms": list(PATHS),
        "formulaArms": list(FULL),
        "briefArms": list(SHORT),
        "offsetSources": list(OFFSET),
        "offset": 0.8,
        "scoreSources": list(SOURCES),
    }


def schedule():
    rng = np.random.default_rng(979802)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file, tokenizer, records):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    if j:
        questions = tuple(row[0] for row in records)
        tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    old = PATHS[j]
    if j in MATCHED:
        shared = equal.match(records)
    if j not in ISOLATED:
        scores = prior_apply(net, tokens, marks, "base", params)
    else:
        ids, loc = select(tokens, marks, spans)
        rewrite = brief if j in SHORT else formula
        ids, loc = rewrite.augment(tokenizer, records, ids, loc)
        if 12 <= old <= 17:
            scores, delta, diag, h42 = net.equal(
                ids, loc, equal.WRITES[old - 12], params, shared
            )
        elif j in HELD or old == 18:
            policy = "tailBound" if old == 18 else POLICIES[j - 2]
            scores, delta, diag, h42 = net.holdback(ids, loc, policy, params)
        else:
            policy = POLICIES[j - 2]
            scores, delta, diag = net.isolate(ids, loc, policy, params)
        if old == 18:
            scores = equal.average(scores, shared)
    if j >= 28:
        scores = scores + 0.8
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {"lengths": (marks[:, 0] + 1).numpy()}
    if j in MATCHED:
        extra["shared"] = shared.numpy()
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
    records = [
        [tuple(map(str, line)) for line in block] for block in text.reshape(8, 4, 3)
    ]
    shared = np.stack([equal.match(block).numpy() for block in records])
    normalized = np.asarray(
        [(normalize(str(question)), str(a), str(b)) for question, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    if numeric.sum() != 16 or shared.sum() != 8 or (shared & ~numeric).any():
        raise ValueError("Require 16 numeric and eight shared questions")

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
    formula_lengths = np.empty_like(unitlength)
    brief_lengths = np.empty_like(unitlength)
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
        base, pts = select(ids, m, spans[i])
        aug, shifted = formula.augment(tokenizer, records[i], base, pts)
        formula.verify(tokenizer, records[i], aug, shifted)
        formula_lengths[i] = shifted[:, 0].numpy() + 1
        if not torch.equal(pts[:, 1:], shifted[:, 1:]):
            raise ValueError("Report endpoints moved")
        for row, changed in enumerate(np.repeat(numeric[i], 2)):
            length = int(unitlength[i, row])
            if changed:
                if formula_lengths[i, row] <= length:
                    raise ValueError("Missing formula")
            elif formula_lengths[i, row] != length or not torch.equal(
                aug[row, :length], base[row, :length]
            ):
                raise ValueError("Nonnumeric input changed")
        compact, pts2 = brief.augment(tokenizer, records[i], base, pts)
        brief.verify(tokenizer, records[i], compact, pts2)
        brief_lengths[i] = pts2[:, 0].numpy() + 1
        if not torch.equal(pts[:, 1:], pts2[:, 1:]):
            raise ValueError("Brief prompt moved report endpoints")
        for row, changed in enumerate(np.repeat(numeric[i], 2)):
            length = int(brief_lengths[i, row])
            if changed:
                if length >= formula_lengths[i, row]:
                    raise ValueError("Symbolic question must be shorter")
            elif length != unitlength[i, row] or not torch.equal(
                compact[row, :length], base[row, :length]
            ):
                raise ValueError("Brief rewriting changed nonnumeric input")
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
    net = Equal.load(path, chunk=2)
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
                records[b],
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
                if j in MATCHED and not np.array_equal(record["shared"], shared[b]):
                    raise ValueError("Measured membership changed")
                for key, target in raw.items():
                    target[j, b] = record[key]
                if not np.array_equal(record["lengths"], lengths[int(j > 0), b]):
                    raise ValueError("Measured and verified prompt lengths differ")
                if j in ISOLATED and not np.array_equal(
                    record["isolatedLengths"],
                    brief_lengths[b] if j in SHORT else formula_lengths[b],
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
        formulaLengths=formula_lengths,
        briefLengths=brief_lengths,
        lengths=lengths,
        numeric=numeric,
        shared=shared,
        order=order,
        position=position,
        spans=spans.numpy(),
    )
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    io.save(dest / "brief.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
