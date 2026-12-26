"""Blind CPU comparison of digit-prefix grouping at layer 42 and readout."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_brief_tokens as brief
import rtm_repair_memodaydory_divide_run as divide
import rtm_repair_memodaydory_equal_run as equal
import rtm_repair_memodaydory_toggle_run as toggle
import torch
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_formula_tokens import _quantity
from rtm_repair_memodaydory_gappath_model import GapPath
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_mistake_run import parameters as prior_params
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_run import WEIGHTS, check_choice
from rtm_repair_memodaydory_routespans import locate
from rtm_repair_memodaydory_toggle_model import signal
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "ef908366d82736d1af85b4945404c23d9d9d89d4"
QUESTIONS = "c05b73cce9ba070f7c2639efc5a16bbfb691e7df94137ce1eb0c20020fd1e236"
FROZEN = divide.FROZEN
ARMS = (
    *divide.ARMS,
    "near",
    "nearBoundary",
    "nearMean",
    "nearCategorySmallPlus",
    "nearCategoryX",
    "sharedNearMean",
)
CATEGORY = (*divide.CATEGORY, 30, 31)
WRITES = divide.WRITES
BYPASS = divide.BYPASS
GAPS = divide.GAPS
DIGIT = tuple(range(27, 33))
DIRECT = (*divide.DIRECT, 29, 30, 31)
TRACED = (*divide.TRACED, 27, 28, 32)
CONDITIONAL = (*divide.CONDITIONAL, *DIGIT)
SOURCES = (*divide.SOURCES, 6, 6, 0, 0, 5, 6)
SEED = 980502


def proximity(records):
    """Compare digit strings only, after removing their final digit."""
    if not isinstance(records, (list, tuple)) or len(records) != 4:
        raise ValueError("Expected four pairs")
    near = torch.zeros(4, dtype=torch.bool, device="cpu")
    boundary = torch.zeros_like(near)
    for i, row in enumerate(records):
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(not isinstance(s, str) or not s.strip() for s in row)
        ):
            raise ValueError("Expected a question and two reports")
        question, a, b = row
        q = normalize(question)
        if q == question:
            continue
        target, left, right = _quantity(q), _quantity(a), _quantity(b)
        if left[2] != target[2] or right[2] != target[2]:
            raise ValueError("Expected both reports in the normalized question unit")
        prefix = left[1][:-1]
        if not prefix or left[1] == right[1] or prefix != right[1][:-1]:
            continue
        if prefix == target[1][:-1]:
            boundary[i] = True
        else:
            near[i] = True
    return near, boundary


def expected():
    return {
        **divide.expected(),
        "registration": REG,
        "questions": QUESTIONS,
        "arms": list(ARMS),
        "order_seed": SEED,
        "scoreSources": list(SOURCES),
        "conditional": list(CONDITIONAL),
        "trace": list(TRACED),
        "categoryOnly": list(CATEGORY),
        "digitArms": list(DIGIT),
    }


def schedule():
    rng = np.random.default_rng(SEED)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file, tokenizer, records):
    if j in range(27):
        return divide.measure(
            net, tokens, marks, spans, j, params, file, tokenizer, records
        )
    if j not in DIGIT:
        raise ValueError("Unknown comparison")
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    questions = tuple(a[0] for a in records)
    tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    flag = signal(records)
    shared = equal.match(records)
    near, boundary = proximity(records)
    grouped = shared | near
    ids, loc = select(tokens, marks, spans)
    ids, loc = brief.augment(tokenizer, records, ids, loc)
    if j in TRACED:
        gate = grouped if j == 27 else (grouped | boundary if j == 28 else shared)
        scores, delta, diag, h42, early = net.toggle(
            ids, loc, params, gate, torch.zeros_like(shared)
        )
    else:
        if j in CATEGORY:
            numeric = torch.tensor(
                [normalize(q) != q for q in questions], dtype=torch.bool
            )
            enable = flag & ~numeric
        if j == 31:
            scores = toggle.direct(net, ids, loc, 12, params, enable)
        else:
            scores = toggle.direct(net, ids, loc, 2, params, None)
            if j == 30:
                scores = torch.where(enable.repeat_interleave(2), scores + 0.4, scores)
    if j in (29, 30, 31, 32):
        scores = equal.average(scores, grouped)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {}
    if j in CATEGORY:
        extra.update(numeric=numeric, enable=enable)
    if j in TRACED:
        extra.update(gate=gate, early=early, vectors=delta, diag=diag, h42=h42)
    with file.open("xb") as handle:
        np.savez(
            handle,
            scores=scores.numpy().reshape(4, 2),
            ns=elapsed,
            peak=peak,
            baseline=baseline,
            lengths=(marks[:, 0] + 1).numpy(),
            isolatedLengths=(loc[:, 0] + 1).numpy(),
            signal=flag.numpy(),
            shared=shared.numpy(),
            near=near.numpy(),
            boundary=boundary.numpy(),
            **{k: v.numpy() for k, v in extra.items()},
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
    flags = np.stack([signal(block).numpy() for block in records])
    groups = [proximity(block) for block in records]
    near = np.stack([row[0].numpy() for row in groups])
    boundary = np.stack([row[1].numpy() for row in groups])
    normalized = np.asarray(
        [(normalize(str(question)), str(a), str(b)) for question, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    if (
        near.sum() != 4
        or boundary.sum() != 4
        or (near & boundary).any()
        or ((near | boundary) & ~(flags & numeric)).any()
        or numeric.sum() != 16
        or shared.sum() != 4
        or flags.sum() != 24
        or not np.array_equal((~flags) & numeric, shared)
        or (shared & ~numeric).any()
    ):
        raise ValueError("Wrong observation counts")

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
        compact, pts2 = brief.augment(tokenizer, records[i], base, pts)
        brief.verify(tokenizer, records[i], compact, pts2)
        brief_lengths[i] = pts2[:, 0].numpy() + 1
        if not torch.equal(pts[:, 1:], pts2[:, 1:]):
            raise ValueError("Brief prompt moved report endpoints")
        for row, changed in enumerate(np.repeat(numeric[i], 2)):
            length = int(brief_lengths[i, row])
            if changed:
                if length >= unitlength[i, row]:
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
        10: bounded["boundedDrop_directX"],
    }
    params = [weights[num] for num in SOURCES]
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHTS, FROZEN, flush=True)
    if preflight:
        return
    net = GapPath.load(path, chunk=2)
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
    # Keep one copy of each common endpoint, regardless of measurement order.
    trace = {
        "diag": (TRACED, (8, 6)),
        **{k: (TRACED, (8, 3072)) for k in ("early", "vectors", "h42")},
        **{k: (WRITES, (8, 3072)) for k in ("planned", "post")},
        **{k: (GAPS, (4,)) for k in ("gap", "cap")},
        **{k: (BYPASS, (8,)) for k in ("margins", "adjustment")},
    }
    details = {
        k: np.empty((len(arms), 8, *shape), np.float32)
        for k, (arms, shape) in trace.items()
    }
    endpoints = {"xend": GAPS, "report": BYPASS}
    for key in endpoints:
        details[key] = np.empty((8, 8, 3072), np.float32)
    order = schedule()
    for b, perm in enumerate(order):
        seen = set()
        for j in perm.tolist():
            out = dest / f"batch-{b}-{j}.npz"
            launch(b, j, out)
            with np.load(out, allow_pickle=False) as record:
                if j in CONDITIONAL and not np.array_equal(record["signal"], flags[b]):
                    raise ValueError("Measured question gate changed")
                if j in CATEGORY and (
                    not np.array_equal(record["numeric"], numeric[b])
                    or not np.array_equal(record["enable"], flags[b] & ~numeric[b])
                ):
                    raise ValueError("Measured category gate changed")
                if j in DIGIT:
                    if not np.array_equal(
                        record["near"], near[b]
                    ) or not np.array_equal(record["boundary"], boundary[b]):
                        raise ValueError("Measured digit groups changed")
                    if j in TRACED:
                        gate = shared[b].copy()
                        if j in (27, 28):
                            gate |= near[b]
                        if j == 28:
                            gate |= boundary[b]
                        if not np.array_equal(record["gate"], gate):
                            raise ValueError("Measured layer-42 gate changed")
                if (j in TRACED or j in DIGIT) and not np.array_equal(
                    record["shared"], shared[b]
                ):
                    raise ValueError("Measured membership changed")
                for key, target in raw.items():
                    target[j, b] = record[key]
                if not np.array_equal(record["lengths"], lengths[int(j > 0), b]):
                    raise ValueError("Measured and verified prompt lengths differ")
                if j >= 2 and not np.array_equal(
                    record["isolatedLengths"],
                    brief_lengths[b],
                ):
                    raise ValueError("Measured lengths disagree with verified paths")
                for key, (arms, shape) in trace.items():
                    if j in arms:
                        value = record[key]
                        if value.shape != shape or value.dtype != np.float32:
                            raise ValueError(f"Invalid trace {key}")
                        details[key][arms.index(j), b] = value
                for key, arms in endpoints.items():
                    if j in arms:
                        value = record[key]
                        if value.shape != (8, 3072) or value.dtype != np.float32:
                            raise ValueError(f"Invalid endpoint {key}")
                        if key in seen and not np.array_equal(value, details[key][b]):
                            raise ValueError(f"Inconsistent encoded endpoint {key}")
                        details[key][b] = value
                        seen.add(key)
            print(b, ARMS[j], round(raw["ns"][j, b] / 1e9, 4), flush=True)
    raw.update(
        details,
        isolatedLengths=isolated_lengths,
        signal=flags,
        briefLengths=brief_lengths,
        lengths=lengths,
        numeric=numeric,
        shared=shared,
        near=near,
        boundary=boundary,
        order=order,
        position=position,
        spans=spans.numpy(),
    )
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    io.save(dest / "digit.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
