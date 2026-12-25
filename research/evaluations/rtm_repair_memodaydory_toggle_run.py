"""Timed prior-trust switches for the same short question and reports."""

import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_brief_tokens as brief
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_equal_run as equal
import torch
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_core import REV
from rtm_repair_memodaydory_isolate_model import _paired_features
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_mistake_run import apply as prior_apply
from rtm_repair_memodaydory_mistake_run import parameters as prior_params
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_run import WEIGHTS, check_choice
from rtm_repair_memodaydory_routespans import locate
from rtm_repair_memodaydory_toggle_model import Toggle, signal
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "10bdce16ef8edcdde455485d13864bc5d0c45da3"
QUESTIONS = "4e6ea4bafc413410908c055e1506294aac937e10c20d4bc67ae3412c2f1b96f9"
FROZEN = equal.FROZEN
ARMS = (
    "raw",
    "unit",
    "brief",
    "boundedX",
    "plus",
    "boundedPlus",
    "memory",
    "always",
    "never",
    "ifChanged",
    "ifSame",
    "changedPlus",
    "changedX",
    "changedXPlus",
    "center",
    "centerX",
)
DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15)
TRACED = (7, 8, 9, 10)
CONDITIONAL = (9, 10, 11, 12, 13, 14, 15)
SOURCES = (0, 0, 0, 5, 0, 5, 6, 6, 6, 6, 6, 0, 5, 5, 0, 5)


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
        "order_seed": 980002,
        "layer": Toggle.LAYER,
        "trace": list(TRACED),
        "scoreSources": list(SOURCES),
        "conditional": list(CONDITIONAL),
        "offset": 0.8,
        "diag": ["probe", "signedGate", "cap", "length", "written", "fraction"],
    }


def schedule():
    rng = np.random.default_rng(980002)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


def direct(net, ids, loc, j, params, flag):
    """Recompute every control in its own forward pass, with the same inputs."""
    if j not in DIRECT or j == 1:
        raise ValueError("Not an isolated direct control")
    tokens = net.prepare(ids, loc)
    pos = core.positions(loc)
    x = net.encode(tokens)
    z = net.finish(x, 1, x)
    plain = core.margin(net, z, pos)
    s = plain
    if j in (3, 5, 12, 13, 15):
        step = (_paired_features(x, pos) @ params[0]).squeeze(-1)
        limit = 0.05 * params[2] * x[pos[:2]].norm(dim=-1)
        s = s + step.clamp(-limit, limit)
    if j in (4, 5, 11, 13):
        s = s + 0.8
    if j in (11, 12, 13):
        return torch.where(flag.repeat_interleave(2), s, plain)
    if j in (14, 15):
        pair = s.reshape(4, 2)
        avg = pair.mean(1, keepdim=True)
        return torch.where(flag[:, None], pair - avg, avg).flatten()
    return s


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file, tokenizer, records):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    if j:
        tokens, marks = retokenize(
            tokenizer, tuple(a[0] for a in records), tokens, marks
        )
    flag = signal(records) if j in CONDITIONAL else None
    if j < 2:
        scores = prior_apply(net, tokens, marks, "base", params)
    else:
        ids, loc = select(tokens, marks, spans)
        ids, loc = brief.augment(tokenizer, records, ids, loc)
        if j in TRACED:
            shared = equal.match(records)
            if j in (7, 8):
                enable = torch.full_like(shared, j == 7)
            else:
                enable = flag if j == 9 else ~flag
            scores, delta, diag, h42, early = net.toggle(
                ids, loc, params, shared, enable
            )
        elif j == 6:
            scores, _, _ = net.isolate(ids, loc, "memory", params)
        else:
            scores = direct(net, ids, loc, j, params, flag)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {"lengths": (marks[:, 0] + 1).numpy()}
    if flag is not None:
        extra["signal"] = flag.numpy()
    if j in TRACED:
        extra.update(
            shared=shared.numpy(),
            early=early.numpy(),
            vectors=delta.numpy(),
            diag=diag.numpy(),
            h42=h42.numpy(),
        )
    if j >= 2:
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
    flags = np.stack([signal(block).numpy() for block in records])
    normalized = np.asarray(
        [(normalize(str(question)), str(a), str(b)) for question, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    if (
        numeric.sum() != 16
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
    }
    params = [weights[num] for num in SOURCES]
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHTS, FROZEN, flush=True)
    if preflight:
        return
    net = Toggle.load(path, chunk=2)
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
        "diag": np.empty((len(TRACED), 8, 8, 6), np.float32),
        "early": np.empty((len(TRACED), 8, 8, 3072), np.float32),
        "vectors": np.empty((len(TRACED), 8, 8, 3072), np.float32),
    }
    h42 = np.empty((len(TRACED), 8, 8, 3072), np.float32)
    order = schedule()
    for b, perm in enumerate(order):
        for j in perm.tolist():
            out = dest / f"batch-{b}-{j}.npz"
            launch(b, j, out)
            with np.load(out, allow_pickle=False) as record:
                if j in CONDITIONAL and not np.array_equal(record["signal"], flags[b]):
                    raise ValueError("Measured question gate changed")
                if j in TRACED and not np.array_equal(record["shared"], shared[b]):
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
                if j in TRACED:
                    h42[TRACED.index(j), b] = record["h42"]
                    for key, buf in trace.items():
                        buf[TRACED.index(j), b] = record[key]
            print(b, ARMS[j], round(raw["ns"][j, b] / 1e9, 4), flush=True)
    raw.update(
        trace,
        h42=h42,
        isolatedLengths=isolated_lengths,
        signal=flags,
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
    io.save(dest / "toggle.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
