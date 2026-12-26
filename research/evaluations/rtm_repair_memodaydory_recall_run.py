"""Blind, repeated CPU comparison of a learned layer-42 relation and controls."""

import hashlib
import multiprocessing as mp
import os
import resource
import sys
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_brief_tokens as brief
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_equal_run as equal
import torch
from rtm_repair_memodaydory_digit_run import proximity
from rtm_repair_memodaydory_isolate_tokens import select, verify
from rtm_repair_memodaydory_lean_model import LeanMixin
from rtm_repair_memodaydory_pair import pack
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_pulse_run import check_choice
from rtm_repair_memodaydory_recall_model import Recall
from rtm_repair_memodaydory_routespans import locate
from rtm_repair_memodaydory_toggle_model import signal
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "143037f2f491f54e0707dff2ea5cd4aaa8feccb5"
QUESTIONS = "c40caf96e0eb8abb52b4aececffc0a6962066279f48381d762cebfb1ffe9a3d0"
WEIGHT = "17bcdf4897f3b249ce3f284a7f62dc092189f143ddbf6340b341fe5f591f914f"
ARMS = (
    "base",
    "rule",
    "learned",
    "direct",
    "directHard",
    "reverse",
    "zero",
    "categorySmallPlus",
    "nearCategorySmallPlus",
    "nearRule",
)
DIRECT = (0, 3, 4, 7, 8)
MODES = (
    "base",
    "rule",
    "learned",
    "direct",
    "directHard",
    "reverse",
    "learned",
    "base",
    "base",
    "rule",
)
SEED = 980702
REPEATS = 3
TIMING = ("ns", "peak", "baseline")
CAPTURES = {
    "scores": (4, 2),
    "unadjusted": (4, 2),
    "h42": (8, 3072),
    "delta": (8, 3072),
    "raw": (4,),
    "gate": (4,),
}


class Lean(LeanMixin, Recall):
    """Use the same compact CPU scratch space on every measured arm."""


def expected():
    return {
        "registration": REG,
        "checkpoint": core.REV,
        "questions": QUESTIONS,
        "weight": WEIGHT,
        "arms": list(ARMS),
        "order_seed": SEED,
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "layer": Lean.LAYER,
        "repeats": REPEATS,
        "threshold": 0.25,
        "offset": 0.4,
        "leanParity": ["scores", "h42"],
        "repeatParity": list(CAPTURES),
    }


def schedule():
    rng = np.random.default_rng(SEED)
    return np.array(
        [[rng.permutation(len(ARMS)) for _ in range(8)] for _ in range(REPEATS)]
    )


@torch.no_grad()
def measure(net, tokens, marks, spans, j, weight, stream, tokenizer, records):
    """Return one fresh prefill through an anonymous file inherited on fork."""
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    questions = tuple(row[0] for row in records)
    tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    ids, loc = select(tokens, marks, spans)
    ids, loc = brief.augment(tokenizer, records, ids, loc)
    if j in (1, 8, 9):
        shared = equal.match(records)
        grouped = shared if j == 1 else shared | proximity(records)[0]
        if j != 8:
            weight = grouped
    if j in (7, 8):
        numeric = torch.tensor([normalize(q) != q for q in questions], dtype=torch.bool)
        enable = signal(records) & ~numeric
    scores, h42, delta, raw, gate, unadjusted = net.recall(ids, loc, weight, MODES[j])
    if j in (7, 8):
        scores = torch.where(enable.repeat_interleave(2), scores + 0.4, scores)
    if j == 8:
        scores = equal.average(scores, grouped)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {}
    if j in (1, 8, 9):
        extra["grouped"] = grouped.numpy()
    if j in (7, 8):
        extra["enable"] = enable.numpy()
    np.savez(
        stream,
        scores=scores.numpy().reshape(4, 2),
        unadjusted=unadjusted.numpy().reshape(4, 2),
        h42=h42.numpy(),
        delta=delta.numpy(),
        raw=raw.numpy(),
        gate=gate.numpy(),
        lengths=(marks[:, 0] + 1).numpy(),
        briefLengths=(loc[:, 0] + 1).numpy(),
        ns=elapsed,
        peak=peak,
        baseline=baseline,
        **extra,
    )
    stream.flush()


def _inputs(path, tokenizer, text):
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
    metadata = {
        "lengths": lengths,
        "isolatedLengths": isolated_lengths,
        "briefLengths": brief_lengths,
        "position": position,
        "spans": spans.numpy(),
        "signal": flags,
        "shared": shared,
        "near": near,
        "boundary": boundary,
        "numeric": numeric,
    }
    return tok, marks, spans, records, metadata


def _validate(record, meta, b, j):
    for key, shape in CAPTURES.items():
        value = record[key]
        if (
            value.dtype != np.float32
            or value.shape != shape
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid capture {key}")
    for key in TIMING:
        if record[key].shape != () or record[key].dtype != np.int64 or record[key] <= 0:
            raise ValueError(f"Invalid timing {key}")
    if record["peak"] < record["baseline"]:
        raise ValueError("Peak below baseline")
    checks = {"lengths": meta["lengths"][1, b], "briefLengths": meta["briefLengths"][b]}
    if j in (7, 8):
        checks["enable"] = meta["signal"][b] & ~meta["numeric"][b]
    if j in (1, 8, 9):
        shared = meta["shared"][b]
        checks["grouped"] = shared if j == 1 else shared | meta["near"][b]
    for key, expected_value in checks.items():
        if not np.array_equal(record[key], expected_value):
            raise ValueError(f"Measured input differs at {key}")


def _same(actual, reference, key):
    if not np.array_equal(actual.view(np.uint32), reference.view(np.uint32)):
        raise ValueError(f"Bit mismatch in {key}")


def _save(file, record, keys):
    with file.open("xb") as handle:
        np.savez(handle, **{k: record[k] for k in keys})


def main(path, dest, preflight=False):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and fresh output required")
    torch.set_num_threads(1)
    q, w = dest.parent / "questions.npz", dest.parent / "weight.npz"
    if io.sha(q) != QUESTIONS or io.sha(w) != WEIGHT:
        raise ValueError("Changed physical inputs")
    with np.load(q, allow_pickle=False) as file:
        if (
            file.files != ["text"]
            or file["text"].shape != (32, 3)
            or file["text"].dtype.kind != "U"
        ):
            raise ValueError("Require only report text")
        text = file["text"]
    with np.load(w, allow_pickle=False) as file:
        if file.files != ["weight"]:
            raise ValueError("Require only the relation vector")
        v = file["weight"]
        if v.shape != (6146,) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Invalid relation vector")
        weight = torch.from_numpy(v)
    for name, digest in core.HASHES.items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed checkpoint file {name}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok, marks, spans, records, meta = _inputs(path, tokenizer, text)
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHT, core.REV, flush=True)
    if preflight:
        return

    net = Lean.load(path, chunk=2)
    compact = Recall(net.c, net.w, backend=net.backend, chunk=net.chunk)
    params = (
        None,
        None,
        weight,
        weight,
        weight,
        weight,
        torch.zeros_like(weight),
        None,
        None,
        None,
    )
    ctx = mp.get_context("fork")

    def launch(reader, b, j):
        with TemporaryFile(dir=dest) as stream:
            child = ctx.Process(
                target=measure,
                args=(
                    reader,
                    tok[b],
                    marks[b],
                    spans[b],
                    j,
                    params[j],
                    stream,
                    tokenizer,
                    records[b],
                ),
            )
            child.start()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"Failed batch {b} arm {j}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                record = dict(archive)
        _validate(record, meta, b, j)
        return record

    warm = launch(net, 0, 0)
    reference = launch(compact, 0, 0)
    parity = ("scores", "h42")
    for key in parity:
        _same(warm[key], reference[key], key)
    _save(dest / "warm.npz", warm, parity)
    _save(dest / "reference.npz", reference, parity)
    del warm, reference

    order = schedule()
    raw = {k: np.empty((REPEATS, len(ARMS), 8), np.int64) for k in TIMING}
    raw.update(
        {
            k: np.empty((len(ARMS), 8, *shape), np.float32)
            for k, shape in CAPTURES.items()
        }
    )
    # Commit capture pages before forking. Otherwise early children inherit
    # a smaller resident parent than late ones during the first repetition.
    for buffer in raw.values():
        buffer.fill(0)
    for r, run in enumerate(order):
        for b, perm in enumerate(run):
            for j in perm.tolist():
                record = launch(net, b, j)
                for key in TIMING:
                    raw[key][r, j, b] = record[key]
                for key in CAPTURES:
                    if r:
                        _same(record[key], raw[key][j, b], key)
                    else:
                        raw[key][j, b] = record[key]
                _save(dest / f"batch-{r}-{b}-{j}.npz", record, TIMING if r else record)
                print(r, b, ARMS[j], round(int(record["ns"]) / 1e9, 4), flush=True)

    # Check the rule independently using pre-write base states. Match each
    # original probe call's batch shape and CPU thread count after all forks.
    torch.set_num_threads(6)
    with torch.no_grad():
        probe = torch.stack(
            [net._probe(torch.from_numpy(h)) for h in raw["h42"][0]]
        ).numpy()
    if (
        probe.shape != (8, 8)
        or probe.dtype != np.float32
        or not np.isfinite(probe).all()
    ):
        raise ValueError("Invalid rule probe")
    raw.update(meta, order=order, probe=probe)
    io.save(dest / "recall.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
