"""Blind collection of final-margin derivatives for the disjoint training panel."""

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
import rtm_repair_memodaydory_bridge_run as bridge
import torch
from rtm_repair_memodaydory_slope_model import Slope

REG = "c295ae6dd47c70ba4d92959180814a571eececb2"
TRAIN = "c70972e72ac3d86fe0b1ff0f15fe7b9e00d8f63f616b637af9151b04203a87fd"
DEV = "f73bb18bc1ac451cc44b7321aecfc2ebcbab25316c0ade6579f19c6d901ffeef"
FIELDS = ("h42", "original", "replay", "gradient")
TOL = 2e-4


def expected():
    return {
        "registration": REG,
        "checkpoint": bridge.core.REV,
        "questions": TRAIN,
        "panel": "training only",
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "layer": 42,
        "repeat": 0,
        "tolerance": TOL,
        "margin": "Yes minus No",
    }


def inputs(path, dest, question_hash):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and empty output required")
    torch.set_num_threads(1)
    q = dest.parent / "questions.npz"
    if io.sha(q) != question_hash:
        raise ValueError("Wrong panel")
    with np.load(q, allow_pickle=False) as f:
        if (
            f.files != ["text"]
            or f["text"].shape != (32, 3)
            or f["text"].dtype.kind != "U"
        ):
            raise ValueError("Text-only panel expected")
        text = f["text"]
    for name, digest in bridge.core.HASHES.items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed checkpoint file {name}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok, marks, spans, records, meta = bridge._inputs(path, tokenizer, text)
    print("physical inputs verified", question_hash, bridge.core.REV, flush=True)
    return tokenizer, tok, marks, spans, records, meta


def compact(tokenizer, tokens, marks, spans, records):
    questions = tuple(row[0] for row in records)
    tokens, marks = bridge.retokenize(tokenizer, questions, tokens, marks)
    ids, loc = bridge.select(tokens, marks, spans)
    ids, loc = bridge.brief.augment(tokenizer, records, ids, loc)
    return ids, loc, marks


def worker(net, stream, *args):
    torch.set_num_threads(6)
    baseline = bridge.rss()
    start = perf_counter_ns()
    ids, loc, marks = compact(*args)
    result = net.slope(ids, loc)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    np.savez(
        stream,
        **{k: v.numpy() for k, v in zip(FIELDS, result, strict=True)},
        briefLengths=loc[:, 0].numpy() + 1,
        lengths=marks[:, 0].numpy() + 1,
        baseline=baseline,
        peak=peak,
        ns=elapsed,
    )
    stream.flush()


def validate(data, meta, b, width=3072):
    for k in FIELDS:
        x = data[k]
        shape = (8, width) if k in ("h42", "gradient") else (8,)
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {k}")
    for k in bridge.TIMING:
        if data[k].shape or data[k].dtype != np.int64 or data[k] <= 0:
            raise ValueError("Invalid resources")
    if data["peak"] < data["baseline"]:
        raise ValueError("Unexpected peak")
    for k, ref in (
        ("lengths", meta["lengths"][1, b]),
        ("briefLengths", meta["briefLengths"][b]),
    ):
        bridge.same(data[k], ref, k)


def assess(h42, original, replay, gradient):
    if (
        h42.shape != gradient.shape
        or h42.shape[:-1] != original.shape
        or replay.shape != original.shape
        or any(
            x.dtype != np.float32 or not np.isfinite(x).all()
            for x in (h42, original, replay, gradient)
        )
    ):
        raise ValueError("Mismatched gradient record")
    norm = np.linalg.norm(gradient.astype(np.float64), axis=-1)
    delta = abs(replay.astype(np.float64) - original)
    match = bool((delta <= TOL * (1 + abs(original.astype(np.float64)))).all())
    sign = int(np.count_nonzero((original > 0) != (replay > 0)))
    return {
        "gradientMin": float(norm.min()),
        "gradientMax": float(norm.max()),
        "gradientMedian": float(np.median(norm)),
        "marginMaxError": float(delta.max()),
        "signDifferences": sign,
        "withinTolerance": match,
        "valid": bool(match and sign == 0 and (norm > 0).all()),
    }


def main(path, dest, preflight=False):
    tokenizer, tok, marks, spans, records, meta = inputs(path, dest, TRAIN)
    if preflight:
        return
    net = Slope.load(path, chunk=2)
    ctx = mp.get_context("fork")

    def launch(b):
        with TemporaryFile(dir=dest) as handle:
            p = ctx.Process(
                target=worker,
                args=(net, handle, tokenizer, tok[b], marks[b], spans[b], records[b]),
            )
            p.start()
            p.join()
            if p.exitcode:
                raise RuntimeError(f"Training capture failed at batch {b}")
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as f:
                data = dict(f)
        validate(data, meta, b)
        return data

    records_by_batch = []
    for b in range(8):
        record = launch(b)
        bridge._save(dest / f"train-{b}.npz", record, record)
        records_by_batch.append(record)
        print("training batch", b, "complete", flush=True)
    repeat = launch(0)
    bridge._save(dest / "repeat.npz", repeat, repeat)
    raw = {
        k: np.stack([x[k] for x in records_by_batch]) for k in (*FIELDS, *bridge.TIMING)
    }
    raw.update({"repeat_" + k: v for k, v in repeat.items()})
    raw.update(meta)
    io.save(dest / "slope.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and output, optionally --preflight")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
