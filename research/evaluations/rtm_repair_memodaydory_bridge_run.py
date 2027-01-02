"""Blind, repeated CPU comparison of matched early reads and layer-42 writes."""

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
from rtm_repair_memodaydory_bridge_model import Bridge
from rtm_repair_memodaydory_digit_run import proximity
from rtm_repair_memodaydory_isolate_tokens import select
from rtm_repair_memodaydory_pilot import rss
from rtm_repair_memodaydory_recall_model import Recall
from rtm_repair_memodaydory_recall_run import TIMING, _inputs, _save
from rtm_repair_memodaydory_suffix_phase import PHASES
from rtm_repair_memodaydory_toggle_model import signal
from rtm_repair_memodaydory_unit_tokens import normalize, retokenize

REG = "8f4aea2c128dd58b876d9d1860272998aadf3b8d"
QUESTIONS = "5c7885419d44e7f11c2f900e34d8b90154a729ce29482395ddaf3a11acfbe13a"
WEIGHT = "779114ea64f7b8f6cca738f764b5308c35bae3718044fa78877c69b1af4c3c82"
ARMS = (
    "base",
    "rule",
    "learned",
    "plain",
    "direct",
    "contrast",
    "reverse",
    "zero",
    "orientation",
    "legacy",
    "categorySmallPlus",
    "nearCategorySmallPlus",
)
DIRECT = (0, 3, 4, 5, 7, 8, 10, 11)
PROFILE = (0, 2, 3)
FIELDS = ("rows", "ns", "rss", "peak")
SEED = 981202
REPEATS = 3
FLAGS = ("bits", "strong", "sent")
CAPTURES = {
    **{k: (8,) for k in (*FLAGS, "orientation", "tail", "final")},
    "raw": (4,),
    "gate": (4,),
    "h42": (8, 3072),
    "delta": (8, 3072),
}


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
        "layer": Bridge.LAYER,
        "repeats": REPEATS,
        "threshold": 0.25,
        "offset": 0.4,
        "leanParity": ["final", "h42"],
        "phaseArms": list(PROFILE),
        "phaseNames": list(PHASES),
        "phaseFields": list(FIELDS),
        "direct": list(DIRECT),
        "repeatParity": sorted(CAPTURES),
    }


def schedule():
    rng = np.random.default_rng(SEED)
    return np.array(
        [[rng.permutation(len(ARMS)) for _ in range(8)] for _ in range(REPEATS)]
    )


def diagnostics(report):
    out = np.full((len(PHASES), 4), -1, dtype=np.int64)
    for name, sample in report.items():
        out[PHASES.index(name)] = [sample[key] for key in FIELDS]
    return out


def full(net, ids, loc, j, records, extra):
    weight = None
    if j in (1, 11):
        grouped = equal.match(records)
        if j == 1:
            weight = grouped
        else:
            grouped = grouped | proximity(records)[0]
        extra["grouped"] = grouped.numpy()
    if j in (10, 11):
        numeric = torch.tensor(
            [normalize(q) != q for q, _, _ in records], dtype=torch.bool
        )
        enable = signal(records) & ~numeric
        extra["enable"] = enable.numpy()
    final, h42, delta, raw, gate, tail = net.recall(
        ids, loc, weight, "rule" if j == 1 else "base"
    )
    if j in (10, 11):
        final = torch.where(enable.repeat_interleave(2), final + 0.4, final)
    if j == 11:
        final = equal.average(final, grouped)
    bits = final > 0
    return {
        "bits": bits,
        "strong": torch.zeros_like(bits),
        "sent": torch.zeros_like(bits),
        "orientation": torch.zeros_like(final),
        "raw": raw,
        "gate": gate,
        "h42": h42,
        "delta": delta,
        "tail": tail,
        "final": final,
    }


@torch.no_grad()
def measure(
    net, tokens, marks, spans, j, weight, theta, stream, tokenizer, records, profile
):
    torch.set_num_threads(6)
    extra = {}
    baseline = rss()
    start = perf_counter_ns()
    questions = tuple(row[0] for row in records)
    tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    ids, loc = select(tokens, marks, spans)
    ids, loc = brief.augment(tokenizer, records, ids, loc)
    report = None
    if profile and j == 0:
        keep, tail, report = net.phase(
            ids, loc, None, "base", lambda h: torch.ones(8, dtype=torch.bool)
        )
        if not torch.equal(keep, torch.arange(8)):
            raise ValueError("Expected complete baseline")
        result = {"bits": tail > 0, "final": tail, "tail": tail}
    elif j in (0, 1, 10, 11):
        result = full(net, ids, loc, j, records, extra)
    else:
        bits, strong, sent, o, r, g, h, d, t, f, report = net.bridge(
            ids, loc, weight, theta, ARMS[j], profile=profile
        )
        result = {
            "bits": bits,
            "strong": strong,
            "sent": sent,
            "orientation": o,
            "raw": r,
            "gate": g,
            "h42": h,
            "delta": d,
            "tail": t,
            "final": f,
        }
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if profile:
        extra["phase"] = diagnostics(report)
    np.savez(
        stream,
        **{k: v.numpy() for k, v in result.items()},
        lengths=(marks[:, 0] + 1).numpy(),
        briefLengths=(loc[:, 0] + 1).numpy(),
        ns=elapsed,
        peak=peak,
        baseline=baseline,
        **extra,
    )
    stream.flush()


def capture_type(key):
    return np.bool_ if key in FLAGS else np.float32


def validate(record, meta, b, j, profile):
    for key, shape in CAPTURES.items():
        if profile and j == 0 and key not in ("bits", "final", "tail"):
            continue
        value = record[key]
        if (
            value.shape != shape
            or value.dtype != capture_type(key)
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid capture {key}")
    for key in TIMING:
        if record[key].shape != () or record[key].dtype != np.int64 or record[key] <= 0:
            raise ValueError(f"Invalid timing {key}")
    if record["peak"] < record["baseline"]:
        raise ValueError("Peak below baseline")
    checks = {"lengths": meta["lengths"][1, b], "briefLengths": meta["briefLengths"][b]}
    if j in (10, 11):
        checks["enable"] = meta["signal"][b] & ~meta["numeric"][b]
    if j in (1, 11):
        shared = meta["shared"][b]
        checks["grouped"] = shared if j == 1 else shared | meta["near"][b]
    for key, expected_value in checks.items():
        if not np.array_equal(record[key], expected_value):
            raise ValueError(f"Measured input differs at {key}")


def same(a, b, key):
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise ValueError(f"Bit mismatch in {key}")


def main(path, dest, preflight=False):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU-only and fresh output required")
    torch.set_num_threads(1)
    q, w = dest.parent / "questions.npz", dest.parent / "readout.npz"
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
        if set(file.files) != {"relation", "orientation"}:
            raise ValueError("Expected just two heads")
        v, theta = file["relation"], file["orientation"]
        for vec, size in ((v, 6146), (theta, 3073)):
            if (
                vec.shape != (size,)
                or vec.dtype != np.float32
                or not np.isfinite(vec).all()
            ):
                raise ValueError("Invalid readout")
        weight, theta = torch.from_numpy(v), torch.from_numpy(theta)
    for name, digest in core.HASHES.items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed checkpoint file {name}")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok, marks, spans, records, meta = _inputs(path, tokenizer, text)
    print("CPU 1 loop", tok.shape, QUESTIONS, WEIGHT, core.REV, flush=True)
    if preflight:
        return

    net = Bridge.load(path, chunk=2)
    compact = Recall(net.c, net.w, backend=net.backend, chunk=net.chunk)
    ctx = mp.get_context("fork")

    def launch(reader, b, j, profile=False):
        with TemporaryFile(dir=dest) as stream:
            child = ctx.Process(
                target=measure,
                args=(
                    reader,
                    tok[b],
                    marks[b],
                    spans[b],
                    j,
                    weight,
                    theta,
                    stream,
                    tokenizer,
                    records[b],
                    profile,
                ),
            )
            child.start()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"Failed batch {b} arm {j}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                record = dict(archive)
        validate(record, meta, b, j, profile)
        return record

    warm = launch(net, 0, 0)
    reference = launch(compact, 0, 0)
    parity = ("final", "h42")
    for key in parity:
        same(warm[key], reference[key], key)
    _save(dest / "warm.npz", warm, parity)
    _save(dest / "reference.npz", reference, parity)
    del warm, reference

    order = schedule()
    raw = {k: np.empty((REPEATS, len(ARMS), 8), np.int64) for k in TIMING}
    raw.update(
        {
            k: np.empty((len(ARMS), 8, *shape), capture_type(k))
            for k, shape in CAPTURES.items()
        }
    )
    raw["phase"] = np.full((len(PROFILE), 8, len(PHASES), 4), -1, np.int64)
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
                        same(record[key], raw[key][j, b], key)
                    else:
                        raw[key][j, b] = record[key]
                _save(dest / f"batch-{r}-{b}-{j}.npz", record, TIMING if r else record)
                print(r, b, ARMS[j], round(int(record["ns"]) / 1e9, 4), flush=True)

    for b in range(8):
        for i, j in enumerate(PROFILE):
            record = launch(net, b, j, True)
            for key in CAPTURES if j else ("bits", "tail", "final"):
                same(record[key], raw[key][j, b], key)
            raw["phase"][i, b] = record["phase"]
            _save(dest / f"phase-{b}-{j}.npz", record, ("phase",))
            print("phase", b, ARMS[j], flush=True)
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
    io.save(dest / "bridge.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
