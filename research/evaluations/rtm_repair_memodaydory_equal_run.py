"""Same-measurement intervention versus conventional Dory and score pooling."""

import multiprocessing as mp
import os
import re
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_unit_run as unit
import torch
from rtm_repair_memodaydory_boundwrite_run import parameters as bw_params
from rtm_repair_memodaydory_contrast_model import amplify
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

REG = "d20d2049686575b864ac5698ee61094845bb5909"
QUESTIONS = "f9c40683ed263045bfe09e0b4ab7a1f4cad888fddc406dd4db30388b06262c92"
FROZEN = unit.FROZEN
WRITES = ("immediate", "late", "plain", "readout", "tailPlain", "tailBound")
ARMS = (
    unit.ARMS[0],
    *unit.ARMS[11:],
    *("shared_" + tag for tag in WRITES),
    "shared_directMean",
    "shared_immediateMean",
)
DIRECT = (1, 2, 8, 9, 10, 11, 16, 17, 18)
HELD = (6, 7, 8, 9, 12, 13, 14, 15, 16, 17)
VECTORS = (4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17)
ISOLATED = tuple(range(2, 20))
SOURCES = (0, *unit.SOURCES[:11], 6, 6, 0, 6, 0, 5, 5, 6)
POLICIES = (*unit.POLICIES[:10], *WRITES, "tailBoundMean", "gatedMean")
REPORT = re.compile(r"(?<![\w.+−-])([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z])")


def match(records):
    if len(records) != 4:
        raise ValueError("Require four pairs of reports")
    mask = []
    for question, a, b in records:
        q = normalize(question)
        if q == question:
            mask.append(False)
            continue
        target = REPORT.search(q)
        if target is None:
            raise ValueError("Expected a normalized question")
        numbers = []
        for text in (a, b):
            item = REPORT.search(text)
            if (
                item is None
                or item[2] != target[2]
                or any(c.isdigit() for c in text[: item.start()] + text[item.end() :])
            ):
                raise ValueError("Require exactly one quantity in the requested unit")
            numbers.append(item[1])
        mask.append(numbers[0] == numbers[1])
    return torch.tensor(mask, dtype=torch.bool, device="cpu")


def average(scores, shared):
    values = scores.reshape(4, 2)
    return torch.where(
        shared[:, None], values.mean(1, keepdim=True), values
    ).reshape_as(scores)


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
        "order_seed": 979302,
        "layer": Equal.LAYER,
        "policies": list(POLICIES),
        "isolated": list(ISOLATED),
        "diag": ["probe", "signedGate", "cap", "length", "written", "fraction"],
        "vectorArms": list(VECTORS),
        "heldArms": list(HELD),
        "lateAfter": 50,
        "matchingArms": list(range(12, 20)),
        "scoreSources": list(SOURCES),
    }


def schedule():
    rng = np.random.default_rng(979302)
    return np.stack([rng.permutation(len(ARMS)) for _ in range(8)])


@torch.no_grad()
def measure(net, tokens, marks, spans, j, params, file, tokenizer, records):
    torch.set_num_threads(6)
    baseline = rss()
    start = perf_counter_ns()
    if j:
        questions = tuple(row[0] for row in records)
        tokens, marks = retokenize(tokenizer, questions, tokens, marks)
    if j >= 12:
        shared = match(records)
    if j not in ISOLATED:
        scores = prior_apply(net, tokens, marks, "base", params)
    else:
        ids, loc = select(tokens, marks, spans)
        if 12 <= j <= 17:
            scores, delta, diag, h42 = net.equal(
                ids, loc, WRITES[j - 12], params, shared
            )
        elif j in HELD or j == 18:
            policy = "tailBound" if j == 18 else POLICIES[j - 2]
            scores, delta, diag, h42 = net.holdback(ids, loc, policy, params)
        else:
            policy = "gated" if j == 19 else POLICIES[j - 2]
            scores, delta, diag = net.isolate(ids, loc, policy, params)
        if j == 11:
            scores = amplify(scores)
        if j in (18, 19):
            scores = average(scores, shared)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    extra = {"lengths": (marks[:, 0] + 1).numpy()}
    if j >= 12:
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
    shared = np.stack([match(block).numpy() for block in records])
    normalized = np.asarray(
        [(normalize(str(question)), str(a), str(b)) for question, a, b in text]
    )
    numeric = (text[:, 0] != normalized[:, 0]).reshape(8, 4)
    if numeric.sum() != 16 or shared.sum() != 8 or (shared & ~numeric).any():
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
                if j >= 12 and not np.array_equal(record["shared"], shared[b]):
                    raise ValueError("Measured membership changed")
                for key, target in raw.items():
                    target[j, b] = record[key]
                if not np.array_equal(record["lengths"], lengths[int(j > 0), b]):
                    raise ValueError("Measured and verified prompt lengths differ")
                if j in ISOLATED and not np.array_equal(
                    record["isolatedLengths"], isolated_lengths[int(j > 0), b]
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
        shared=shared,
        order=order,
        position=position,
        spans=spans.numpy(),
    )
    if any(not np.isfinite(a).all() for a in raw.values()):
        raise ValueError("Nonfinite output")
    io.save(dest / "equal.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expected checkpoint destination [--preflight]")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
