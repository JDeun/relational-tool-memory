"""Blind, single-runtime comparison of layer-42 writes and scalar alternatives."""

import multiprocessing as mp
import resource
import sys
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_bridge_run as bridge
import rtm_repair_memodaydory_slope_eval as slope
import rtm_repair_memodaydory_slope_run as train
import torch
from rtm_repair_memodaydory_flow_model import Flow

REG = "f8adce34a93e9fb9fce1f434be8f0f45103a7369"
QUESTIONS = "01ac73070730b7936e4dfd1139ea234514abc8669a32e24f22842367fdcd6030"
ARMS = (
    *slope.ARMS,
    "softLearned",
    "softScalar",
    "softAverage",
    "softProxy",
    "softReverse",
    "softErase",
    "softFull",
    "hardLearned",
)
MODES = ("learned", "scalar", "average", "proxy", "reverse", "erase", "full", "hard")
DIRECT = (*slope.DIRECT, 12, 13, 14, 16)
REPEATS = 3
SEED = 985102
CAPTURES = {
    **slope.CAPTURES,
    "post": (8, 3072),
    "score": (8,),
    "soft": (4,),
    "change": (8,),
    "pending": (8,),
}
TIMING = bridge.TIMING


def expected():
    return {
        **slope.expected(),
        "registration": REG,
        "questions": QUESTIONS,
        "arms": list(ARMS),
        "direct": list(DIRECT),
        "order_seed": SEED,
        "repeatParity": sorted(CAPTURES),
        "runtime": "PackedLast",
        "candidate": 11,
    }


def capture_type(key):
    return np.bool_ if key == "pending" else bridge.capture_type(key)


def schedule():
    rng = np.random.default_rng(SEED)
    return np.array(
        [[rng.permutation(len(ARMS)) for _ in range(8)] for _ in range(REPEATS)]
    )


def route(net, ids, loc, j, heads, records, extra):
    if j in range(11):
        return slope.route(net, ids, loc, j, heads, records, extra)
    if j not in range(11, len(ARMS)):
        raise ValueError("Invalid flow route")
    result = net.flow(ids, loc, heads, MODES[j - 11])
    result["h42"] = result.pop("h")
    result["orientation"] = result.pop("pre")
    return result


@torch.no_grad()
def worker(net, stream, batch, j, heads):
    torch.set_num_threads(6)
    extra = {}
    baseline = bridge.rss()
    start = perf_counter_ns()
    ids, loc, marks = train.compact(*batch)
    result = route(net, ids, loc, j, heads, batch[-1], extra)
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if j < 11:
        result.update(
            post=result["h42"] + result["delta"],
            score=result["orientation"],
            soft=result["gate"],
            change=result["final"] - result["tail"],
            pending=~(result["strong"] | result["sent"]),
        )
    if result.keys() != CAPTURES.keys():
        raise ValueError("Unexpected flow fields")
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


def validate(record, meta, b, j):
    if j < 11:
        slope.validate(record, meta, b, j)
    else:
        bridge.validate(record, meta, b, 2, False)
    for k, shape in CAPTURES.items():
        x = record[k]
        if x.shape != shape or x.dtype != capture_type(k) or not np.isfinite(x).all():
            raise ValueError(f"Invalid flow capture {k}")


def main(path, dest, preflight=False):
    tokenizer, tok, marks, spans, records, meta = train.inputs(path, dest, QUESTIONS)
    heads = slope.weights(dest.parent)
    if preflight:
        return
    net = Flow.load(path, chunk=2)
    ctx = mp.get_context("fork")

    def launch(b, j):
        batch = (tokenizer, tok[b], marks[b], spans[b], records[b])
        with TemporaryFile(dir=dest) as stream:
            child = ctx.Process(target=worker, args=(net, stream, batch, j, heads))
            child.start()
            child.join()
            if child.exitcode:
                raise RuntimeError(f"Failed batch {b} arm {j}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as f:
                record = dict(f)
        validate(record, meta, b, j)
        return record

    warm = launch(0, 0)
    bridge._save(dest / "warm.npz", warm, CAPTURES)
    order = schedule()
    raw = {k: np.empty((REPEATS, len(ARMS), 8), np.int64) for k in TIMING}
    raw.update(
        {
            k: np.empty((len(ARMS), 8, *shape), capture_type(k))
            for k, shape in CAPTURES.items()
        }
    )
    for buffer in raw.values():
        buffer.fill(0)
    for r, run in enumerate(order):
        for b, perm in enumerate(run):
            for j in perm.tolist():
                record = launch(b, j)
                for k in TIMING:
                    raw[k][r, j, b] = record[k]
                for k in CAPTURES:
                    if r:
                        bridge.same(record[k], raw[k][j, b], k)
                    else:
                        if j == 0 and b == 0:
                            bridge.same(record[k], warm[k], k)
                        raw[k][j, b] = record[k]
                bridge._save(
                    dest / f"batch-{r}-{b}-{j}.npz", record, TIMING if r else record
                )
                print("completed", r, b, j, flush=True)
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
    io.save(dest / "flow.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and output, optionally --preflight")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
