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
import rtm_repair_memodaydory_slope_run as train
import torch
from rtm_repair_memodaydory_slope_write import Writer

REG = "ef56423290258d052c8a33a01bd95d6b9368d6e6"
PARAMS = "a719bb751cba67277fb1efa5d7295c3f81f99e07819221e6ede610b01919bcf7"
ARMS = (
    "base",
    "rule",
    "learned",
    "plain",
    "average",
    "proxy",
    "vote",
    "reverse",
    "zero",
    "early",
    "nearCategorySmallPlus",
)
DIRECT = (0, 3, 4, 5, 6, 8, 9, 10)
REPEATS = 3
SEED = 984202
CAPTURES = {**bridge.CAPTURES, "amplitude": (8,)}
TIMING = bridge.TIMING


def expected():
    return {
        "registration": REG,
        "training": train.REG,
        "checkpoint": bridge.core.REV,
        "questions": train.DEV,
        "weight": bridge.WEIGHT,
        "params": PARAMS,
        "arms": list(ARMS),
        "direct": list(DIRECT),
        "order_seed": SEED,
        "backend": "cpu",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "layer": 42,
        "repeats": REPEATS,
        "threshold": 0.25,
        "offset": 0.4,
        "radius": 0.05,
        "repeatParity": sorted(CAPTURES),
    }


def schedule():
    rng = np.random.default_rng(SEED)
    return np.array(
        [[rng.permutation(len(ARMS)) for _ in range(8)] for _ in range(REPEATS)]
    )


def weights(folder):
    heads = []
    for name, digest, shapes in (
        ("readout.npz", bridge.WEIGHT, {"relation": (6146,), "orientation": (3073,)}),
        ("params.npz", PARAMS, {"vector": (3072,), "direct": (3072,), "mean": ()}),
    ):
        path = folder / name
        if io.sha(path) != digest:
            raise ValueError(f"Changed {name}")
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(shapes):
                raise ValueError(f"Unexpected keys in {name}")
            for k, shape in shapes.items():
                x = f[k]
                if (
                    x.dtype != np.float32
                    or x.shape != shape
                    or not np.isfinite(x).all()
                ):
                    raise ValueError(f"Invalid {k}")
                heads.append(torch.from_numpy(x))
    if abs(float(heads[2].double().norm()) - 1) > 2e-7:
        raise ValueError("Non-unit vector")
    return tuple(heads)


def route(net, ids, loc, j, heads, records, extra):
    if j in (0, 1, 10):
        result = bridge.full(net, ids, loc, 11 if j == 10 else j, records, extra)
        result["amplitude"] = torch.zeros_like(result["final"])
        return result
    if j == 9:
        record = net.bridge(ids, loc, *heads[:2], "plain")
        result = dict(
            zip(
                (
                    "bits",
                    "strong",
                    "sent",
                    "orientation",
                    "raw",
                    "gate",
                    "h42",
                    "delta",
                    "tail",
                    "final",
                ),
                record[:-1],
                strict=True,
            )
        )
        result["amplitude"] = torch.zeros_like(result["final"])
        return result
    if j not in range(2, 9):
        raise ValueError("Invalid arm")
    final, h, d, r, g, t, o, a = net.write(ids, loc, *heads, ARMS[j])
    bits = final > 0
    return {
        "final": final,
        "h42": h,
        "delta": d,
        "raw": r,
        "gate": g,
        "tail": t,
        "orientation": o,
        "amplitude": a,
        "bits": bits,
        "strong": torch.zeros_like(bits),
        "sent": torch.zeros_like(bits),
    }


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
    bridge.validate(record, meta, b, 11 if j == 10 else j, False)
    a = record["amplitude"]
    if (
        a.shape != (8,)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        or (j in (0, 1, 8, 9, 10) and a.any())
    ):
        raise ValueError("Invalid amplitude")


def main(path, dest, preflight=False):
    tokenizer, tok, marks, spans, records, meta = train.inputs(path, dest, train.DEV)
    heads = weights(dest.parent)
    if preflight:
        return
    net = Writer.load(path, chunk=2)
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
            k: np.empty((len(ARMS), 8, *shape), bridge.capture_type(k))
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
    io.save(dest / "devrun.json", {**expected(), "torch": str(torch.__version__)}, raw)


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and output, optionally --preflight")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
