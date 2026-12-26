"""One preregistered, CPU-only forward sweep using scenario-held-out coefficients."""

import multiprocessing as mp
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_bridge_run as bridge
import rtm_repair_memodaydory_slope_run as train
import torch
from rtm_repair_memodaydory_field_forward import ARMS, PLANS, forward
from rtm_repair_memodaydory_field_model import Field

REG = "60b025b4a1be0b1b2851c96bca77c39f07103d16"
PARAMS = "4ef696528de232632b135e6c9ec92a5e5f80e3522a43000118a00c9e3b69ae64"
SEED = 986901
TIMING = ("ns", "peak", "baseline")


def expected():
    return {
        "registration": REG,
        "questions": train.TRAIN,
        "params": PARAMS,
        "checkpoint": bridge.core.REV,
        "plans": list(map(list, PLANS)),
        "arms": list(ARMS),
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "runtime": "PackedLast + Field",
        "panel": "training A only",
        "backend": "cpu",
        "dtype": "float32",
        "readout": "float64",
        "orderSeed": SEED,
        "warm": [0, 0, 0],
        "axes": ["plan", "arm", "batch"],
        "threshold": 0.25,
    }


def order():
    rng = np.random.default_rng(SEED)
    return np.stack([rng.permutation(16) for _ in range(8)])


def paths():
    yield "warm", 0, 0, 0
    for b, slots in enumerate(order()):
        for slot in slots:
            p, a = divmod(int(slot), 8)
            yield f"batch-{p}-{b}-{a}", p, b, a


def load_params(folder, width=3072):
    path = folder / "params.npz"
    if io.sha(path) != PARAMS:
        raise ValueError("Changed coefficients")
    with np.load(path, allow_pickle=False) as f:
        params = dict(f)
    sizes = {
        "level": width,
        "trend": width,
        "late": width,
        "relation": 2 * width,
        "scales": 3,
    }
    if (
        set(params) != set(sizes)
        or any(
            x.dtype != np.float64
            or x.shape != (2, 8, 4, sizes[k])
            or not np.isfinite(x).all()
            for k, x in params.items()
        )
        or (params["scales"] < 0).any()
    ):
        raise ValueError("Invalid coefficients")
    return params


def spec(width):
    return {
        **{
            k: (np.float32, (8, width))
            for k in ("earlier", "source", "delta", "post", "exit")
        },
        **{
            k: (np.float64, (8,))
            for k in (
                "level",
                "trend",
                "message",
                "amplitude",
                "joint",
                "score",
                "final",
            )
        },
        "relation": (np.float64, (4,)),
        "pending": (np.bool_, (8,)),
        "bits": (np.bool_, (8,)),
        "tail": (np.float32, (8,)),
        **{k: (np.int64, (8,)) for k in ("lengths", "briefLengths")},
        **{k: (np.int64, ()) for k in TIMING},
    }


def validate(record, meta, b, width):
    fields = spec(width)
    if set(record) != set(fields):
        raise ValueError("Missing or unexpected measurements")
    for k, (dtype, shape) in fields.items():
        x = record[k]
        if x.dtype != dtype or x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Malformed output: " + k)
    for k, want in (
        ("lengths", meta["lengths"][1, b]),
        ("briefLengths", meta["briefLengths"][b]),
    ):
        if not np.array_equal(record[k], want) or (record[k] <= 0).any():
            raise ValueError("Unexpected token count")
    if any(record[k] <= 0 for k in TIMING) or record["peak"] < record["baseline"]:
        raise ValueError("Unexpected timing or RSS")


def aggregate(dest, meta, width=3072):
    out = {
        k: np.empty((2, 8, 8, *shape), dtype)
        for k, (dtype, shape) in spec(width).items()
    }
    for name, p, b, a in paths():
        with np.load(dest / (name + ".npz"), allow_pickle=False) as f:
            data = dict(f)
        validate(data, meta, b, width)
        if name != "warm":
            for k, v in data.items():
                out[k][p, a, b] = v
    return {**out, "order": order()}


@torch.no_grad()
def worker(net, path, batch, params, p, a):
    torch.set_num_threads(6)
    baseline = bridge.rss()
    start = perf_counter_ns()
    ids, loc, marks = train.compact(*batch)
    record = forward(net, ids, loc, PLANS[p], params, ARMS[a])
    elapsed = perf_counter_ns() - start
    peak = max(baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    record.update(
        lengths=marks[:, 0].numpy() + 1,
        briefLengths=loc[:, 0].numpy() + 1,
        ns=np.int64(elapsed),
        baseline=np.int64(baseline),
        peak=np.int64(peak),
    )
    bridge._save(path, record, record)


def main(checkpoint, dest, preflight):
    tokenizer, tok, marks, spans, records, meta = train.inputs(
        checkpoint, dest, train.TRAIN
    )
    params = load_params(dest.parent)
    if preflight:
        return
    if sys.platform != "linux":
        raise RuntimeError("Linux CPU RSS required")
    net = Field.load(checkpoint, chunk=2)
    ctx = mp.get_context("fork")
    for name, p, b, a in paths():
        path = dest / (name + ".npz")
        batch = tokenizer, tok[b], marks[b], spans[b], records[b]
        weights = {k: v[p, b] for k, v in params.items()}
        child = ctx.Process(target=worker, args=(net, path, batch, weights, p, a))
        child.start()
        child.join()
        if child.exitcode or not path.is_file():
            raise RuntimeError("Child failed at " + name)
        print("completed", name, flush=True)
    io.save(
        dest / "pass.json",
        {**expected(), "torch": str(torch.__version__)},
        aggregate(dest, meta),
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--preflight"]):
        raise ValueError("Expected checkpoint, empty output and optional --preflight")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
