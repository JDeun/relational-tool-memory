"""Training A only. Profile each unedited PackedLast batch in a fresh process."""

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
from rtm_repair_memodaydory_site_model import Sites

REG = "0e6fc0483ec3646bfb7721157a98ae747f900ace"
TRAIN = train.TRAIN
LAYERS = tuple(range(52))
ORDER = (*range(8), 0)
KINDS = ("profile", "endpoint")
LENGTHS = ("lengths", "briefLengths")
FIELDS = {
    "profile": ("baseline", "ns", "peak", "profile_margin"),
    "endpoint": ("states", "margin"),
}


def expected():
    return {
        "registration": REG,
        "checkpoint": bridge.core.REV,
        "questions": TRAIN,
        "panel": "training only",
        "runtime": "PackedLast",
        "backend": "cpu",
        "dtype": "float32",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "repeat": 0,
        "batchOrder": list(ORDER),
        "childOrder": list(KINDS),
        "checkpoints": [*LAYERS, "return"],
        "margin": "Yes minus No",
    }


class Profile(Sites):
    """The inherited passive layer-42 read remains common to both children."""

    def _sample(self, j):
        if j != self._next or not 0 <= j <= 52:
            raise RuntimeError("Out-of-order physical layer or incomplete forward")
        self._ns[j] = perf_counter_ns() - self._start
        self._peak[j] = max(
            self._baseline, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
        self._next += 1

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        self._sample(j)
        return out

    def measure(self, batch):
        self._next = 0
        self._ns = np.zeros(53, np.int64)
        self._peak = np.zeros(53, np.int64)
        self._baseline = bridge.rss()
        self._start = perf_counter_ns()
        ids, loc, marks = train.compact(*batch)
        margin, trace = self.sites(ids, loc, ())
        self._sample(52)
        if trace:
            raise RuntimeError("Unexpected endpoint capture during profiling")
        return (
            loc,
            marks,
            {
                "baseline": np.asarray(self._baseline, np.int64),
                "ns": self._ns,
                "peak": self._peak,
                "profile_margin": margin.numpy(),
            },
        )


@torch.no_grad()
def worker(net, batch, path):
    torch.set_num_threads(6)
    if isinstance(net, Profile):
        loc, marks, data = net.measure(batch)
    else:
        ids, loc, marks = train.compact(*batch)
        margin, trace = net.sites(ids, loc, LAYERS)
        data = {
            "states": torch.stack([trace[j] for j in LAYERS]).numpy(),
            "margin": margin.numpy(),
        }
    data.update(lengths=(marks[:, 0] + 1).numpy(), briefLengths=(loc[:, 0] + 1).numpy())
    bridge._save(path, data, data)


def validate(data, meta, b, kind, width=3072):
    if kind not in KINDS or set(data) != {*FIELDS[kind], *LENGTHS}:
        raise ValueError("Missing or extra capture field")
    for k, ref in (
        ("lengths", meta["lengths"][1, b]),
        ("briefLengths", meta["briefLengths"][b]),
    ):
        if data[k].shape != (8,) or data[k].dtype != np.int64 or (data[k] <= 0).any():
            raise ValueError("Invalid token lengths")
        bridge.same(data[k], ref, k)
    for k in FIELDS[kind]:
        x = data[k]
        if k in ("baseline", "ns", "peak"):
            shape = () if k == "baseline" else (53,)
            if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
                raise ValueError(f"Invalid measurement {k}")
        else:
            shape = (52, 8, width) if k == "states" else (8,)
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"Invalid read {k}")
    if kind == "profile" and (
        (np.diff(data["ns"]) <= 0).any()
        or (np.diff(data["peak"]) < 0).any()
        or data["peak"][0] < data["baseline"]
    ):
        raise ValueError("Invalid cumulative resource measurements")


def aggregate(dest, meta, width=3072):
    # Only materialize endpoint arrays in the parent after the final fork.
    # Leave prediction and replay comparisons to post-seal host verification.
    result = {k: [] for k in (*LENGTHS, *FIELDS["profile"], *FIELDS["endpoint"])}
    for i, b in enumerate(ORDER):
        for kind in KINDS:
            with np.load(dest / f"{kind}-{i}.npz", allow_pickle=False) as f:
                data = dict(f)
            validate(data, meta, b, kind, width)
            if kind == "profile":
                for k in LENGTHS:
                    result[k].append(data[k])
            for k in FIELDS[kind]:
                result[k].append(data[k])
    return {k: np.stack(rows) for k, rows in result.items()}


def main(path, dest, preflight=False):
    tokenizer, tok, marks, spans, records, meta = train.inputs(path, dest, TRAIN)
    if preflight:
        return
    if sys.platform != "linux":
        raise RuntimeError("Linux process RSS units required")
    net = Sites.load(path, chunk=2)
    profile = Profile(net.c, net.w, backend=net.backend, chunk=net.chunk)
    ctx = mp.get_context("fork")
    for i, b in enumerate(ORDER):
        batch = tokenizer, tok[b], marks[b], spans[b], records[b]
        for kind, reader in zip(KINDS, (profile, net), strict=True):
            target = dest / f"{kind}-{i}.npz"
            child = ctx.Process(target=worker, args=(reader, batch, target))
            child.start()
            child.join()
            if child.exitcode or not target.is_file():
                raise RuntimeError(f"Child failed at index {i}, batch {b}, {kind}")
            print("completed", i, b, kind, flush=True)
    io.save(
        dest / "sites.json",
        {**expected(), "torch": str(torch.__version__)},
        aggregate(dest, meta),
    )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--preflight"]):
        raise SystemExit("Expect checkpoint and output, optionally --preflight")
    main(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
