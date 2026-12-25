"""Recurrent storage lifetime test on a shared, frozen toy readout."""

import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_pullback_run as prev
import torch
from rtm_repair_memodaydory_cut_model import Cut
from rtm_repair_memodaydory_seam_model import Remat
from rtm_repair_memodaydory_seam_trace import LiveStorage

REG = "1061efaca124a79845c854ca611c6b05cda3ca0b"
PARENT = "db9140915e00b39bf339df1d039fd65de968f1ee85d7b193677074e7aa95e937"
SEEDS = tuple(range(986701, 986705))
ORDER = 986799
REPEATS = 3
PLANS = (0, 2)
ARMS = ("base", "signed", "fit1")
PATHS = tuple((method, arm) for method in ("held", "remat") for arm in ARMS)
KINDS = ("float32", "float64")
stack = prev.base.stack


def meta():
    return {
        "registration": REG,
        "parent": PARENT,
        "seeds": list(SEEDS),
        "shuffle": ORDER,
        "dtypes": list(KINDS),
        "plans": [list(prev.PLANS[p]) for p in PLANS],
        "paths": list(map(list, PATHS)),
        "repeats": REPEATS,
        "threads": 1,
        "chunk": 2,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


class Observer:
    watch = None

    def layer(self, x, j, cond=None):
        self.calls.append((j, len(x)))
        if self.watch is not None:
            self.entry[j] = self.watch.current()
            self.spans[j] = self.watch.span
            self.watch.mark()
        return super().layer(x, j, cond)


class Held(Observer, Cut):
    pass


class Rebuilt(Observer, Remat):
    pass


def traced(args):
    net = args[0]
    net.entry = np.zeros(52, np.int64)
    net.spans = np.zeros(53, np.int64)
    try:
        with LiveStorage() as watch:
            net.watch = watch
            fields = prev.selective(*args)
            net.spans[52] = watch.span
            peak = watch.peak
    finally:
        net.watch = None
    return {**fields, "entry": net.entry, "spans": net.spans, "peak": np.int64(peak)}


def measure(cfg, w, examples, plan, t, rng):
    nets = {"held": Held(cfg, w, chunk=2), "remat": Rebuilt(cfg, w, chunk=2)}
    head = prev.base.heads(t, prev.PLANS[plan])
    coeff = prev.base.group(t, "p" + str(plan))

    def args(i, j):
        method, arm = PATHS[j]
        return (
            nets[method],
            examples[i],
            prev.PLANS[plan],
            head,
            coeff["v"],
            coeff["slope"],
            coeff["coefs"],
            arm,
        )

    for j in range(len(PATHS)):
        prev.selective(*args(0, j))
    order = np.empty((REPEATS, len(examples), len(PATHS)), np.int64)
    timing = np.zeros_like(order)
    rows = []
    for rep in range(REPEATS):
        grouped = []
        for i in range(len(examples)):
            order[rep, i] = rng.permutation(len(PATHS))
            records = [None] * len(PATHS)
            for pos in order[rep, i]:
                inp = args(i, pos)
                start = perf_counter_ns()
                result = prev.selective(*inp)
                elapsed = perf_counter_ns() - start
                timing[rep, i, pos] = elapsed
                records[pos] = result
            grouped.append(stack(records))
        rows.append(stack(grouped))
    out = stack(rows)
    out.update(order=order, ns=timing)
    traces = []
    for i in range(len(examples)):
        traces.append(stack([traced(args(i, j)) for j in range(len(PATHS))]))
    out.update({"live_" + k: v for k, v in stack(traces).items()})
    return out


def collect(folder, learn):
    if folder.exists():
        raise FileExistsError(folder)
    prev.verify(learn, [PARENT])
    train = io.load(learn / "learn.json", PARENT)
    folder.mkdir()
    torch.set_num_threads(1)
    data = {}
    rng = np.random.default_rng(ORDER)
    with patch.object(core, "YN", (1, 2)):
        for name in KINDS:
            t = prev.base.group(train, name)
            cfg, w, examples = prev.base.examples(getattr(torch, name), SEEDS)
            for p in PLANS:
                out = measure(cfg, w, examples, p, t, rng)
                data.update({f"{name}_{p}_" + k: v for k, v in out.items()})
                print("finished", name, p, flush=True)
    io.save(folder / "seam.json", meta(), data)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
