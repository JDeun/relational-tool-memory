"""One process for packed VKQ through all dense GDP outputs, synthetic only."""

import json
import sys
from time import perf_counter_ns

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_head_bench import STEPS, digest, peak, resident
from rtm_repair_memodaydory_head_gdp import grouped
from rtm_repair_memodaydory_model import parallel
from rtm_repair_memodaydory_row_model import rows

LENGTHS = (48, 80)
OPS = ("base", "shared", "packed")
BASE = 984601


def schedule():
    for t in LENGTHS:
        for rep in range(3):
            for i in range(3):
                yield t, rep, (i + rep) % 3


def inputs(t, *, b=8, h=8, n=96, d=64, f=32, m=3):
    c = m * n * f + m * h * d + h * d
    rng = torch.Generator(device="cpu").manual_seed(BASE + t)
    opt = {"generator": rng, "dtype": torch.float32, "device": "cpu"}
    padded = torch.randn(b, t + 3, c, **opt)
    padded[:, :3] = 0
    return (
        padded,
        torch.randn(c, 4, **opt),
        -0.1 * torch.rand(b, t, n, **opt),
        torch.rand(b, t, m, n, **opt),
        (h, d, f),
    )


def operation(op, padded, kernel, logs, beta, shape):
    if op not in OPS:
        raise ValueError(op)
    b, t, m, n = beta.shape
    h, d, f = shape
    conv = (
        rows(padded, kernel)
        if op == "packed"
        else (padded.unfold(1, 4, 1) * kernel).sum(-1)
    )
    v, k, q = F.silu(conv, inplace=True).split((m * n * f, m * h * d, h * d), dim=-1)
    args = q.view(b, t, h, d), k.view(b, t, m, h, d), v.view(b, t, m, n, f), logs, beta
    backend = parallel if op == "base" else grouped
    return torch.cat(
        [backend(*(x[i : i + 2] for x in args)) for i in range(0, b, 2)], dim=0
    )


@torch.inference_mode()
def measure(t, op):
    args = inputs(t)
    elapsed = []
    start = resident()
    before = peak()
    out = operation(op, *args)
    for _ in range(STEPS):
        del out
        begin = perf_counter_ns()
        out = operation(op, *args)
        elapsed.append(perf_counter_ns() - begin)
    end = max(start, before, peak())
    return {
        "t": t,
        "op": op,
        "ns": elapsed,
        "rss": [start, before, end],
        "output": digest(out),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(measure(int(sys.argv[1]), sys.argv[2]), allow_nan=False))
