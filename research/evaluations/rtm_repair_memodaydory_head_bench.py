"""One process, one synthetic CPU operation. No checkpoints or task data."""

import ctypes
import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import torch
from rtm_repair_memodaydory_head_conv import convolve
from rtm_repair_memodaydory_head_gdp import grouped
from rtm_repair_memodaydory_model import parallel

LENGTHS = (32, 64)
OPS = ("parallel", "grouped", "last", "unfold", "tap")
BASE = 984401
REPS = 3
STEPS = 9


def schedule():
    for size, t in enumerate(LENGTHS):
        for rep in range(REPS):
            conv = (4, 3) if (size + rep) % 2 else (3, 4)
            for op in (*[(i + rep) % 3 for i in range(3)], *conv):
                yield t, rep, op


def resident():
    if sys.platform == "darwin":
        lib = ctypes.CDLL(None)
        task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
        info = (ctypes.c_uint64 * 6)()
        count = ctypes.c_uint32(12)
        # mach_task_basic_info: virtual_size, resident_size, ...
        if (
            lib.task_info(task, 20, ctypes.byref(info), ctypes.byref(count))
            or count.value != 12
        ):
            raise OSError("MACH_TASK_BASIC_INFO")
        return int(info[1])
    if sys.platform.startswith("linux"):
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
    raise OSError(sys.platform)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def inputs(t, op):
    rng = torch.Generator(device="cpu").manual_seed(BASE + t)
    opt = {"generator": rng, "device": "cpu", "dtype": torch.float32}
    if op in ("unfold", "tap"):
        padded = torch.randn(8, t + 3, 11264, **opt)
        padded[:, :3] = 0
        kernel = torch.randn(11264, 4, **opt)
        return padded, kernel
    if op not in OPS:
        raise ValueError(op)
    return (
        torch.randn(2, t, 8, 64, **opt),
        torch.randn(2, t, 3, 8, 64, **opt),
        torch.randn(2, t, 3, 96, 32, **opt),
        -0.1 * torch.rand(2, t, 96, **opt),
        torch.rand(2, t, 3, 96, **opt),
        torch.full((2,), t - 1, dtype=torch.long),
    )


def operation(op, args):
    if op == "parallel":
        return parallel(*args[:5])
    if op in ("grouped", "last"):
        return grouped(*args[:5], last=args[-1] if op == "last" else None)
    if op == "unfold":
        return (args[0].unfold(1, 4, 1) * args[1]).sum(-1)
    if op == "tap":
        return convolve(*args)
    raise ValueError(op)


def digest(out):
    return hashlib.sha256(out.numpy().tobytes(order="C")).hexdigest()


@torch.inference_mode()
def measure(t, op):
    args = inputs(t, op)
    elapsed = []
    start = resident()
    before = peak()
    out = operation(op, args)
    for _ in range(STEPS):
        del out
        begin = perf_counter_ns()
        out = operation(op, args)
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
