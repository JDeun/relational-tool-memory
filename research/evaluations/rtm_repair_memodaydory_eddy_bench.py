"""One synthetic binding correction. No model, dataset or network dependency."""

import ctypes
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

METHODS = ("matrix", "forward", "reverse")
SEEDS = (992411, 992412, 992413)
ROUNDS = 11


def resident():
    if sys.platform == "darwin":
        lib = ctypes.CDLL(None)
        task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
        info = (ctypes.c_uint64 * 6)()
        n = ctypes.c_uint32(12)
        if (
            lib.task_info(task, 20, ctypes.byref(info), ctypes.byref(n))
            or n.value != 12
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


def schedule():
    for r, seed in enumerate(SEEDS):
        for col in range(3):
            yield seed, METHODS[(r + col) % 3]


def inputs(seed, n=256, t=12, d=64, f=32):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, dtype=torch.float32, generator=rng)

    def normal(*shape):
        return torch.randn(*shape, dtype=torch.float32, generator=rng)

    def unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    return (
        unit(normal(n, d)),
        rand(n, 1),
        normal(n, f),
        unit(normal(t, 3, n, d)),
        rand(t, 3, n, 1),
        0.9 + 0.1 * rand(t, n, 1),
        unit(normal(n, d)),
        unit(normal(n, f)),
    )


def matrix(k, b, dv, keys, gates, decay, q, _axis):
    x = (k * b).unsqueeze(-1) * dv.unsqueeze(1)
    for ks, bs, discount in zip(keys, gates, decay, strict=True):
        x.mul_(discount.unsqueeze(-1))
        for key, beta in zip(ks, bs, strict=True):
            projection = torch.bmm(key[:, None], x)
            x.baddbmm_(
                key.unsqueeze(-1), projection.mul_(beta.unsqueeze(-1)), alpha=-1.0
            )
    return torch.bmm(q[:, None], x).squeeze(1) / math.sqrt(k.shape[-1])


def transport(u, keys, gates, decay, reverse):
    # Both vector paths pay for all three factors of every suffix token.
    steps = range(len(keys))
    for i in reversed(steps) if reverse else steps:
        if not reverse:
            u.mul_(decay[i])
        for j in (2, 1, 0) if reverse else (0, 1, 2):
            key = keys[i, j]
            projection = (u * key).sum(-1, keepdim=True)
            u.addcmul_(key, projection * gates[i, j], value=-1.0)
        if reverse:
            u.mul_(decay[i])
    return u


def forward(k, b, dv, keys, gates, decay, q, _axis):
    u = transport(k * b, keys, gates, decay, False)
    return ((q * u).sum(-1, keepdim=True) / math.sqrt(k.shape[-1])) * dv


def reverse(k, b, dv, keys, gates, decay, q, _axis):
    u = transport(q.clone(), keys, gates, decay, True)
    return (((u * k).sum(-1, keepdim=True) * b) / math.sqrt(k.shape[-1])) * dv


OPS = {"matrix": matrix, "forward": forward, "reverse": reverse}


def digest(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def bits(y, axis):
    return "".join("1" if v > 0 else "0" for v in (y * axis).sum(-1).tolist())


@torch.inference_mode()
def measure(seed, method, private):
    fn = OPS[method]
    args = inputs(seed)
    start = resident()
    prior = peak()
    warm = fn(*args)
    del warm
    times = []
    for j in range(ROUNDS):
        begin = perf_counter_ns()
        y = fn(*args)
        times.append(perf_counter_ns() - begin)
        if j + 1 < ROUNDS:
            del y
    high = peak()
    raw = y.contiguous().numpy().tobytes()
    with (private / f"{seed}-{method}.f32").open("xb") as f:
        f.write(raw)
    return {
        "seed": seed,
        "method": method,
        "timingsNs": times,
        "residentStart": start,
        "peakBefore": prior,
        "peak": high,
        "bits": bits(y, args[-1]),
        "inputDigest": digest(args),
        "outputDigest": hashlib.sha256(raw).hexdigest(),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "platform": sys.platform,
    }


def run(dest, private):
    dest.mkdir(exist_ok=False)
    private.mkdir(parents=True, exist_ok=False)
    for seed, method in schedule():
        # A new process resets the peak counter. Keep synthetic response vectors local.
        args = [sys.executable, __file__, "one", str(seed), method, str(private)]
        data = json.loads(subprocess.check_output(args, text=True))
        if data["method"] != method or data["seed"] != seed:
            raise ValueError("Worker mix-up")
        with (dest / f"{seed}-{method}.json").open("x") as f:
            json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
        print("completed process", seed, method, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(
            json.dumps(
                measure(int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])),
                allow_nan=False,
            )
        )
    elif sys.argv[1] == "run":
        run(*map(Path, sys.argv[2:]))
    else:
        raise ValueError("Unknown phase")
