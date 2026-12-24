"""Time a single synthetic counterfactual method in a fresh CPU process."""

import argparse
import json
import platform
import resource
import sys
from statistics import median, quantiles
from time import perf_counter_ns

import torch

METHODS = ("adjoint", "replay")
LENGTHS = (16, 64)


def _peak_bytes():
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak
    if sys.platform.startswith("linux"):
        return peak * 1024
    raise RuntimeError("Peak memory units are defined here only for Darwin and Linux")


def _size(x):
    return x.numel() * x.element_size()


def _validate(output, length):
    if (
        not isinstance(output, torch.Tensor)
        or output.device.type != "cpu"
        or output.shape != (1, 5, length, 4, 16)
        or not torch.isfinite(output).all()
    ):
        raise ValueError("Invalid synthetic counterfactual output")


@torch.inference_mode()
def benchmark(method, length):
    if method not in METHODS or type(length) is not int or length not in LENGTHS:
        raise ValueError("Unsupported method or length")
    # Load both implementations before either process establishes its high water.
    from rtm_repair_memodaydory_retro import adjoint, sample
    from rtm_repair_memodaydory_retrocheck import expanded

    operation = adjoint if method == "adjoint" else expanded
    torch.set_num_threads(1)
    inputs = tuple(sample(979620, torch.float32, length, bench=True))
    if not inputs or any(x.device.type != "cpu" for x in inputs):
        raise ValueError("Expected synthetic CPU tensors")
    input_bytes = sum(map(_size, inputs))
    before = _peak_bytes()
    output = operation(*inputs)
    _validate(output, length)
    output_bytes = _size(output)
    del output
    ns = []
    for _ in range(15):
        start = perf_counter_ns()
        output = operation(*inputs)
        elapsed = perf_counter_ns() - start
        ns.append(elapsed)
        _validate(output, length)
        del output
    peak = _peak_bytes()
    return {
        "method": method,
        "length": length,
        "ns": ns,
        "medianNs": median(ns),
        "p95Ns": quantiles(ns, n=20, method="inclusive")[-1],
        "prePeakBytes": before,
        "peakBytes": peak,
        "growthBytes": peak - before,
        "inputBytes": input_bytes,
        "outputBytes": output_bytes,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("length", type=int, choices=LENGTHS)
    args = parser.parse_args(argv)
    print(
        json.dumps(benchmark(args.method, args.length), allow_nan=False, sort_keys=True)
    )


if __name__ == "__main__":
    main()
