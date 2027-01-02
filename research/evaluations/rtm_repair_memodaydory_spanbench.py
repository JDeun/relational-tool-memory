"""Time a single synthetic span method in a fresh CPU process."""

import argparse
import json
import platform
from statistics import median, quantiles
from time import perf_counter_ns

import torch
from rtm_repair_memodaydory_retrobench import _peak_bytes, _size

METHODS = ("sweep", "replay")
LENGTHS = (16, 64)


def _validate(output, count):
    if (
        not isinstance(output, torch.Tensor)
        or output.device.type != "cpu"
        or output.dtype != torch.float32
        or output.shape != (1, count, 4, 16)
        or not torch.isfinite(output).all()
    ):
        raise ValueError("Invalid synthetic span output")


@torch.inference_mode()
def benchmark(method, length):
    if method not in METHODS or type(length) is not int or length not in LENGTHS:
        raise ValueError("Unsupported method or length")
    # Load both implementations before either process establishes its high water.
    import rtm_repair_memodaydory_span as span
    import rtm_repair_memodaydory_spancheck as check

    operation = span.sweep if method == "sweep" else check.replay
    torch.set_num_threads(1)
    inputs = span.sample(979720, torch.float32, length, bench=True)
    windows = span.windows(length, bench=True)
    count = len(windows)
    if not count:
        raise ValueError("Expected at least one span")
    if not inputs or any(x.device.type != "cpu" for x in inputs):
        raise ValueError("Expected synthetic CPU tensors")
    input_bytes = sum(map(_size, inputs))
    before = _peak_bytes()
    output = operation(inputs, windows)
    _validate(output, count)
    output_bytes = _size(output)
    del output
    ns = []
    for _ in range(15):
        start = perf_counter_ns()
        output = operation(inputs, windows)
        elapsed = perf_counter_ns() - start
        ns.append(elapsed)
        _validate(output, count)
        del output
    peak = _peak_bytes()
    return {
        "method": method,
        "length": length,
        "windowCount": count,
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
