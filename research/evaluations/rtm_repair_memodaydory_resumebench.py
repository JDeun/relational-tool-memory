"""Time cache construction and six independent GDP edits in a fresh CPU process."""

import argparse
import json
import platform
from time import perf_counter_ns

import torch
from rtm_repair_memodaydory_retrobench import _peak_bytes, _size

METHODS = ("dense", "sparse", "transport")
LENGTHS = (16, 64)


def _bytes(tensors):
    if not tensors or any(
        not isinstance(x, torch.Tensor) or x.device.type != "cpu" for x in tensors
    ):
        raise ValueError("Expected nonempty CPU tensor collection")
    return sum(map(_size, tensors))


def _validate(state):
    if (
        not isinstance(state, torch.Tensor)
        or state.device.type != "cpu"
        or state.dtype != torch.float32
        or state.shape != (1, 4, 64, 64)
        or not torch.isfinite(state).all()
    ):
        raise ValueError("Invalid edited GDP state")


@torch.inference_mode()
def benchmark(method, length):
    if method not in METHODS or type(length) is not int or length not in LENGTHS:
        raise ValueError("Unsupported method or length")
    from rtm_repair_memodaydory_resume import build, edit, sample

    torch.set_num_threads(1)
    inputs, replacements = sample(979920, torch.float32, length, bench=True)
    input_bytes = _bytes((*inputs, replacements))
    if (
        len(inputs) != 5
        or any(
            x.dtype != torch.float32 or x.shape[:2] != (1, length + 3) for x in inputs
        )
        or replacements.dtype != torch.float32
        or replacements.shape != (1, length, 3, 4, 64)
    ):
        raise ValueError("Expected one FP32 input with three continuation tokens")
    cases = tuple(
        (i, replace) for i in (0, length // 2, length - 1) for replace in (False, True)
    )
    before = _peak_bytes()
    cache = build(inputs, method)
    cache_bytes = _bytes(cache)
    for i, replace in cases:
        state = edit(cache, i, replacements[:, i] if replace else None)
        _validate(state)
        output_bytes = _size(state)
        del state
    del cache

    build_ns, edit_ns = [], []
    for trial in range(15):
        start = perf_counter_ns()
        cache = build(inputs, method)
        elapsed = perf_counter_ns() - start
        build_ns.append(elapsed)
        if _bytes(cache) != cache_bytes:
            raise ValueError("Cache size changed between builds")
        row = [0] * len(cases)
        for position in range(len(cases)):
            # Rotate execution, but always store skip then replace at each index.
            column = (position + trial) % len(cases)
            i, replace = cases[column]
            start = perf_counter_ns()
            state = edit(cache, i, replacements[:, i] if replace else None)
            row[column] = perf_counter_ns() - start
            _validate(state)
            del state
        edit_ns.append(row)
        del cache
    peak = _peak_bytes()
    return {
        "method": method,
        "length": length,
        "buildNs": build_ns,
        "editNs": edit_ns,
        "prePeakBytes": before,
        "peakBytes": peak,
        "growthBytes": peak - before,
        "inputBytes": input_bytes,
        "cacheBytes": cache_bytes,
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
