"""R1589. Force either cause only within currently active candidate spans."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_preserve as prior
import torch

b, root, timing = prior.b, prior.root, prior.timed.timing
PATH = root / "rtm-autoresearch-1589-cause.json.gz"


def force(idle, live):
    base, (t, _, j, a, b, diff) = prior.prepare_spans(idle, live)
    on = t == j

    def update(delta):
        return base + np.bincount(
            t[on], weights=(delta * diff)[on], minlength=len(base)
        )

    change = update(b)
    fault = update(-a)
    restored = update((a / (a + b)) * (a + b) - a)
    np.testing.assert_allclose(restored, base, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(update(np.zeros_like(a)), base)
    return np.stack((base, change, fault), -1)


def run(folder):
    mix, base = prior.timed.inputs()
    weights = prior.timed.ratios(mix)
    rows = []
    start = perf_counter()
    for row in timing.prior.records(folder, 4, 16):
        none, paths, _ = prior.review.spans(row)
        idle, live, _ = prior.timed.adjust(none, paths, weights)
        rows.append(force(idle, live))
    values = np.stack(rows).reshape(*base.shape, 3)
    error = float(abs(values[..., 0] - base).max())
    assert error <= 1e-12 and 0 <= values.min() <= values.max() <= 1
    assert (values[..., 1] != values[..., 2]).any()
    print(perf_counter() - start, flush=True)
    return {
        "run": 1589,
        "parent": timing.TIMING,
        "removedError": error,
        "predictions": values.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run(parser.parse_args().folder)
    b.fresh.write(PATH, result)
    assert result == b.fresh.read(PATH)
    print(timing.digest(result), result["removedError"])
