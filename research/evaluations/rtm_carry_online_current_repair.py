"""R2144. Reuse paired scores when a recent delivery is corrected."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_repair_inputs as inputs
import torch

pair = inputs.pair
model = inputs.model
PATH = pair.PATH.with_name("rtm-autoresearch-2144-repair.npz")
TIMES = PATH.with_name("rtm-autoresearch-2144-times.json")
WEIGHT = "d71188b47cd6f6929303a6d9cf78b1e73d10f8fd835a096b903067b5b362313f"
ARMS = ("ignore", "filter", "both")


def apply(log, stats):
    m, h, p = np.moveaxis(stats, -1, 0)
    delta = np.expm1(log)
    return (p + delta * h) / (1 + delta * m)


def restore(scores, prob, stats, steps):
    # Adjacent disjoint intervals are independent single-error scenarios.
    t = np.arange(64)
    n = len(steps)
    count = (steps[:, :, None] <= t).sum(1)
    row = np.arange(n)[:, None]
    j = np.maximum(count - 1, 0)
    after = (count > 0) & (t >= steps[row, j] + 2)
    bad = stats[row, j, t]
    fixed = stats[:, -1]
    diff = np.tanh(scores[..., 0] - scores[..., 1])
    old = diff * prob
    corrected = (-diff) * (1 - prob)
    ignored = apply(old[:, row, j], bad)
    filter_only = apply(old[:, row, j], fixed)
    both = apply(corrected[:, row, j], fixed)
    ignored = np.where(count > 0, ignored, bad[..., 2])
    outputs = np.stack(
        [
            ignored,
            np.where(after, filter_only, ignored),
            np.where(after, both, ignored),
        ],
        axis=1,
    )
    assert (
        np.isfinite(outputs).all()
        and outputs.min() >= -1e-12
        and outputs.max() <= 1 + 1e-12
    )
    return outputs, after


@torch.no_grad()
def run(path, lock):
    assert model.sha(inputs.PATH) == lock and model.sha(pair.WEIGHTS) == WEIGHT
    with np.load(inputs.PATH) as f:
        assert str(f["source"]) == inputs.LOCK
        rows = torch.from_numpy(f["x"]).reshape(-1, 2, 8)
        stats, prob, steps = f["stats"], f["q"], f["steps"]
    # Reader initialization differentiates a frozen attention probe.
    with torch.enable_grad():
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    out = []
    times = {}
    with np.load(pair.WEIGHTS) as w:
        assert (
            str(w["source"]) == inputs.LOCK and float(w["scale"]) == reader.scale[False]
        )
        checks = model.audit(reader, rows[::384], torch.from_numpy(w["internal"]))
        for k in pair.base.FIT:
            weight = torch.from_numpy(w[k])
            start = perf_counter()
            raw = torch.cat([model.read(reader, b, weight, k) for b in rows.split(256)])
            times[k] = perf_counter() - start
            out.append(raw.reshape(384, 8, 2).numpy())
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    raw = np.stack(out)
    pred, after = restore(raw, prob, stats, steps)
    doc = {
        "source": np.array(lock),
        "weights": np.array(WEIGHT),
        "checks": checks,
        "scores": raw,
        "forecast": pred,
        "after": after,
        "names": np.array(pair.base.FIT),
        "arms": np.array(ARMS),
    }
    model.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
