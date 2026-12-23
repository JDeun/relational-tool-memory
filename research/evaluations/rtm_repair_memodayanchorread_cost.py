"""Read-only descriptive cost breakdown for R8929–30, outside preregistered gates."""

import json

import numpy as np
import rtm_repair_memodayanchorread_data as data

SEED = 893211
PATHS = (1, 2, 3, 4, 6)
CONDITIONAL = 3


def _pairs(raw, key, kind):
    """Unpack task-major storage into the measured order of 32 pairs of eight."""
    x = raw[key]
    if x.shape != (7, 64, 4) or x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} panel")
    return x.reshape(7, 2, 32, 4).transpose(0, 2, 1, 3).reshape(7, 32, 8)


def _comparison(reference, other, draws):
    """Ratios of paired sums. Keep a missing block out of all full-run estimates."""
    valid = (reference > 0) & (other > 0)
    complete = valid.all()
    ratio = interval = None
    if complete:
        ratio = float(100.0 * reference.sum() / other.sum())
        samples = 100.0 * reference[draws].sum(1) / other[draws].sum(1)
        interval = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "validBlocks": int(valid.sum()),
        "conditionalHigherBlocks": int(np.count_nonzero(valid & (reference > other))),
        "ratioPct": ratio,
        "ratioCI95Pct": interval,
    }


def summarize(raw):
    order = raw["order"]
    schedule = np.random.default_rng(892706)
    expected = np.stack([schedule.permutation(7) for _ in range(8)])
    if order.dtype.kind not in "iu" or not np.array_equal(order, expected):
        raise ValueError("Measurement order differs from R8928")
    wall = _pairs(raw, "wallMs", "fiu")
    tokens = _pairs(raw, "tokens", "iu")
    state = _pairs(raw, "stateBytes", "iu")
    ns = np.rint(wall * 1e6).astype(np.int64)
    if (ns <= 0).any() or (tokens <= 0).any() or (state < 0).any():
        raise ValueError("Invalid resource measurement")
    if (
        (state != state[:, :, :1]).any()
        or state[[1, 2, 6]].any()
        or (state[[3, 4]] == 0).any()
    ):
        raise ValueError("Expected a single resident binding per internal task pair")
    # Each energy interval spans four consecutive pairs and all eight requests
    # per pair. Columns already index execution blocks, not path positions.
    block_ns = ns.reshape(7, 8, 32).sum(-1)
    counters = raw["mJ"]
    if counters.shape != (7, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight integer counter pairs per arm")
    mj = np.array(
        [[b - a if 0 <= a < b else -1 for a, b in row] for row in counters.tolist()],
        dtype=np.int64,
    )
    draws = np.random.default_rng(SEED).integers(8, size=(4096, 8))
    paths = {}
    for k in PATHS:
        paths[data.ARMS[k]] = {
            "arm": k,
            "firstMeanMs": float(ns[k, :, 0].mean() / 1e6),
            "laterMeanMs": float(ns[k, :, 1:].mean() / 1e6),
            "totalPaddedTokens": int(tokens[k].sum()),
            "stateBytesMaxPerPair": int(state[k].max()),
            "stateBytesSumOverPairs": int(state[k, :, 0].sum()),
            "wallMs": float(block_ns[k].sum() / 1e6),
            "wallMsByBlock": (block_ns[k] / 1e6).tolist(),
            "energyJ": float(mj[k].sum() / 1000) if (mj[k] > 0).all() else None,
            "energyJByBlock": [x / 1000 if x > 0 else None for x in mj[k].tolist()],
            "wallComparison": _comparison(block_ns[CONDITIONAL], block_ns[k], draws),
            "energyComparison": _comparison(mj[CONDITIONAL], mj[k], draws),
        }
    return paths


def main():
    report = {
        "analysis": "Descriptive post hoc breakdown, not a preregistered test.",
        "runs": [8929, 8930],
        "seed": SEED,
        "layout": (
            "Mean ms for 32 first requests including internal writes where applicable "
            "and 224 later requests. Tokens include padding. State bytes count each "
            "binding once per pair, and summed bytes are not simultaneous allocations. "
            "Each of eight blocks covers four pairs. Wall time sums synchronized "
            "requests. GPU-wide device J cover the entire block. Setup and training "
            "are excluded. Ratios are 100 times conditional total divided by path "
            "total, with 100 denoting equality. Percentile intervals use 4096 paired "
            "resamples of eight blocks. Missing or nonincreasing counters give null "
            "energy and null full-run comparisons. Higher counts use valid pairs only."
        ),
        "models": {
            name: summarize(data.read(8929 + i)) for i, name in enumerate(data.MODELS)
        },
    }
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
