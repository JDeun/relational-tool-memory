"""R8997. Audit the readout-axis intervention and all seven cost paths."""

import numpy as np
import rtm_repair_memodayaxis_data as data
from rtm_repair_memodaypairedhint_verify import _energy, _panel

SHAPE = (7, 2, 64, 4)
INTERNAL = 1
DIRECT = (0, 2, 5, 6)


def _paired(pred, target):
    # Keep both worlds and both policies separated by 32 in the same cluster.
    counts = np.zeros((2, 7, 4), dtype=np.int64)
    for policy in range(64):
        correct = pred[:, :, :, policy] == target[:, policy]
        counts[:, :, (policy // 8) % 4] += np.count_nonzero(correct, axis=(2, 3))
    hits = counts.sum(axis=-1)
    differences = counts[:, INTERNAL, None] - counts
    draws = np.random.default_rng(899105).integers(4, size=(4096, 4))
    weights = np.stack([np.count_nonzero(draws == i, axis=1) for i in range(4)])
    ordered = np.sort(differences @ weights, axis=-1)
    limits = []
    for tail in (1, 39):
        i, frac = divmod((len(draws) - 1) * tail, 40)
        limits.append(((40 - frac) * ordered[..., i] + frac * ordered[..., i + 1]) / 40)
    return hits, hits[:, INTERNAL, None] - hits, np.stack(limits, axis=-1)


def _cost(row, hits):
    wall = _panel(row["wallMs"], SHAPE, "iuf", "wallMs")
    prep = _panel(row["setupMs"], (64,), "iuf", "setupMs")
    tokens = _panel(row["tokens"], SHAPE, "iu", "tokens")
    _panel(row["early"], SHAPE, "biu", "early", binary=True)
    if not wall.all() or not prep.all() or not tokens.all():
        raise ValueError("Expected positive durations and token counts")
    extra = _panel(row["peakExtra"], SHAPE, "iu", "peakExtra")
    prep_peak = int(_panel(row["setupPeak"], (), "iu", "setupPeak"))
    energy = _energy(row["mJ"], (7, 16, 2), "mJ")
    (prep_mj,) = _energy(row["setupMJ"], (2,), "setupMJ")
    prep_ms = prep.sum(dtype=np.float64)
    elapsed = np.empty(7)
    p95 = np.empty(7)
    peak = np.empty(7, dtype=np.int64)
    joules = np.empty(7)
    for k in range(7):
        ordered = sorted(wall[k].ravel().tolist())
        rank = 0.95 * (len(ordered) - 1)
        i = int(rank)
        p95[k] = ordered[i] + (rank - i) * (ordered[i + 1] - ordered[i])
        ms = wall[k].sum(dtype=np.float64)
        mj = sum(energy[k * 16 : (k + 1) * 16])
        high = int(extra[k].max())
        if 1 <= k <= 5:
            ms += prep_ms
            mj += prep_mj
            high = max(high, prep_peak)
        elapsed[k] = ms
        peak[k] = high
        joules[k] = mj / (1000 * hits[k])
    return {
        "wallMs": elapsed,
        "p95": p95,
        "peak": peak,
        "goodput": 1000 * hits / elapsed,
        "joulesPerCorrect": joules,
    }


def _general(raw):
    panels = np.stack([_panel(row["general"], (24, 4), "f", "general") for row in raw])
    if np.any(panels[..., 2:] != np.floor(panels[..., 2:])):
        raise ValueError("Invalid top token identifiers")
    mean = panels[:, :, 1].mean(axis=1, dtype=np.float64)
    changes = np.count_nonzero(panels[:, :, 2] != panels[:, :, 3], axis=1)
    stable = ~np.any(panels[:, :, 0] != 0, axis=1)
    return {
        "meanKL": mean,
        "maxKL": panels[:, :, 1].max(axis=1),
        "topChanges": changes,
        "preserved": stable & (mean <= 0.02) & (changes <= 1),
    }


def check(raw, lock, target, expected):
    if len(raw) != 2:
        raise ValueError("Two device captures required")
    pred = _panel(lock["pred"], (2, *SHAPE), "biu", "pred", binary=True)
    _panel(target, (2, 64, 4), "biu", "target", binary=True)
    own = _panel(lock["ownChanges"], (2,), "iu", "ownChanges")
    if np.any(own > 64):
        raise ValueError("More changes than tested addresses")
    hits, delta, ci = _paired(pred, target)
    if not hits.all():
        raise ValueError("Undefined cost per hit for zero hits")
    rows = [_cost(row, h) for row, h in zip(raw, hits, strict=True)]
    cost = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    general = _general(raw)
    better = general["preserved"] & (own > 0)
    for k in range(7):
        if k != INTERNAL:
            better &= (delta[:, k] >= 4) & (ci[:, k, 0] > 0)
    efficient = better.copy()
    for k in DIRECT:
        efficient &= cost["goodput"][:, INTERNAL] > cost["goodput"][:, k]
        for key in ("p95", "peak", "joulesPerCorrect"):
            efficient &= cost[key][:, INTERNAL] <= cost[key][:, k]
    checked = {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        **cost,
        **general,
        "better": better,
        "efficient": efficient,
    }
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unknown R8996 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    target = data.labels(data.read(8991)["seeds"])
    qwen, gemma, lock, score = map(data.read, range(8993, 8997))
    checked = check([qwen, gemma], lock, target, score)
    return {
        "run": 8997,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8991, 8993, 8994, 8995, 8996)],
        "layout": (
            "Two backbones. Four paired clusters include both worlds and swapped "
            "addresses. Time and energy include reference preparation once for "
            "paths 1 through 5. Per-report p95 excludes setup. Address changes "
            "come from the locked intervention audit."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checked[k] for k in ("preserved", "better", "efficient")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8997, "verify"), *report())
