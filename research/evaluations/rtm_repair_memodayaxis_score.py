"""R8996. Compare internal edits with six controls and charge reference setup."""

import numpy as np
import rtm_repair_memodayaxis_data as data
from rtm_repair_memodaybudgetexit_score import _binary
from rtm_repair_memodaypairedhint_score import _energy, _panel

SEED = 899105
INTERNAL = 1
OTHERS = [0, 2, 3, 4, 5, 6]
DIRECT = [0, 2, 5, 6]
TRACE = (7, 2, 64, 4)


def _paired(correct):
    # Group i and i+32 together with both environments and all four reports.
    clusters = correct.reshape(2, 7, 2, 2, 4, 8, 4).sum((2, 3, 5, 6))
    gains = clusters[:, INTERNAL, None] - clusters
    draws = np.random.default_rng(SEED).integers(4, size=(4096, 4))
    samples = gains[:, :, draws].sum(-1)
    ci = np.quantile(samples, (0.025, 0.975), axis=-1)
    return gains.sum(-1), np.moveaxis(ci, 0, -1)


def _resources(raw, hits):
    wall = _panel(raw, "wallMs", TRACE, duration=True)
    setup = _panel(raw, "setupMs", (64,), duration=True)
    peak = _panel(raw, "peakExtra", TRACE).max((2, 3, 4))
    setup_peak = _panel(raw, "setupPeak", ())
    energy = _energy(raw, "mJ", (7, 16)).sum(-1, dtype=np.float64)
    setup_energy = _energy(raw, "setupMJ", ())
    total = wall.sum((2, 3, 4), dtype=np.float64)
    # These five paths use the reference pairs once across the entire panel.
    total[:, 1:6] += setup.sum(-1, dtype=np.float64)[:, None]
    energy[:, 1:6] += setup_energy[:, None]
    peak[:, 1:6] = np.maximum(peak[:, 1:6], setup_peak[:, None])
    return {
        "wallMs": total,
        "p95": np.quantile(wall, 0.95, axis=(2, 3, 4), method="linear"),
        "peak": peak,
        "goodput": 1000 * hits / total,
        "joulesPerCorrect": energy / (1000 * hits),
    }


def _preservation(raw):
    rows = np.stack([r["general"] for r in raw])
    if (
        rows.shape != (2, 24, 4)
        or rows.dtype.kind != "f"
        or not np.isfinite(rows).all()
        or (rows < 0).any()
        or (rows[..., 2:] % 1 != 0).any()
    ):
        raise ValueError("Invalid general question diagnostics")
    drift, kl, before, forced = np.moveaxis(rows, -1, 0)
    mean = kl.mean(1, dtype=np.float64)
    changed = (before != forced).sum(1)
    return {
        "meanKL": mean,
        "maxKL": kl.max(1),
        "topChanges": changed,
        "preserved": (drift == 0).all(1) & (mean <= 0.02) & (changed <= 1),
    }


def summarize(raw, lock, target):
    if len(raw) != 2:
        raise ValueError("Expected two measured backbones")
    pred = _binary(lock["pred"], (2, *TRACE), "prediction")
    target = _binary(target, (2, 64, 4), "target")
    own = lock["ownChanges"]
    if (
        own.shape != (2,)
        or own.dtype.kind not in "iu"
        or (own < 0).any()
        or (own > 64).any()
    ):
        raise ValueError("Invalid count of changed own-address responses")
    correct = pred == target
    hits = correct.sum((2, 3, 4))
    if not hits.all():
        raise ValueError("Undefined energy per correct answer")
    delta, ci = _paired(correct)
    general = _preservation(raw)
    wins = (delta[:, OTHERS] >= 4) & (ci[:, OTHERS, 0] > 0)
    better = wins.all(1) & (own > 0) & general["preserved"]
    cost = _resources(raw, hits)
    speed = cost["goodput"]
    efficient = better & (speed[:, INTERNAL, None] > speed[:, DIRECT]).all(1)
    for key in ("p95", "peak", "joulesPerCorrect"):
        metric = cost[key]
        efficient &= (metric[:, INTERNAL, None] <= metric[:, DIRECT]).all(1)
    return {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        **cost,
        **general,
        "better": better,
        "efficient": efficient,
    }


def report():
    seeds = data.read(8991)["seeds"]
    raw = [data.read(n) for n in (8993, 8994)]
    lock = data.read(8995)
    return {
        "run": 8996,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8991, 8993, 8994, 8995)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": (
            "Internal minus each path in correct answers out of 512. Descriptive "
            "intervals use four paired clusters. Reference setup is charged once "
            "to paths 1 through 5 for wall ms, peak extra bytes and device energy. "
            "Per-request p95 in ms excludes setup. General checks use 24 prompts, "
            "disabled logit drift, forced KL in nats and top token changes."
        ),
    }, summarize(raw, lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(8996, "score"), *report())
