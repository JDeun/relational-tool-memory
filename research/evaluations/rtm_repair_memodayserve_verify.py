"""R8769. Replay the locker evidence, candidate decisions and serving gates."""

from math import fsum

import numpy as np
import rtm_repair_memodayserve_data as data

eq = np.testing.assert_array_equal
D = (2, 6, 64)


def evidence(obs, ep, target):
    """Rebuild the changed-or-conflict strategy without reading SQL outputs."""
    rng = np.random.default_rng(data.SEED)
    old, changed = (np.stack([rng.permutation(8) for _ in range(16)]) // 4).reshape(
        2, 64
    )
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)

    def pairs(n):
        a = rng.integers(8, size=64 * n)
        b = (a + rng.integers(1, 8, size=64 * n)) % 8
        return np.column_stack((a, b)).reshape(64, n, 2)

    past = pairs(2)
    receipts = old[:, None] ^ (rng.random((64, 2)) < 0.2)
    assigned = np.take_along_axis(past, receipts[..., None], axis=-1)
    future = pairs(4)
    probe = pairs(1)[:, 0]
    eq(obs["changed"], changed)
    eq(obs["histories"], np.concatenate((past, assigned), axis=-1))
    eq(obs["future"], future)
    eq(target, future[np.arange(64), :, source])

    tie = np.random.default_rng(data.TIES)
    calls = np.zeros(64, dtype=np.int64)
    eligible = (changed == 1) | (receipts[:, 0] != receipts[:, 1])
    for block in range(8):
        order = block * 8 + tie.permutation(8)
        calls[sorted(order, key=lambda j: not eligible[j])[:3]] = 1
        eq(ep["order"][block], np.random.default_rng(876303 + block).permutation(12))
    observed = np.full((64, 3), -1, dtype=np.int64)
    selected = np.flatnonzero(calls)
    observed[selected, :2] = probe[selected]
    observed[selected, 2] = probe[selected, source[selected]]
    choice = receipts[:, 0].copy()
    choice[selected] = source[selected]
    eq(obs["calls"], calls)
    eq(obs["probe"], observed)
    eq(obs["choice"], choice)
    eq(ep["choice"], choice)


def decode(scores, future, choice):
    """Compare only the two offered lockers. Resolve ties by locker ID."""
    eq(scores.shape, D + (4, 2, 8))
    if scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("Missing or non-float logits")
    eq(scores[:, 0], 0)
    eq(scores[:, 1:4, ..., 1, :], 0)
    pred = np.empty(D + (4,), dtype=np.int64)
    for p, bit in enumerate(choice):
        for j, (a, b) in enumerate(future[p]):
            pred[:, 0, p, j] = (a, b)[bit]
            low, high = sorted((a, b))
            for mode in range(2):
                for arm in range(1, 6):
                    values = scores[mode, arm, p, j].astype(np.float64)
                    row = values[0] if arm < 4 else values[bit] - values[1 - bit]
                    pred[mode, arm, p, j] = high if row[high] > row[low] else low
    return pred


def _timing(raw):
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "cacheBytes",
        "tokens",
        "completedMs",
        "mJ",
    ):
        values = raw[key]
        shape = {"completedMs": D + (4,), "mJ": (2, 6, 8, 2)}.get(key, D)
        eq(values.shape, shape, err_msg=key)
        if not np.isfinite(values).all() or (values < (-1 if key == "mJ" else 0)).any():
            raise ValueError(f"Invalid measurement in {key}")
    for key in ("peakExtra", "cacheBytes", "tokens"):
        eq(raw[key][:, 0], 0, err_msg=key)
    if "forwards" in raw:
        eq(raw["forwards"][:, 0], 0)
        eq(raw["forwards"][0, 1:], 5)
        eq(raw["forwards"][1, 1:], 2)
    eq(raw["mJ"][:, 0], -1)
    done = raw["completedMs"]
    if (
        (done <= 0).any()
        or (np.diff(done[0], axis=-1) < 0).any()
        or np.any(np.diff(done[1], axis=-1))
    ):
        raise ValueError("Invalid completion order")
    eq(done[..., -1], raw["wallMs"])


def _percentile(row, q):
    position = (len(row) - 1) * q
    i = int(position)
    return row[i] + (row[i + 1] - row[i]) * (position - i)


def _latency(row):
    ordered = sorted(row.tolist())
    return [_percentile(ordered, q) for q in (0.5, 0.95)]


def _interval(wall):
    rng = np.random.default_rng(876304)
    counts = np.array(
        [np.bincount(draw, minlength=8) for draw in rng.integers(8, size=(4096, 8))]
    )
    totals = np.repeat(counts, 8, axis=1) @ wall[:, 4].T
    ratios = sorted(totals[:, 1] / totals[:, 0])
    return [_percentile(ratios, q) for q in (0.025, 0.975)]


def audit(raw, future, choice, target, locked):
    """Independently count correct answers and compare four-answer wall times."""
    _timing(raw)
    pred = decode(raw["scores"], future, choice)
    eq(raw["pred"], pred)
    eq(locked, pred)
    hits = np.count_nonzero(pred == target, axis=(2, 3))
    match = np.count_nonzero(pred[0] == pred[1], axis=(1, 2))
    peak = raw["peakExtra"].max(axis=2)
    wall = np.empty((2, 6, 2))
    first = np.empty_like(wall)
    elapsed = np.empty((2, 6))
    joules = np.full_like(elapsed, -1)
    cost = np.full_like(elapsed, -1)
    by_source = np.full_like(wall, -1)
    for mode, arm in np.ndindex(2, 6):
        row = raw["wallMs"][mode, arm]
        elapsed[mode, arm] = fsum(row)
        wall[mode, arm] = _latency(row)
        first[mode, arm] = _latency(raw["completedMs"][mode, arm, :, 0])
        groups = raw["mJ"][mode, arm].tolist()
        if all(0 <= start < stop for start, stop in groups):
            joules[mode, arm] = fsum(stop - start for start, stop in groups) / 1000
            if hits[mode, arm] > 0:
                cost[mode, arm] = joules[mode, arm] / hits[mode, arm]
        for bit in (0, 1):
            selected = choice == bit
            if selected.any():
                by_source[mode, arm, bit] = np.mean(
                    pred[mode, arm, selected] == target[selected]
                )
    goodput = 1000 * hits / elapsed
    follow = np.diff(raw["completedMs"][0], axis=-1)
    instructed = np.count_nonzero(pred == pred[:, :1], axis=(2, 3))

    # Arm 4 is the internal source contrast. One percentage point permits
    # at most two lost answers or two changed decisions among 256.
    faster = (
        (hits[1, 4] + 2 >= hits[0, 4])
        & (match[4] >= 254)
        & (wall[1, 4] <= 0.75 * wall[0, 4]).all()
        & (goodput[1, 4] > goodput[0, 4])
    )

    def wins(arm):
        return np.array(
            [
                hits[m, 4] > hits[m, arm]
                and max(wall[m, 4] - wall[m, arm]) <= 0
                and peak[m, 4] <= peak[m, arm]
                and goodput[m, 4] > goodput[m, arm]
                for m in range(2)
            ]
        )

    return {
        "hits": hits,
        "accuracy": hits / 256,
        "instructed": instructed,
        "chosenAccuracy": instructed / 256,
        "bySource": by_source,
        "match": match,
        "wallMs": elapsed,
        "wallQuantile": wall,
        "firstMs": first,
        "nextMs": [_latency(x.ravel()) for x in follow],
        "cpuMs": raw["cpuMs"].sum(-1),
        "cpuPerOrderMs": raw["cpuMs"].mean(-1) / 4,
        "cachePeak": raw["cacheBytes"].max(-1),
        "tokens": raw["tokens"].sum(-1),
        "forwards": np.array([[0] + [64 * n] * 5 for n in (5, 2)]),
        "throughput": 256000 / elapsed,
        "goodput": goodput,
        "energyJ": joules,
        "joulesPerCorrect": cost,
        "timeRatio": elapsed[1, 4] / elapsed[0, 4],
        "interval": _interval(raw["wallMs"]),
        "peak": peak,
        "faster": faster,
        "lean": faster & (peak[1, 4] <= peak[0, 4]),
        "directWin": wins(0),
        "explicitWin": wins(5),
    }


def report():
    obs, ep, lock, score = map(data.read, (8763, 8764, 8767, 8768))
    evidence(obs, ep, score["target"])
    eq(lock["pred"].shape, (2,) + D + (4,))
    if "sourceCounts" in score:
        eq(
            score["sourceCounts"],
            [4 * np.count_nonzero(ep["choice"] == bit) for bit in (0, 1)],
        )
    checked = []
    for i in range(2):
        raw = data.read(8765 + i)
        if "order" in raw:
            eq(raw["order"], ep["order"])
        if "energyAvailable" in lock:
            start, stop = np.moveaxis(raw["mJ"], -1, 0)
            eq(lock["energyAvailable"][i], (start >= 0) & (stop > start))
        checked.append(
            audit(raw, obs["future"], ep["choice"], score["target"], lock["pred"][i])
        )
        if "matches" in lock:
            eq(lock["matches"][i], checked[i]["match"])
    results = {key: np.stack([row[key] for row in checked]) for key in checked[0]}
    required = {
        "hits",
        "wallQuantile",
        "peak",
        "goodput",
        "match",
        "faster",
        "lean",
        "directWin",
    }
    for key, value in results.items():
        if key not in score and key not in required:
            continue
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=0, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8769,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8763, 8769)],
        "layout": "Independent locker, choice, score, latency and gate replay for sequential and batched service.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "faster": results["faster"],
        "lean": results["lean"],
        "directWin": results["directWin"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8769, "verify"), *report())
