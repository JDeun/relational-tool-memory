"""R8961. Independently audit bilingual accuracy and the cost of acquiring hints."""

import numpy as np
import rtm_repair_memodaypairedhint_data as data

HINTS = range(1, 6)
QUALITY = (0, 1, 2, 4, 5)
COST = (0, 1, 2, 6)
SHAPE = (7, 64, 4)


def _panel(value, shape, kind, key, binary=False):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key} measurements")
    if (x < 0).any() or (binary and (x > 1).any()):
        raise ValueError(f"Invalid {key} values")
    return x


def _energy(counters, shape, key):
    raw = _panel(counters, shape, "iu", key)
    if np.any(raw[..., 0] >= raw[..., 1]):
        raise ValueError(f"Nonincreasing {key} counters")
    # Subtract before converting to joules, including for counters above 2**53.
    return [int(end) - int(start) for start, end in raw.reshape(-1, 2)]


def _costs(row, hits):
    wall = _panel(row["wallMs"], SHAPE, "iuf", "wallMs")
    setup = _panel(row["setupMs"], (64,), "iuf", "setupMs")
    if not wall.all() or not setup.all():
        raise ValueError("All requests and setup steps must take positive time")
    peak = _panel(row["peakExtra"], SHAPE, "iu", "peakExtra")
    setup_peak = int(_panel(row["setupPeak"], (), "iu", "setupPeak"))
    gate = _panel(row["gate"], (64,), "biu", "gate", binary=True)
    intervals = _energy(row["mJ"], (7, 8, 2), "mJ")
    (setup_energy,) = _energy(row["setupMJ"], (2,), "setupMJ")
    setup_ms = setup.sum(dtype=np.float64)
    costs = []
    for arm, h in enumerate(hits):
        # The 95th percentile position is 242.25 among 256 durations.
        ordered = sorted(wall[arm].ravel().tolist())
        p95 = (3 * ordered[242] + ordered[243]) / 4
        elapsed = wall[arm].sum(dtype=np.float64)
        mj = sum(intervals[8 * arm : 8 * (arm + 1)])
        request_peak = int(peak[arm].max())
        cold_ms, cold_mj, cold_peak = elapsed, mj, request_peak
        if arm in HINTS:
            cold_ms += setup_ms
            cold_mj += setup_energy
            cold_peak = max(request_peak, setup_peak)
        costs.append(
            (
                elapsed,
                p95,
                request_peak,
                1000 * h / elapsed,
                mj / (1000 * h),
                1000 * h / cold_ms,
                cold_mj / (1000 * h),
                cold_peak,
            )
        )
    keys = (
        "wallMs",
        "p95",
        "peak",
        "goodput",
        "joulesPerCorrect",
        "coldGoodput",
        "coldJoulesPerCorrect",
        "coldPeak",
    )
    return {
        k: np.asarray(v) for k, v in zip(keys, zip(*costs, strict=True), strict=True)
    } | {"gateCount": np.asarray(np.count_nonzero(gate))}


def _confidence(correct):
    pairs = correct.reshape(2, 7, 32, 8).sum(axis=-1)
    draws = np.random.default_rng(895502).integers(32, size=(4096, 32))
    packed = 32 * np.arange(len(draws))[:, None] + draws
    counts = np.bincount(packed.ravel(), minlength=draws.size).reshape(draws.shape)
    differences = (pairs[:, 3:4] - pairs) @ counts.T
    ordered = np.sort(differences, axis=-1)
    result = []
    for tail in (1, 39):
        k, r = divmod((len(draws) - 1) * tail, 40)
        result.append(((40 - r) * ordered[..., k] + r * ordered[..., k + 1]) / 40)
    return np.stack(result, axis=-1)


def verify(raw, lock, truth, score):
    if len(raw) != 2:
        raise ValueError("Both backbone captures required")
    pred = _panel(lock["pred"], (2, *SHAPE), "biu", "pred", binary=True)
    target = _panel(truth["target"], (64, 4), "biu", "target", binary=True)
    correct = pred == target
    hits = np.count_nonzero(correct, axis=(2, 3))
    if not hits.all():
        raise ValueError("Cannot verify costs per correct answer with zero hits")
    rows = [_costs(row, h) for row, h in zip(raw, hits, strict=True)]
    checked = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    delta = hits[:, 3:4] - hits
    ci = _confidence(correct)
    passed, efficient = [], []
    for m, row in enumerate(rows):
        passed.append(all(delta[m, a] >= 6 and ci[m, a, 0] > 0 for a in QUALITY))
        efficient.append(
            passed[-1]
            and all(
                row["coldGoodput"][3] > row["coldGoodput"][a]
                and all(
                    row[k][3] <= row[k][a]
                    for k in ("coldJoulesPerCorrect", "p95", "coldPeak")
                )
                for a in COST
            )
        )
    checked.update(
        hits=hits,
        deltaHits=delta,
        ciHits=ci,
        passed=np.asarray(passed),
        efficient=np.asarray(efficient),
    )
    if checked.keys() != score.keys():
        raise ValueError("Missing or unverified R8960 fields")
    for key, value in checked.items():
        np.testing.assert_array_equal(value.shape, score[key].shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                value, score[key], rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(value, score[key], strict=True, err_msg=key)
    return checked


def report():
    qwen, gemma, lock, score = map(data.read, range(8957, 8961))
    checked = verify([qwen, gemma], lock, data.labels(), score)
    return {
        "run": 8961,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8957, 8961)],
        "layout": (
            "Replayed 32 bilingual question pairs and all request and setup costs "
            "per model. Only arms 1 through 5 pay for the extra reports. "
            "Efficiency compares cold goodput, energy per hit and peak bytes "
            "with request-only p95."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
        "efficient": checked["efficient"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8961, "verify"), *report())
