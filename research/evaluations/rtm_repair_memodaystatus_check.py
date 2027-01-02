"""Independent trace checks for the two signed status interventions."""

import numpy as np


def _get(record, key, shape, *, integer=False):
    x = np.asarray(record[key])
    if (
        x.shape != shape
        or x.dtype.kind not in ("iu" if integer else "f")
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Malformed status trace field {key}")
    return x.astype(np.int64 if integer else np.float64, copy=False)


def _days(record, key, shape):
    x = _get(record, key, shape, integer=True)
    if np.any((x < 0) | (x > 7)):
        raise ValueError(f"Invalid day code in {key}")
    return x


def _decode(ep):
    """Locate the channel that responded to a carrier-only intervention."""
    base = _days(ep, "base", (32, 2))
    probe = _days(ep, "newProbe", (32, 2))
    now = _days(ep, "current", (32, 4, 2))
    if not np.all((base != probe).sum(1) == 1):
        raise ValueError("Carrier-only probe requires a single responding channel")
    grid = np.empty((32, 4), dtype=np.int64)
    for i in range(32):
        carrier = int(probe[i, 0] == base[i, 0])
        warehouse = 1 - carrier
        for j, reply in enumerate(now[i]):
            grid[i, j] = 2 * int(reply[carrier] != base[i, carrier]) + int(
                reply[warehouse] != base[i, warehouse]
            )
    if not (np.sort(grid, axis=1) == np.arange(4)).all():
        raise ValueError("Missing account states")
    return grid.ravel()


def _source(x):
    # Reproduce the decoder's subtraction order at its recorded precision.
    dif = x[..., 0] - x[..., 1]
    return dif[..., 0] - dif[..., 1]


def _max_gap(a, b):
    return np.asarray(np.max(np.abs(a - b)))


def _sign_flips(a, b):
    return np.asarray(np.count_nonzero((a >= 0) != (b >= 0)), dtype=np.int64)


def _date_flips(a, b):
    return np.asarray(np.count_nonzero(a.argmax(-1) != b.argmax(-1)), dtype=np.int64)


def _timed(raw, grid, dates, score, direct, compiled, values, correction):
    """Verify the four repeated profiles, each measured for seed zero."""
    ids = _get(raw, "order", (256,), integer=True)
    plan = _get(raw, "plan", (128, 4), integer=True)
    times = _get(raw, "time", (128, 4, 4))
    obs = _days(raw, "timedPred", (128, 4, 8))
    rng = np.random.default_rng(865704)
    if not np.array_equal(ids, rng.permutation(np.tile(np.arange(128), 2))):
        raise ValueError("Unexpected timed order")
    for block in plan.reshape(32, 4, 4):
        first = rng.permutation(4)
        offsets = rng.permutation(4)
        expected = np.array([first[(np.arange(4) - j) % 4] for j in offsets])
        if not np.array_equal(block, expected):
            raise ValueError("Unexpected reader schedule")
    if (
        (times < 0).any()
        or (times[:, :, 0] <= 0).any()
        or (times[:, :, 2] > times[:, :, 3]).any()
    ):
        raise ValueError("Malformed timings")
    p = np.arange(256)
    codes = grid[ids]
    if correction is not None:
        codes ^= correction[p, ids // 4]
    picks = []
    for arm in (score, direct, compiled):
        sel = (arm[0, p, codes] < 0).astype(int)
        picks.append(dates[ids // 4, sel])
    written = values[0, p, picks[0]].argmax(-1)
    expected = np.stack([written, *picks]).reshape(4, 32, 8).swapaxes(0, 1)
    return np.asarray(
        np.count_nonzero(obs.reshape(4, 32, 4, 8) != expected), dtype=np.int64
    )


def inspect_trace(raw, ep, correction=None):
    """Verify source, write, receipt and timing traces without private labels."""
    h = np.asarray(raw["train"])
    if h.ndim != 3 or not h.shape[-1]:
        raise ValueError("Missing training hidden states")
    d = h.shape[-1]
    train = _get(raw, "train", (2, 128, d))[0]
    test = _get(raw, "test", (2, 256, d))[0]
    _get(raw, "w", (3, 2, d))
    _get(raw, "loss", (3, 2, 384))
    _get(raw, "off", (256, 8))
    linear = _get(raw, "linear", (3, 2, d))
    direct = _get(raw, "direct", (3, 256, 4))
    score = _get(raw, "score", (3, 256, 4))
    logits = _get(raw, "logits", (3, 256, 4, 2, 8))
    values = _get(raw, "values", (3, 256, 8, 8))
    native = _get(raw, "native", (3, 3, 120, 8)).swapaxes(1, 2)
    receipts = _get(raw, "receipt", (3, 3, 120, 9))
    general = _get(raw, "general", (3, 120, 4))
    sample = _get(raw, "sample", (120,), integer=True)
    if not np.array_equal(sample, np.random.default_rng(865705).permutation(128)[:120]):
        raise ValueError("Unexpected audit sample")
    dates = _days(ep, "dates", (32, 2))
    if np.any(dates[:, 0] == dates[:, 1]):
        raise ValueError("Dates must identify their source")
    grid = _decode(ep)

    # Independently project the normalized difference on both learned directions.
    x = test - train.mean(0)
    x /= np.sqrt(np.maximum((x * x).mean(1, keepdims=True), 1e-12))
    u, v = (x @ linear.swapaxes(1, 2) / np.sqrt(d)).transpose(2, 0, 1)
    matched = np.stack((u + v, u - v, v - u, -u - v), axis=2)
    source = _source(raw["logits"]).astype(np.float64)
    compiled = np.concatenate((score[:, :, :2], -score[:, :, 1::-1]), axis=2)

    p = np.arange(120) * 256 // 120
    good = grid[sample]
    if correction is None:
        # The original damaged calibration exchanges the two channels.
        bad = (good % 2) * 2 + good // 2
    else:
        correction = np.asarray(correction)
        if (
            correction.shape != (256, 32)
            or correction.dtype.kind not in "iu"
            or (correction < 0).any()
            or (correction > 3).any()
        ):
            raise ValueError("Expected a two-bit correction per notice and account")
        correction = correction.astype(np.int64, copy=False)
        good ^= correction[p, sample // 4]
        # A damaged prior day negates both signs without reordering them.
        bad = 3 - good
    seed = np.arange(3)[:, None]
    expected = []
    for code in (good, bad, good):
        z = score[:, p, code]
        day = dates[sample // 4, (z < 0).astype(int)]
        write = values[seed, p, day]
        expected.append(np.concatenate((z[..., None], write), axis=-1))
    expected = np.stack(expected, axis=1)
    reference = np.concatenate(
        (logits[:, p, good], expected[:, 0, :, None, 1:]), axis=2
    )
    native_z = _source(np.asarray(raw["native"])[:, :2].swapaxes(1, 2))

    result = {
        "scoreError": _max_gap(source, score),
        "scoreFlips": _sign_flips(source, score),
        "oddError": _max_gap(compiled, score),
        "oddFlips": _sign_flips(compiled, score),
        "directError": _max_gap(matched, direct),
        "directFlips": _sign_flips(matched, direct),
        "nativeError": _max_gap(native, reference),
        "nativeFlips": _date_flips(native, reference)
        + _sign_flips(native_z, expected[:, 0, :, 0]),
        "receiptError": _max_gap(receipts, expected),
        "receiptFlips": _date_flips(receipts[..., 1:], expected[..., 1:])
        + _sign_flips(receipts[..., 0], expected[..., 0]),
        "restoreError": _max_gap(receipts[:, 0], receipts[:, 2]),
        "restoreFlips": _date_flips(receipts[:, 0, :, 1:], receipts[:, 2, :, 1:])
        + _sign_flips(receipts[:, 0, :, 0], receipts[:, 2, :, 0]),
        "disabledMax": np.abs(general[..., 0]).max(),
        "forcedFlip": np.mean(general[..., 2] != general[..., 3]),
        "timedFlips": _timed(
            raw, grid, dates, score, direct, compiled, values, correction
        ),
    }
    if correction is not None:
        previous = _get(raw, "previous", score.shape)
        _get(raw, "previousLogits", logits.shape)
        reconstructed = _source(raw["previousLogits"]).astype(np.float64)
        result["previousError"] = _max_gap(previous, reconstructed)
        result["previousFlips"] = _sign_flips(previous, reconstructed)
        result["previousOddError"] = _max_gap(previous, -previous[:, :, ::-1])
    valid = (
        result["scoreError"] < 0.003
        and result["oddError"] == 0
        and result.get("previousError", 0) < 0.003
        and result.get("previousOddError", 0) == 0
        and result["directError"] < 0.001
        and result["nativeError"] < 0.003
        and result["receiptError"] < 0.003
        and result["restoreError"] < 0.003
        and result["disabledMax"] == 0
        and np.all(general[..., 1] >= 0)
        and all(v == 0 for k, v in result.items() if k.endswith("Flips"))
    )
    return {k: np.asarray(v) for k, v in {**result, "valid": bool(valid)}.items()}
