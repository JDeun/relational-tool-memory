"""R9168. Independent audit of first-tenant single and grouped CPU inference."""

import numpy as np
import rtm_repair_memodayquerycost_measure as data


def _layout(raw):
    for key, shape in (
        ("order", (4, 8)),
        ("arms", (4, 4)),
        ("single", (32, 2)),
        ("ticks", (32, 4, 3, 2, 2)),
        ("tokens", (32, 4, 3)),
        ("padded", (32, 4, 3)),
        ("clone", (32, 4, 3)),
        ("peak", (4, 4, 3)),
        ("load", (4, 4)),
        ("setup", (4, 4)),
        ("bytes", (4, 4)),
    ):
        if raw[key].shape != shape or raw[key].dtype.kind not in "iu":
            raise ValueError(f"Invalid {key} layout")
    rng = np.random.default_rng(916601)
    if not np.array_equal(raw["order"], rng.permutation(32).reshape(4, 8)):
        raise ValueError("Incorrect policy assignment")
    if not np.array_equal(raw["single"], rng.integers(4, size=(32, 2))):
        raise ValueError("Incorrect single-report assignment")
    arms = raw["arms"]
    first = np.array([0, 1, 3, 2])
    if any(not np.array_equal((first + i) % 4, row) for i, row in enumerate(arms)):
        raise ValueError("Incorrect counterbalanced process order")
    peak = raw["peak"]
    if (
        np.any(raw["load"] <= 0)
        or np.any(raw["setup"] <= 0)
        or np.any(peak <= 0)
        or np.any(peak[:, :, 1:] < peak[:, :, :-1])
    ):
        raise ValueError("Invalid load, setup or process high-water measurements")

    # Two language-specific double readers, each with one coefficient vector,
    # mean, scale and intercept. Only erasure omits the two-hop relation buffers.
    reader = 2 * (3 * 1024 + 1) * 8
    memory = 2 * 64 * (6 * 8 + 4)
    if np.any(raw["bytes"] != reader + np.array([memory, memory, 0, memory])):
        raise ValueError("Wrong retained parameter or relation bytes")
    tokens, padded, clone = raw["tokens"], raw["padded"], raw["clone"]
    if (
        np.any(tokens <= 0)
        or np.any(tokens != tokens[:, :1])
        or np.any(padded != padded[:, :1])
        or np.any(padded < tokens)
        or np.any(padded[..., :2] != tokens[..., :2])
        or np.any(padded[..., 2] % 8)
        or np.any(padded[..., 2] // 8 < tokens[..., :2].max(axis=2))
        or np.any(tokens[..., 2] < tokens[..., :2].sum(axis=2))
    ):
        raise ValueError("Mismatched inputs or invalid padding")
    if (
        np.any(clone[:, 1:] != 0)
        or np.any(clone[:, 0] <= 0)
        or np.any(clone[:, 0] % padded[:, 0] != 0)
        or np.any(clone[:, 0] // padded[:, 0] != 8192)
    ):
        raise ValueError("Invalid query copy accounting")


def _durations(raw):
    ticks = raw["ticks"]
    if ticks.dtype != np.int64:
        raise ValueError("Expected int64 nanosecond timestamps")
    # Wall timestamps span all processes. CPU counters restart in each child.
    last_wall = 0
    for section, policies in enumerate(raw["order"]):
        for arm in raw["arms"][section]:
            last_cpu = 0
            for position, policy in enumerate(policies):
                modes = (0, 1, 2) if position % 2 == 0 else (2, 0, 1)
                for mode in modes:
                    (w0, w1), (c0, c1) = ticks[policy, arm, mode]
                    if not (last_wall <= w0 < w1 and last_cpu <= c0 < c1):
                        raise ValueError("Nonpositive, overlapping or unordered clocks")
                    last_wall, last_cpu = w1, c1
    return (ticks[..., 1] - ticks[..., 0]).astype(float)


def _responses(raw, policy, labels):
    measured = raw["scores"]
    signs = policy["direction"][0, 0]
    if (
        measured.shape != (32, 4, 10)
        or measured.dtype.kind != "f"
        or not np.isfinite(measured).all()
        or labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or signs.shape != (64,)
        or not np.isin(signs, (-1, 1)).all()
    ):
        raise ValueError("Invalid scores, directions or report labels")
    target = ((signs[:, None] > 0) == labels).reshape(32, 1, 8)
    full = policy["scores"][0, [0, 4, 1, 6], 0].astype(float)
    if full.shape != (4, 64, 4) or not np.isfinite(full).all():
        raise ValueError("Missing clean R9159 scores")
    full = full.reshape(4, 32, 8).transpose(1, 0, 2)
    chosen = raw["single"].astype(int)[:, None, :] + np.array([0, 4])
    answers = measured > 0
    counts = np.empty((32, 2, 4), int)
    mismatches = np.empty((2, 4), int)
    maximum = np.empty((2, 4))
    for mode, segment in enumerate((slice(0, 2), slice(2, 10))):
        if mode == 0:
            reference = np.take_along_axis(full, chosen, axis=2)
            truth = np.take_along_axis(target, chosen, axis=2)
        else:
            reference, truth = full, target
        observed = answers[..., segment]
        counts[:, mode] = (observed == truth).sum(axis=-1)
        mismatches[mode] = (observed != (reference > 0)).sum(axis=(0, 2))
        maximum[mode] = np.abs(measured[..., segment] - reference).max(axis=(0, 2))
    return counts, mismatches, maximum


def _percentile(x, numerator, denominator):
    ordered = np.sort(x, axis=0)
    i, r = divmod((len(ordered) - 1) * numerator, denominator)
    return ((denominator - r) * ordered[i] + r * ordered[i + 1]) / denominator


def _ratios(hits, elapsed):
    if np.any(hits[..., 1:] <= 0) or np.any(elapsed <= 0):
        raise ValueError("Undefined throughput ratio")
    rates = hits[..., None] / (elapsed / 1e9)
    return rates[..., :1, :] / rates[..., 1:, :]


def _bootstrap(counts, durations):
    draws = np.random.default_rng(916705).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in draws])
    hits = (weights @ counts.reshape(32, 8)).reshape(-1, 2, 4)
    total = (weights @ durations.reshape(32, 16)).reshape(-1, 2, 4, 2)
    ratios = _ratios(hits, total)
    return np.stack([_percentile(ratios, q, 40) for q in (1, 39)], axis=-1)


def check(raw, policy, labels, expected):
    _layout(raw)
    ns = _durations(raw)
    counts, mismatch, maximum = _responses(raw, policy, labels)
    hits = counts.sum(axis=0)
    if np.any(hits <= 0):
        raise ValueError("Time per correct action is undefined")
    # Each single is one latency observation. Resampling instead treats the
    # two singles and one eight-report batch as one policy cluster.
    windows = (np.concatenate([ns[:, :, 0], ns[:, :, 1]]), ns[:, :, 2])
    p50 = np.stack([_percentile(w, 1, 2) for w in windows]) / 1e6
    p95 = np.stack([_percentile(w, 19, 20) for w in windows]) / 1e6
    durations = np.stack([ns[:, :, 0] + ns[:, :, 1], ns[:, :, 2]], axis=1)
    elapsed = durations.sum(axis=0)
    seconds = elapsed / 1e9
    rates = hits[..., None] / seconds
    actions = np.array([64, 256])
    throughput = actions[:, None, None] / seconds
    ratio = _ratios(hits, elapsed)
    ci = _bootstrap(counts, durations)
    # The memory criterion uses the median of four independent process peaks.
    rss = _percentile(raw["peak"][:, :, -1].astype(float), 1, 2)
    passed = np.empty((2, 3), bool)
    for mode, comparator in np.ndindex(2, 3):
        j = comparator + 1
        lost = int(hits[mode, j]) - int(hits[mode, 0])
        passed[mode, comparator] = (
            100 * lost <= actions[mode]
            and np.min(ratio[mode, comparator]) >= 1.05
            and np.min(ci[mode, comparator, :, 0]) > 1
            and p95[mode, 0, 0] <= 1.05 * p95[mode, j, 0]
            and rss[0] <= 1.05 * rss[j]
        )
    for key, value in (("hits", hits), ("mismatch", mismatch), ("passed", passed)):
        if np.shape(expected[key]) != value.shape:
            raise ValueError(f"Incorrect {key} layout")
        np.testing.assert_array_equal(expected[key], value, err_msg=key)
    for key, value in (
        ("maxError", maximum),
        ("p50", p50),
        ("p95", p95),
        ("seconds", seconds),
        ("rates", rates),
        ("throughput", throughput),
        ("msPerCorrect", 1000 * seconds / hits[..., None]),
        ("rss", rss),
        ("ratio", ratio),
        ("ci", ci),
    ):
        if np.shape(expected[key]) != value.shape:
            raise ValueError(f"Incorrect {key} layout")
        np.testing.assert_allclose(
            expected[key], value, atol=1e-10, rtol=1e-10, equal_nan=False, err_msg=key
        )
    return {
        "reproduced": np.array(True),
        "mismatch": mismatch,
        "maxError": maximum,
        "ratio": ratio,
        "ci": ci,
        "passed": passed,
    }


def report():
    result = check(
        data.read(9166), data.source.read(9159), data.source.labels(), data.read(9167)
    )
    return {
        "run": 9168,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9155, 9157, 9159, 9166, 9167)],
        "layout": "Independent checks of process order, wall and CPU clocks, "
        "token counts, retained and copied bytes, RSS medians, first-tenant "
        "actions and paired policy intervals. Single and batch gates are separate.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(9168, "verify"), *report())
