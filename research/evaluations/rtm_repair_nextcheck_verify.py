"""R6706. Independent schedule, paid feedback and numerical replay."""

import numpy as np
import rtm_repair_nextcheck_bank as src
import rtm_repair_retrust_verify as prior

io, PINS = src.io, src.PINS
DEST = src.file(6706, "verify")
PATHS = (4, 2, 32, 720)


def stream(world, dist, channels):
    """Replay the random tape and each path's changes without the generator."""
    rng = np.random.default_rng(670301)
    ids = np.empty((2, 2, 32, 720, 2), int)
    for k, g in np.ndindex(2, 2):
        p = dist["mass"][g]
        cdf = np.cumsum(p / p.sum())
        ids[k, g] = np.searchsorted(
            cdf / cdf[-1], rng.random((32, 720, 2)), side="right"
        )
    seen, substitute = ids
    noise = rng.random(seen.shape)
    ticket = np.argsort(rng.random((2, 32, 15, 48)), axis=-1).reshape(2, 32, 720)
    when = np.repeat(rng.integers(2, size=(2, 32, 360)), 2, axis=-1)
    offer = when == np.arange(720) % 2
    coin = rng.integers(2, size=ticket.shape)
    onset = rng.integers(150, 231, size=(2, 32))
    end = rng.integers(450, 531, size=(2, 32))
    duration = rng.integers(55, 126, size=(2, 32, 14))
    for key, expected in (
        ("observed", seen),
        ("ticket", ticket),
        ("offer", offer),
        ("coin", coin),
        ("random", np.where(offer, coin, -1)),
        ("onset", onset),
        ("end", end),
        ("durations", duration),
    ):
        np.testing.assert_array_equal(world[key], expected)
    sign = np.sign(channels["part"].sum(-1))
    opposite = channels["reverse"][seen]
    np.testing.assert_array_equal(sign[opposite], -sign[seen])
    rates = np.empty((*PATHS, 2))
    redraw = np.ones(ticket.shape, bool)
    for g, p in np.ndindex(2, 32):
        middle = slice(onset[g, p], end[g, p])
        redraw[g, p, middle] = False
        focal = p % 2
        segment = np.repeat(np.arange(14), duration[g, p])[:720]
        for i in range(2):
            f = focal ^ i
            rates[0, g, p, :, i] = (0.035, 0.065)[f]
            rates[1, g, p, :, i] = (0.04, 0.07)[f]
            if not f:
                rates[1, g, p, middle, i] = 0.83
            rates[2, g, p, :, i] = np.where(segment % 2 == f, 0.81, 0.05)
            rates[3, g, p, :, i] = (0.84, 0.09)[f]
    np.testing.assert_array_equal(world["replace"], redraw)
    np.testing.assert_array_equal(world["rates"], rates)
    altered = np.broadcast_to(opposite, rates.shape).copy()
    altered[3, redraw] = substitute[redraw]
    clean = np.where(noise < rates, altered, seen)
    np.testing.assert_array_equal(world["clean"], clean)
    damage = sign[clean] != sign[seen]
    np.testing.assert_array_equal(world["damage"], damage)
    return damage


def spacing(selected):
    """Use virtual purchases immediately outside both ends of the stream."""
    count = np.zeros((*selected.shape[:-1], 2), int)
    gap = np.empty_like(count)
    for row in np.ndindex(selected.shape[:-1]):
        for j in range(2):
            calls = np.flatnonzero(selected[row] == j)
            count[row][j] = len(calls)
            gap[row][j] = (
                np.diff(calls, prepend=-1, append=selected.shape[-1]).max() - 1
            )
    return count, gap


def purchases(world, prediction, damage):
    """Check eligibility, returned bits and hard choice constraints only."""
    sel, reply = prediction["selected"], prediction["reply"]
    for x in (sel, reply):
        if (
            x.shape != (8, *PATHS)
            or x.dtype.kind != "i"
            or not np.isin(x, [-1, 0, 1]).all()
        ):
            raise ValueError("Malformed purchases or replies")
    paid = sel >= 0
    np.testing.assert_array_equal(paid, np.broadcast_to(world["offer"], sel.shape))
    np.testing.assert_array_equal(paid.reshape(-1, 2).sum(-1), 1)
    actual = np.where(sel == 0, damage[..., 0], damage[..., 1])
    np.testing.assert_array_equal(reply, np.where(paid, actual, -1))
    np.testing.assert_array_equal(sel[0], np.broadcast_to(world["random"], PATHS))
    sequence = sel[paid].reshape(8, *PATHS[:-1], 360)
    np.testing.assert_array_equal(sequence[1, ..., 0], sequence[0, ..., 0])
    np.testing.assert_array_equal(sequence[1, ..., 1:], 1 - sequence[1, ..., :-1])
    last = np.lib.stride_tricks.sliding_window_view(sequence[6:], 4, axis=-1)
    if (last == last[..., :1]).all(-1).any():
        raise ValueError("More than three consecutive purchases of one source")
    count, gap = spacing(sel)
    np.testing.assert_array_equal(count.sum(-1), 360)
    return count, gap


def reconstruct(bank, world, prediction, damage):
    """Regenerate beliefs from strictly earlier purchases before reading actions."""
    p = prediction["belief"]
    actions = prediction["action"]
    if (
        p.shape != (8, *PATHS, 2)
        or p.dtype.kind != "f"
        or not np.isfinite(p).all()
        or np.any((p <= 0) | (p >= 1))
        or actions.shape != (2, 8, *PATHS)
        or actions.dtype.kind != "i"
        or not np.isin(actions, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid beliefs or actions")
    np.testing.assert_array_equal(bank["setting"], [0.5, 1.5, 96])
    q = bank["q"][:, world["ticket"]][:, None]
    values = bank["channel"][world["observed"]]
    forecast_error = np.empty((8, *PATHS[:-1]))
    brier = np.empty_like(forecast_error)
    mismatch = np.empty(actions.shape[:-1], int)
    for i in range(8):
        belief = prior.forecast(
            prediction["selected"][i], prediction["reply"][i], bank["setting"]
        )[1]
        forecast_error[i] = prior.differences(belief, p[i]).max(axis=(-1, -2))
        brier[i] = np.square(belief - damage).mean(-1).mean(-1)
        # Use the verified saved float for exact sign ties at machine precision.
        x = q * (values[..., 0] * (1 - 2 * p[i, ..., 0]))
        y = (1 - q) * (values[..., 1] * (1 - 2 * p[i, ..., 1]))
        expected = (x > y).astype(np.int8) - (x < y).astype(np.int8)
        mismatch[:, i] = (expected != actions[:, i]).sum(-1)
    if mismatch.any():
        raise ValueError(
            "Action does not follow verified beliefs and observed evidence"
        )
    return forecast_error, brier, mismatch


def report():
    sources = {}

    def load(n, key):
        path = (
            src.file(n, key)
            if n >= 6701
            else io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{key}.json"
        )
        sources[n] = PINS[n]
        return io.load(path, PINS[n])

    bank = load(6701, "bank")
    world = load(6703, "stream")
    prediction = load(6704, "predict")
    dist = load(6441, "source-mass")
    channels = load(6412, "reweight-channel")
    np.testing.assert_array_equal(bank["channel"], channels["part"].sum(-1))
    np.testing.assert_array_equal(bank["q"], load(6591, "replica-trust")["q"])
    damage = stream(world, dist, channels)
    count, gap = purchases(world, prediction, damage)
    error, brier, mismatch = reconstruct(bank, world, prediction, damage)
    reward = prior.recovery(
        {"ticket": np.broadcast_to(world["ticket"], PATHS), "clean": world["clean"]},
        prediction["action"],
        load(6596, "replica-score")["topic"],
        load(6587, "replica-data")["family"],
        dist["cases"],
        load(6402, "focus-score")["point"],
    )
    score = load(6705, "score")
    np.testing.assert_array_equal(count, score["count"])
    np.testing.assert_array_equal(gap, score["gap"])
    return {
        "run": 6706,
        "registration": src.REG,
        "selection": PINS[6702],
        "freeze": PINS[6704],
        "sources": [sources[k] for k in sorted(sources)],
        "layout": "Reconstructed schedules and paid bits. Counts and longest unchecked runs include both edges. Belief maxima, Brier discrepancies, action mismatches and recovery errors per path. Individual policy rankings are outside this numerical audit.",
    }, {
        "count": count,
        "gap": gap,
        "forecastMax": error,
        "mismatch": mismatch,
        "brierError": prior.differences(brier, score["brier"]),
        "rewardError": prior.differences(reward, score["reward"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
