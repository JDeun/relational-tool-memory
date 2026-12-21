"""R6691. Rebuild the sampled worlds, causal forecasts and recovery table."""

import numpy as np
import rtm_repair_retrust_search as search

io, PINS = search.io, search.PINS
DEST = search.file(6691, "verify")
SELECTION = "74c27b7bcf6a2437d08a20be242a8233c4fef54b"
FREEZE = "9774483abf136e35eddfd8527fcff7f3a3ff9390"


def check_worlds(v, dist, channels):
    """Reconstruct each source from the pinned seed, including substitution."""
    rng = np.random.default_rng(668801)
    mass = dist["mass"]
    reverse = channels["reverse"]
    signs = np.sign(channels["part"].sum(-1))
    np.testing.assert_array_equal(signs[reverse], -signs)
    ids = np.empty((2, 2, 32, 720, 2), dtype=int)
    for draw, group in np.ndindex(2, 2):
        p = mass[group] / mass[group].sum()
        cdf = np.cumsum(p)
        ids[draw, group] = np.searchsorted(
            cdf / cdf[-1], rng.random((32, 720, 2)), side="right"
        )
    observed, substitute = ids
    order = np.argsort(rng.random((2, 32, 15, 48)), -1).reshape(2, 32, 720)
    noise = rng.random(observed.shape)
    when = rng.integers(2, size=(2, 32, 360))
    source = rng.integers(2, size=order.shape)
    which = np.arange(720) % 2 == np.repeat(when, 2, axis=-1)
    selected = np.where(which, source, -1)
    for key, values in (
        ("ticket", order),
        ("observed", observed),
        ("selected", selected),
    ):
        np.testing.assert_array_equal(v[key], np.stack([values] * 4))
    paid = v["selected"] >= 0
    np.testing.assert_array_equal(paid.reshape(4, 2, 32, 360, 2).sum(-1), 1)
    t = np.arange(720)
    middle = (t >= 240) & (t < 480)
    clean = np.empty((4, *observed.shape), dtype=int)
    for path, j in np.ndindex(32, 2):
        focal = j == path % 2
        rates = (
            0.02 if focal else 0.07,
            np.where(middle, 0.91, 0.03) if focal else 0.08,
            np.where(t // 90 % 2 == int(not focal), 0.86, 0.06),
            0.88 if focal else 0.12,
        )
        a = observed[:, path, :, j]
        for scenario, rate in enumerate(rates):
            other = reverse[a]
            if scenario == 3:
                other = np.where(middle, substitute[:, path, :, j], other)
            clean[scenario, :, path, :, j] = np.where(
                noise[:, path, :, j] < rate, other, a
            )
    np.testing.assert_array_equal(clean, v["clean"])
    damage = signs[clean] != signs[observed]
    np.testing.assert_array_equal(damage, v["damage"])
    reply = np.where(selected == 0, damage[..., 0], damage[..., 1])
    np.testing.assert_array_equal(np.where(paid, reply, -1), v["reply"])
    return paid.sum(-1), damage


def forecast(selected, reply, setting):
    """Reconstruct both posteriors by jumps between paid observations."""
    grid = np.arange(1, 40, 2) / 40
    settings = np.array([(1, 3, 96), setting], float)
    a, b, period = settings.T[:, :, None]
    prior = grid ** (a - 1) * (1 - grid) ** (b - 1)
    prior /= prior.sum(-1, keepdims=True)
    shape = selected.shape
    ids = selected.reshape(-1, shape[-1])
    bits = reply.reshape(ids.shape)
    n, length = ids.shape
    result = np.empty((4, n, length, 2))
    survival = (1 - 1 / period) ** np.arange(length + 1)
    for j in range(2):
        last = np.full(n, -1)
        posterior = np.broadcast_to(prior[:, None], (2, n, 20)).copy()
        # Prefix index is the number of past purchases of this source.
        paid = ids == j
        row, time = np.nonzero(paid)
        before = np.cumsum(paid, axis=1) - paid
        hits = np.zeros((n, length + 1), dtype=np.int64)
        hits[row, before[row, time] + 1] = bits[row, time]
        hits = hits.cumsum(1)
        for output, window in ((2, 16), (3, length)):
            start = np.maximum(before - window, 0)
            count = np.take_along_axis(hits, before, 1) - np.take_along_axis(
                hits, start, 1
            )
            result[output, ..., j] = (1 + count) / (4 + before - start)
        for t in range(length):
            keep = survival[:, t - last, None]
            law = prior[:, None] + keep * (posterior - prior[:, None])
            result[:2, :, t, j] = (law * grid).sum(-1)
            checked = np.flatnonzero(paid[:, t])
            # Current feedback first enters the law for a subsequent request.
            weight = np.where(bits[checked, t, None] == 1, grid, 1 - grid)
            update = law[:, checked] * weight
            posterior[:, checked] = update / update.sum(-1, keepdims=True)
            last[checked] = t
    return result.reshape(4, *shape, 2)


def differences(x, y):
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("Invalid result shape or value")
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12, equal_nan=False)
    return np.abs(x - y)


def actions(z, p, q, parts):
    """Use the stored floats for exact ties after independently checking p."""
    evidence = parts.sum(-1)[z["observed"]]
    if q.shape != (2, 48) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Invalid source probabilities")
    first = q[:, z["ticket"]]
    positive = first * evidence[..., 0]
    negative = (1 - first) * evidence[..., 1]
    decisions = []
    for method in range(6):
        if method == 5:
            x, y = positive, negative
        else:
            w = 1 - 2 * p[1 if method == 4 else method]
            if method == 4:
                w = np.maximum(w, 0)
            x, y = positive * w[..., 0], negative * w[..., 1]
        decisions.append((x > y).astype(np.int8) - (x < y).astype(np.int8))
    return np.stack(decisions, 1).astype(np.int8)


def recovery(z, action, topic, family, cases, point):
    """Average actual payoffs, marginalizing the two latent source directions."""
    result = np.empty(action.shape[:-1])
    for scenario, group in np.ndindex(4, 2):
        ticket = z["ticket"][scenario, group]
        events = cases[group, z["clean"][scenario, group]]
        total = events.sum(-1, keepdims=True)
        if np.any(total <= 0):
            raise ValueError("Unreachable history")
        events = events / total
        values = np.zeros((*ticket.shape, 2))
        for left, right in np.ndindex(2, 2):
            joint = events[..., 0, left] * events[..., 1, right]
            high = np.where(topic[ticket] == 0, left, 1 - right)
            values += joint[..., None] * point[family[ticket], :, high]
        sign = action[:, :, scenario, group]
        payoff = np.where(sign == 1, values[..., 0], values[..., 1])
        result[:, :, scenario, group] = np.where(
            sign == 0, values.mean(-1), payoff
        ).mean(-1)
    return result


def report():
    sources = {}

    def load(n, label):
        path = (
            search.file(n, label)
            if n >= 6686
            else io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        )
        sources[n] = PINS[n]
        return io.load(path, PINS[n])

    selected = load(6687, "select")
    setting = selected["setting"]
    np.testing.assert_array_equal(setting, [0.5, 1.5, 96])
    z = load(6688, "stream")
    dist = load(6441, "source-mass")
    channels = load(6412, "reweight-channel")
    paid, damage = check_worlds(z, dist, channels)
    prediction = load(6689, "predict")
    p = prediction["p"]
    expected = forecast(z["selected"], z["reply"], setting)
    error = differences(expected, p)
    scored = load(6690, "score")
    brier = np.square(expected - damage).mean(-1).mean(-1)
    brier_error = differences(brier, scored["brier"])
    q = load(6591, "replica-trust")["q"]
    sign = actions(z, p, q, channels["part"])
    frozen = prediction["action"]
    if frozen.shape != sign.shape or frozen.dtype != np.int8:
        raise ValueError("Invalid decision table")
    if "action" in scored:
        np.testing.assert_array_equal(frozen, scored["action"])
    mismatches = (sign != frozen).sum(-1)
    if mismatches.any():
        raise ValueError("Action mismatch")
    value = recovery(
        z,
        sign,
        load(6596, "replica-score")["topic"],
        load(6587, "replica-data")["family"],
        dist["cases"],
        load(6402, "focus-score")["point"],
    )
    reward_error = differences(value, scored["reward"])
    return {
        "run": 6691,
        "registration": search.REG,
        "selection": SELECTION,
        "freeze": FREEZE,
        "sources": [sources[k] for k in sorted(sources)],
        "layout": "One purchase per pair of requests. Errors over all paths. Forecast maxima per method, Brier and action mismatches by path, recovery from conditional joint masses and the tool outcome table.",
    }, {
        "paid": paid,
        "forecastMax": error.max(axis=(1, 2, 3, 4, 5)),
        "brierError": brier_error,
        "mismatch": mismatches,
        "rewardError": reward_error,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
