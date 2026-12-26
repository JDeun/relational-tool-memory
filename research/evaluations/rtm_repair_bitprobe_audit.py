"""Independent reconstruction of R6715–16, jumping between paid observations."""

import numpy as np

SHAPE = (2, 32, 720)
START = np.array([0.90, 0.025, 0.05, 0.025])


def _field(table, key, shape, kind):
    x = np.asarray(table[key])
    if x.shape != shape or x.dtype.kind not in kind:
        raise ValueError(f"Invalid {key}")
    return x


def _world(w, channel):
    ids = _field(w, "observed", (*SHAPE, 2), "iu")
    fresh = _field(w, "fresh", ids.shape, "iu")
    clean = _field(w, "clean", (5, *ids.shape), "iu")
    for a in (ids, fresh, clean):
        if a.min() < 0 or a.max() >= len(channel) or (channel[a] == 0).any():
            raise ValueError("Unknown or unsigned record")
    onset = _field(w, "onset", SHAPE[:2], "iu")
    end = _field(w, "end", SHAPE[:2], "iu")
    if ((onset < 150) | (onset > 230) | (end < 450) | (end > 530)).any():
        raise ValueError("Invalid change interval")
    t = np.arange(720)
    active = (onset[..., None] <= t) & (t < end[..., None])
    mix = _field(w, "mix", SHAPE, "b")
    equal = np.testing.assert_array_equal
    equal(clean[0], ids)
    for k in range(1, 5):
        equal(clean[k, ~active], ids[~active])
    equal(clean[1, active], ids[active, ::-1])
    equal(clean[2, active], fresh[active])
    equal(clean[3, mix], clean[1, mix])
    equal(clean[3, ~mix], clean[2, ~mix])
    x = channel[ids]
    y = channel[clean]
    equal(np.sign(y[4]), np.sign(y[1]))
    equal(abs(y[4]) >= 0.6, abs(x) >= 0.6)
    direction = (x < 0) != (y < 0)
    magnitude = (abs(x) >= 0.6) != (abs(y) >= 0.6)
    equal(direction, _field(w, "damage", clean.shape, "b"))
    selected = _field(w, "selected", SHAPE, "i")
    if not np.isin(selected, [-1, 0, 1]).all():
        raise ValueError("Invalid source")
    paid = selected >= 0
    equal(paid.reshape(-1, 2).sum(1), 1)
    order = selected[paid].reshape(64, 360)
    equal(order[:, 1:] + order[:, :-1], 1)
    bits = _field(w, "bits", (5, *SHAPE, 2), "b")
    noise = _field(w, "noise", SHAPE, "b")
    equal(bits[:, ~paid], False)
    for j in (0, 1):
        use = selected == j
        equal(bits[..., 0][:, use], direction[..., j][:, use] ^ noise[use])
        equal(bits[..., 1][:, use], magnitude[..., j][:, use] ^ noise[use])
    equal(bits[1, ..., 0], bits[4, ..., 0])
    equal(bits[0, ..., 1], bits[4, ..., 1])
    return x, paid, selected, bits


def _info(p, likelihood):
    """Expected KL divergence of the conditional bit law from its mixture."""
    mean = np.sum(p * likelihood, axis=-1, keepdims=True)
    kl = likelihood * np.log(likelihood / mean)
    kl += (1 - likelihood) * np.log((1 - likelihood) / (1 - mean))
    return (p * kl).sum(-1)


def _replay(x, high, selected, paid, bits, ask, reply):
    pairs = x[paid].reshape(64, 360, 2)
    d = pairs[..., 0] * pairs[..., 1] < 0
    bins = abs(pairs) >= 0.6
    b = bins[..., 0] ^ bins[..., 1]
    chosen = abs(x[paid, selected[paid]]) >= 0.6
    mismatch = np.where(chosen, 1 - high, high).reshape(64, 360)
    truth = bits[:, paid].reshape(5, 64, 360, 2)
    question = ask[:, :, paid].reshape(5, 5, 64, 360)
    answer = reply[:, :, paid].reshape(question.shape)
    mask = paid.reshape(64, 720)
    times = np.nonzero(mask)[1].reshape(64, 360)
    clock = np.column_stack((np.full(64, -1), times))
    decay = (95 / 96) ** np.arange(721)
    post = np.empty((5, 5, 64, 361, 4))
    post[..., 0, :] = START
    for k in range(360):
        elapsed = clock[:, k + 1] - clock[:, k]
        prior = START + decay[elapsed, None] * (post[..., k, :] - START)
        direction = np.full((64, 4), 0.03)
        direction[:, 1] = direction[:, 3] = np.where(d[:, k], 0.97, 0.03)
        direction[:, 2] = 0.50
        magnitude = np.full_like(direction, 0.03)
        magnitude[:, 1] = np.where(b[:, k], 0.97, 0.03)
        magnitude[:, 2] += 0.94 * mismatch[:, k]
        choose = np.empty((5, 5, 64), bool)
        choose[0], choose[1] = False, True
        choose[2] = (k // 2) % 2
        choose[3] = b[:, k] & ~d[:, k]
        choose[4] = _info(prior[4], magnitude) - _info(prior[4], direction) > 1e-14
        np.testing.assert_array_equal(choose, question[..., k])
        observed = np.where(choose, truth[..., k, 1], truth[..., k, 0])
        np.testing.assert_array_equal(observed, answer[..., k])
        likelihood = np.where(choose[..., None], magnitude, direction)
        mass = prior * np.where(observed[..., None], likelihood, 1 - likelihood)
        post[..., k + 1, :] = mass / mass.sum(-1, keepdims=True)

    # Query t can only use the posterior from the last purchase strictly before t.
    earlier = mask.cumsum(-1) - mask
    row = np.arange(64)[:, None]
    age = np.arange(720) - clock[row, earlier]
    if age.min() < 1:
        raise ValueError("Noncausal observation")
    pre = START + decay[age, None] * (post[:, :, row, earlier] - START)
    return pre.reshape(5, 5, *SHAPE, 4)


def check(w, data, u):
    """Verify both potential bits, selected questions, causal priors and choices."""
    channel = np.asarray(data["channel"])
    q = _field(data, "q", (2, 48), "f")
    high = float(data["high"])
    if (
        channel.ndim != 1
        or not np.isfinite(channel).all()
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
        or not 0 <= high <= 1
    ):
        raise ValueError("Invalid observer inputs")
    x, paid, selected, bits = _world(w, channel)
    ticket = _field(w, "ticket", SHAPE, "iu")
    if not (np.sort(ticket.reshape(-1, 48), axis=-1) == np.arange(48)).all():
        raise ValueError("Unbalanced tickets")
    shape = (5, 5, *SHAPE)
    ask = _field(u, "ask", shape, "i")
    reply = _field(u, "reply", shape, "i")
    action = _field(u, "action", (2, *shape), "i")
    prob = _field(u, "prob", (*shape, 4), "f")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("Invalid state probabilities")
    np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-12, rtol=0)
    for a in (ask, reply):
        np.testing.assert_array_equal(a[:, :, ~paid], -1)
    expected = _replay(x, high, selected, paid, bits, ask, reply)
    error = np.abs(prob - expected).max(axis=(-1, -2))
    if error.max() > 1e-12:
        raise ValueError("Incorrect pre-observation probabilities")
    # Use verified stored probabilities for exact floating-point decision ties.
    a, b = x[..., 0], x[..., 1]
    same = prob[..., 0] + np.where(a * b < 0, -prob[..., 3], prob[..., 3])
    first = same * a + prob[..., 1] * b
    second = same * b + prob[..., 1] * a
    for i in range(2):
        weight = q[i, ticket]
        predicted = np.sign(first * weight - second * (1 - weight))
        np.testing.assert_array_equal(action[i], predicted)
    for method, scenario in ((0, 1), (1, 0)):
        for a in (reply, prob, *action):
            np.testing.assert_array_equal(a[method, scenario], a[method, 4])
    return {"error": error, "paid": (ask >= 0).sum(-1)}
