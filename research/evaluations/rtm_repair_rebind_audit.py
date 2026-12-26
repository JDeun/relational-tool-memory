"""Reconstruct the observable swap experiment and pre-check three-state beliefs."""

import numpy as np

SHAPE = (2, 32, 720)


def _posterior(paid, disagreement, reply):
    """Jump between purchased bits and interpolate unobserved times by survival."""
    n = 64
    start = np.array([0.9, 0.05, 0.05])
    times = np.nonzero(paid.reshape(n, 720))[1].reshape(n, 360)
    # Index zero denotes no previous inspection. Every other entry is posterior
    # to a paid reply at exactly the corresponding timestamp.
    clock = np.column_stack([np.full(n, -1), times])
    post = np.empty((5, n, 361, 3))
    post[:, :, 0] = start
    d = disagreement[paid].reshape(n, 360)
    bit = reply[:, paid].reshape(5, n, 360)
    survival = (95 / 96) ** np.arange(721)
    for k in range(360):
        elapsed = clock[:, k + 1] - clock[:, k]
        prior = start + survival[elapsed, None] * (post[:, :, k] - start)
        # With a mismatch, a positive bit favours a true swap. Without one,
        # swaps and normal assignment are indistinguishable.
        seen = bit[:, :, k].astype(bool)
        likelihood = np.empty_like(prior)
        likelihood[..., 0] = np.where(seen, 0.03, 0.97)
        likelihood[..., 1] = np.where(seen == d[:, k], 0.97, 0.03)
        likelihood[..., 2] = 0.5
        mass = prior * likelihood
        post[:, :, k + 1] = mass / mass.sum(-1, keepdims=True)
    mask = paid.reshape(n, 720)
    before = mask.cumsum(-1) - mask
    path = np.arange(n)[:, None]
    age = np.arange(720) - clock[path, before]
    if age.min() < 1:
        raise ValueError("A reply preceded its purchase")
    belief = start + survival[age, None] * (post[:, path, before] - start)
    return belief.reshape(5, *SHAPE, 3)


def check(world, channel, prediction):
    """Check the shared observations, exact budget, delayed filter and paired actions."""
    channel = np.asarray(channel)
    if channel.ndim != 1 or not channel.size or not np.isfinite(channel).all():
        raise ValueError("Invalid channel table")

    def field(key, shape, kind):
        x = np.asarray(world[key])
        if x.shape != shape or x.dtype.kind not in kind:
            raise ValueError(f"Invalid {key}")
        return x

    observed = field("observed", (*SHAPE, 2), "iu")
    fresh = field("fresh", observed.shape, "iu")
    clean = field("clean", (5, *observed.shape), "iu")
    for ids in (observed, fresh, clean):
        if ids.min() < 0 or ids.max() >= len(channel) or np.any(channel[ids] == 0):
            raise ValueError("Unknown record or ambiguous direction")
    ticket = field("ticket", SHAPE, "iu")
    blocks = ticket.reshape(-1, 48)
    np.testing.assert_array_equal(
        np.sort(blocks), np.tile(np.arange(48), (len(blocks), 1))
    )
    onset = field("onset", SHAPE[:2], "iu")
    end = field("end", SHAPE[:2], "iu")
    if np.any((onset < 0) | (onset >= end) | (end > 720)):
        raise ValueError("Invalid interval")
    inside = (np.arange(720) >= onset[..., None]) & (np.arange(720) < end[..., None])
    mix = field("mix", SHAPE, "b")
    for k in range(5):
        np.testing.assert_array_equal(clean[k][~inside], observed[~inside])
    np.testing.assert_array_equal(clean[0], observed)
    np.testing.assert_array_equal(clean[1][inside], observed[inside][:, ::-1])
    np.testing.assert_array_equal(clean[2][inside], fresh[inside])
    np.testing.assert_array_equal(clean[3][mix], clean[1][mix])
    np.testing.assert_array_equal(clean[3][~mix], clean[2][~mix])
    values = channel[observed]
    np.testing.assert_array_equal(np.abs(channel[clean[4]]), np.abs(values))
    np.testing.assert_array_equal(
        np.sign(channel[clean[4]]), np.sign(channel[clean[1]])
    )
    damage = (channel[clean] < 0) != (values < 0)
    np.testing.assert_array_equal(damage, field("damage", clean.shape, "b"))

    selected = field("selected", SHAPE, "i")
    if not np.isin(selected, [-1, 0, 1]).all():
        raise ValueError("Invalid audit choice")
    paid = selected >= 0
    np.testing.assert_array_equal(paid.reshape(-1, 2).sum(-1), 1)
    order = selected[paid].reshape(64, 360)
    np.testing.assert_array_equal(order[:, 1:] + order[:, :-1], 1)
    noise = field("noise", SHAPE, "b")
    reply = field("reply", (5, *SHAPE), "i")
    np.testing.assert_array_equal(reply[:, ~paid], -1)
    for j in (0, 1):
        mask = selected == j
        np.testing.assert_array_equal(
            reply[:, mask], damage[..., j][:, mask] ^ noise[mask]
        )
    np.testing.assert_array_equal(reply[1], reply[4])

    actual = np.asarray(prediction["prob"])
    actions = np.asarray(prediction["action"])
    if (
        actual.shape != (5, *SHAPE, 3)
        or not np.isfinite(actual).all()
        or np.any((actual < 0) | (actual > 1))
        or actions.shape != (2, 6, 5, *SHAPE)
        or not np.isin(actions, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid beliefs or signed decisions")
    disagreement = (values[..., 0] < 0) != (values[..., 1] < 0)
    expected = _posterior(paid, disagreement, reply)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(actual[1], actual[4])
    np.testing.assert_array_equal(actions[:, :, 1], actions[:, :, 4])
    return {
        "probError": np.abs(expected - actual).max(axis=(-1, -2)),
        "paid": paid.sum(-1),
    }
