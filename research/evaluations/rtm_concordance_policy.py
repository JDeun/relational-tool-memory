"""Budgeted mapping checks with distinct forecasts under the two possible roles."""

import numpy as np

RULES = ("own", "common", "repeat", "skip")
CAP = 3
PRICE = 0.04


def _law(obs):
    grid = np.asarray(obs["grid"])
    if (
        grid.shape != (4096, 12)
        or not np.isin(grid, [0, 1]).all()
        or len(np.unique(grid.astype(int) @ (1 << np.arange(12)))) != 4096
    ):
        raise ValueError("Expected every binary alert configuration exactly once")
    grid = grid.astype(int)
    joint = np.outer([0.75, 0.25], [0.75, 0.25])
    bit = np.array([[0, 1], [1, 0]])
    mass = np.array([0.625, 0.375])
    conditional = np.stack([joint * (bit == b) / mass[b] for b in (0, 1)])
    expected = {
        "world": joint,
        "alert": mass,
        "conditional": conditional,
        "q": np.array([0.1, 0.5]),
        "weight": mass[grid].prod(axis=-1),
    }
    for name, reference in expected.items():
        actual = np.asarray(obs[name])
        if actual.shape != reference.shape or not np.allclose(
            actual, reference, atol=1e-15, rtol=0
        ):
            raise ValueError("Incorrect alert law: " + name)
    if "observed" in obs and not np.array_equal(
        obs["observed"], np.broadcast_to(bit[:, :, None], (2, 2, 2, 12))
    ):
        raise ValueError("Unexpected initial compound code")
    return grid


def _mix(pair, q):
    return (1 - q) * pair[..., 0, :] + q * pair[..., 1, :]


def prepare(prob, obs):
    """Plan only from predictions and the public distribution of alert patterns."""
    grid = _law(obs)
    p = np.asarray(prob, dtype=float)
    if (
        p.ndim != 4
        or p.shape[0] != 2
        or p.shape[1] < 2
        or p.shape[2:] != (2, 48)
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Expected two model-specific role probabilities per question")
    response = p.reshape(2, p.shape[1], 2, 12, 4)
    q = np.asarray(obs["q"])
    power = ((response[:, :, 0] - response[:, :, 1]) ** 2).sum(axis=-1)
    value = power[:, :, None, :] * (q * (1 - q))[grid]
    order = np.argsort(-value, kind="stable", axis=-1)
    choose = np.zeros_like(value, dtype=bool)
    np.put_along_axis(choose, order[..., :CAP], True, axis=-1)
    choose &= value > PRICE
    mask = np.zeros((2, p.shape[1], 4, 4096, 12), dtype=bool)
    mask[:, :, 0] = choose
    mask[:, :, 1] = choose[:, 1:2]
    mask[:, :, 2] = choose
    union = mask.any(axis=(0, 1, 3))
    initial = np.stack([_mix(response.swapaxes(2, 3), r) for r in q], axis=2)
    return {
        "prob": p,
        "response": response,
        "power": power,
        "initial": initial,
        "mask": mask,
        "request": np.stack([union[0] | union[1], union[2]]),
    }


def _posterior(pair, prior, bit, evidence):
    """Rebuild the belief after adding or withdrawing one actual observation."""
    order, flip = np.indices((2, 2))
    consistent = (order ^ flip) == bit
    for kind, reply in evidence.items():
        if reply not in (0, 1) or kind not in (0, 1):
            raise ValueError("Unavailable check")
        consistent &= (flip if kind == 0 else order ^ flip) == reply
    mass = prior * consistent
    if not mass.sum() > 0:
        raise ValueError("Incompatible evidence")
    post = mass / mass.sum()
    return _mix(pair, post[:, 1].sum()), post


def _checked(pair, prior, bit, kind, reply, initial):
    evidence = {kind: reply}
    checked, post = _posterior(pair, prior, bit, evidence)
    if np.count_nonzero(post) != 1 + kind:
        raise ValueError("Incorrect cause identification")
    np.testing.assert_array_equal(checked, initial if kind else pair[:, reply])
    del evidence[kind]
    withdrawn, _ = _posterior(pair, prior, bit, evidence)
    np.testing.assert_array_equal(withdrawn, initial)
    evidence[kind] = reply
    restored, revised = _posterior(pair, prior, bit, evidence)
    np.testing.assert_array_equal(restored, checked)
    np.testing.assert_array_equal(revised, post)
    return checked


def _events(events, request):
    truth, replies = np.asarray(events["truth"]), np.asarray(events["probe"])
    if (
        truth.shape != (2, 2, 48)
        or not np.isin(truth, (0, 1)).all()
        or not np.array_equal(truth[1], 1 - truth[0])
        or not np.array_equal(truth[:, 1], 1 - truth[:, 0])
        or replies.shape != (2, 2, 2, 2, 12)
        or not np.isin(replies, (0, 1, 2)).all()
        or not np.array_equal(replies[:, 0], replies[:, 1])
        or not np.array_equal(
            replies == 2, np.broadcast_to(~request[:, None, None, None], replies.shape)
        )
    ):
        raise ValueError("Invalid targets or unexpected purchase response")
    return truth[0].reshape(2, 12, 4), replies[:, 0]


def evaluate(v, obs, events):
    """Price selected evidence only, integrating over the other eleven alerts."""
    frozen = prepare(v["prob"], obs)
    for name, expected in frozen.items():
        if v[name].dtype != expected.dtype or not np.array_equal(v[name], expected):
            raise ValueError("Changed plan: " + name)
    truth, replies = _events(events, v["request"])
    grid = obs["grid"]
    # Joint mass of buying at this tool and observing each of its two alert bits.
    mass = np.stack(
        [
            np.einsum("marxt,xt->mart", v["mask"], obs["weight"][:, None] * (grid == b))
            for b in (0, 1)
        ],
        axis=-2,
    )
    tool = np.zeros((*mass.shape[:3], 12))
    restored = 0
    for order, flip, t in np.ndindex(2, 2, 12):
        bit = order ^ flip
        y = truth[flip, t]
        initial = v["initial"][:, :, bit, t]
        err = ((initial - y) ** 2).mean(-1)
        risk = np.broadcast_to(
            err[:, :, None] * obs["alert"][bit], tool.shape[:3]
        ).copy()
        for rule, kind in enumerate((0, 0, 1)):
            bought = mass[:, :, rule, bit, t]
            paid = bought > 0
            if not paid.any():
                continue
            reply = int(replies[kind, order, flip, t])
            if reply != (bit if kind else flip):
                raise ValueError("Actual check inconsistent with the controlled tool")
            # A union request is not a free observation for other policies.
            checked = _checked(
                v["response"][:, :, :, t][paid],
                obs["world"],
                bit,
                kind,
                reply,
                initial[paid],
            )
            updated = ((checked - y) ** 2).mean(-1) + PRICE / 4
            risk[:, :, rule][paid] += bought[paid] * (updated - err[paid])
            restored += int(paid.sum())
        tool[..., t] += risk * obs["conditional"][bit, order, flip]

    count = mass.sum(axis=(-2, -1))
    cost = tool.mean(-1)
    np.testing.assert_allclose(
        cost[:, :, 2] - cost[:, :, 3], count[:, :, 2] * PRICE / 48, rtol=0, atol=1e-12
    )
    paired = tool - tool[:, :1]
    delta = paired.mean(-1)
    se = paired.std(axis=-1, ddof=1) / np.sqrt(12)
    return {
        "tool": tool,
        "cost": cost,
        "mean": cost,
        "mass": mass,
        "count": count,
        "delta": delta,
        "se": se,
        "passes": (delta >= 0.005) & (delta - 2 * se > 0),
        "restoreChecks": np.array(restored),
    }
