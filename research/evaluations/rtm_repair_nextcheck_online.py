"""Choose one source after the current action, update before the next action."""

import numpy as np
import rtm_repair_nextcheck_bank as source
from rtm_repair_nextcheck_value import Bank, gains

TIE = 1.0e-14


def observer(damage, available):
    """One private world per strategy. Never hand either unchecked bit to a policy."""
    damage = np.asarray(damage)
    if damage.shape != (*available.shape, 2) or damage.dtype.kind != "b":
        raise ValueError("Invalid verifier")
    last = -1

    def check(t, selected):
        nonlocal last
        if (
            t != last + 1
            or selected.shape != available.shape[:-1]
            or not np.isin(selected, [-1, 0, 1]).all()
            or not np.array_equal(selected >= 0, available[..., t])
        ):
            raise ValueError("Invalid request")
        last = t
        result = np.full(selected.shape, -1, dtype=np.int8)
        idx = np.nonzero(selected >= 0)
        result[idx] = damage[(*idx, t, selected[idx])]
        return result

    return check


def acquire(random, check, bank, setting):
    """Rows are independent. Policy axis and path axis never exchange replies."""
    if (
        random.dtype.kind != "i"
        or random.ndim < 2
        or not np.isin(random, [-1, 0, 1]).all()
        or not ((random >= 0).reshape(-1, 2).sum(-1) == 1).all()
        or random.shape[-1] % 2
    ):
        raise ValueError("Expected a single opportunity every two steps")
    grid = source.old.GRID
    a, b, period = setting
    start = grid ** (a - 1) * (1 - grid) ** (b - 1)
    start /= start.sum()
    mu = start @ grid
    rho = 1 - 1 / period
    length = random.shape[-1]
    paths = random.reshape(-1, length)
    size = (8, len(paths))
    state = np.broadcast_to(start, (*size, 2, len(grid)))
    sel = np.full((*size, length), -1, dtype=np.int8)
    answers = np.full_like(sel, -1)
    p = np.empty((*size, length, 2))
    last = np.full(size, -1, dtype=np.int8)
    streak = np.zeros(size, dtype=int)
    for t in range(length):
        state = state * rho + start / period
        mean = state @ grid
        p[:, :, t] = mean
        ids = np.flatnonzero(paths[:, t] >= 0)
        if len(ids):
            m = mean[:, ids]
            v = np.maximum(state[:, ids] @ (grid**2) - m**2, 0)
            benefit, utility = gains(m, v, mu, bank, rho=rho)
            # Calculate every score on each policy's own evidence.
            if t == length - 1:
                benefit.fill(0)
                utility.fill(0)
            coin = paths[ids, t]
            was = last[:, ids]
            alternate = np.where(was < 0, coin, 1 - was)
            pick = alternate.copy()
            pick[0] = coin
            for i, y in enumerate(
                (m * (1 - m), v, benefit, utility, benefit, utility), start=2
            ):
                delta = y[i, :, 1] - y[i, :, 0]
                use = abs(delta) > TIE
                if i >= 6:
                    use &= streak[i, ids] < 3
                pick[i] = np.where(use, delta > 0, alternate[i])
            streak[:, ids] = np.where(was == pick, streak[:, ids] + 1, 1)
            last[:, ids] = pick
            sel[:, ids, t] = pick
        bit = check(t, sel[:, :, t].copy())
        if (
            bit.shape != size
            or not np.isin(bit, [-1, 0, 1]).all()
            or not np.array_equal(bit < 0, sel[:, :, t] < 0)
        ):
            raise ValueError("Unexpected answer")
        answers[:, :, t] = bit
        observed = sel[:, :, t, None] == np.arange(2)
        likelihood = np.where(bit[..., None] == 1, grid, 1 - grid)
        state *= np.where(observed[..., None], likelihood[..., None, :], 1.0)
        state /= state.sum(-1, keepdims=True)
    full = (8, *random.shape)
    return sel.reshape(full), answers.reshape(full), p.reshape(*full, 2)


def decide(data, world):
    random = world["random"]
    ticket = world["ticket"]
    obs = world["observed"]
    if (
        random.shape != (2, 32, 720)
        or ticket.shape != random.shape
        or obs.shape != (*random.shape, 2)
    ):
        raise ValueError("Unexpected trajectories")
    damage = world["damage"].reshape(-1, 720, 2)
    available = np.broadcast_to(random, (4, *random.shape))
    send = observer(
        np.broadcast_to(damage, (8, *damage.shape)),
        np.broadcast_to(available.reshape(-1, 720) >= 0, (8, len(damage), 720)),
    )
    selected, reply, p = acquire(
        available, send, Bank(data["a"], data["b"]), data["setting"]
    )
    x = data["channel"][obs]
    focus = data["q"][:, ticket][:, None, None]
    f = (1 - 2 * p) * x
    score = focus * f[..., 0] - (1 - focus) * f[..., 1]
    return {
        "selected": selected,
        "reply": reply,
        "belief": p,
        "action": np.sign(score).astype(np.int8),
    }
