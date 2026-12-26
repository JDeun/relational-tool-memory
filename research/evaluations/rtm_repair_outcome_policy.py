"""R6808. Predict from paid histories and only preceding random-action outcomes."""

import numpy as np
import rtm_repair_outcome_past as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6808, "policy")
TIME = 289
EPS = 1e-12
PUBLIC = ("ticket", "q", "x", "y", "action", "bit")


def signs(score):
    return (score > EPS).astype(np.int8) - (score < -EPS)


def update(mass, likelihood):
    posterior = mass * likelihood
    posterior /= posterior.sum(-1, keepdims=True)
    return posterior * (63 / 64) + 1 / (64 * posterior.shape[-1])


def play(p, ticket, q, x, y, action, bit):
    """One model and panel. Each scenario, damage condition and path is independent."""
    if (
        p.shape != (48,)
        or ticket.ndim != 3
        or ticket.dtype.kind not in "iu"
        or not ticket.size
        or ticket.min() < 0
        or ticket.max() >= len(p)
        or q.ndim != 4
        or q.shape[1:] != ticket.shape
        or x.ndim != 4
        or x.shape[1:] != ticket.shape
        or y.shape != x.shape
        or bit.shape != q.shape
        or action.shape != ticket.shape
        or not q.size
        or not x.size
        or not all(np.isfinite(z).all() for z in (p, q, x, y))
        or min(q.min(), p.min()) < 0
        or max(q.max(), p.max()) > 1
        or max(abs(x).max(), abs(y).max()) > 1 + 1e-6
        or not np.isin(action, (-1, 1)).all()
        or not np.isin(bit, (0, 1)).all()
    ):
        raise ValueError("Invalid public history, request index or feedback")
    shape = (len(q), len(x), *ticket.shape)
    n, steps = int(np.prod(shape[:-1])), shape[-1]
    r = np.empty((*q.shape, 3))
    r[..., 0] = p[ticket]
    r[..., 1] = 1 - r[..., 0]
    r[..., 2] = q
    score = r[:, None] * x[..., None] - (1 - r[:, None]) * y[..., None]
    success = (0.61375 + 0.21375 * action[..., None] * score).reshape(n, steps, 3)
    feedback = np.broadcast_to(bit[:, None], shape).reshape(n, steps)
    score = score.reshape(n, steps, 3)
    keys = np.broadcast_to(ticket, shape).reshape(n, steps)
    idx = np.arange(n)
    choice = np.empty((7, n, steps), np.int8)
    choice[2] = signs(score[..., 0])
    choice[3] = signs(score[..., 2])
    choice[4] = signs(score.mean(-1))
    trust = np.empty((n, steps, 3))
    shared = np.full((n, 3), 1 / 3)
    local = np.full((48, n, 3), 1 / 3)
    pair = np.full((n, 2), 0.5)
    logs = np.zeros((n, 3))
    carry = np.zeros_like(logs)
    for t in range(steps):
        trust[:, t] = shared
        message = score[:, t]
        previous = local[keys[:, t], idx]
        constant = np.exp(logs - logs.max(-1, keepdims=True))
        constant /= constant.sum(-1, keepdims=True)
        choice[0, :, t] = signs((shared * message).sum(-1))
        choice[1, :, t] = signs((constant * message).sum(-1))
        choice[5, :, t] = signs((pair * message[:, ::2]).sum(-1))
        choice[6, :, t] = signs((previous * message).sum(-1))
        # Read a random-action outcome only after every reader has committed.
        like = np.where(feedback[:, t, None], success[:, t], 1 - success[:, t])
        shared = update(shared, like)
        # Compensated cumulative log likelihood ratios. Opposing evidence
        # can revive a hypothesis even if its current probability rounds to 0.
        loglike = np.log(like)
        increment = loglike - loglike[:, :1] - carry
        total = logs + increment
        carry = (total - logs) - increment
        logs = total
        pair = update(pair, like[:, ::2])
        local[keys[:, t], idx] = update(previous, like)
    return choice.reshape((7, *shape)), trust.reshape((*shape, 3))


def predict(p, stream):
    """Lock clean decisions, introduce one bad observation and replay its correction."""
    if (
        src.READERS
        != (
            "adaptive",
            "constant",
            "past",
            "prompt",
            "uniform",
            "noInverse",
            "perRequest",
        )
        or src.SCENARIOS != ("A", "B", "C", "D")
        or p.shape != (2, 48)
        or stream["ticket"].shape != (2, 2, 16, 720)
        or stream["q"].shape != (2, 2, 4, 2, 16, 720)
        or stream["x"].shape != (2, 2, 2, 16, 720)
        or stream["y"].shape != stream["x"].shape
        or stream["action"].shape != stream["ticket"].shape
        or stream["bit"].shape != (2, 4, 2, 16, 720)
    ):
        raise ValueError("Unexpected panel or method layout")
    shape = (2, 2, 4, 2, 2, 16, 720)
    out = {
        k: np.empty((2, 2, 7, *shape[2:]), np.int8)
        for k in ("choice", "badChoice", "fixedChoice")
    }
    out["trust"] = np.empty((*shape, 3))
    out["restored"] = np.empty(shape[:-1], bool)
    for panel, model in np.ndindex(2, 2):
        args = (
            p[model],
            stream["ticket"][panel],
            stream["q"][panel, model],
            stream["x"][panel],
            stream["y"][panel],
            stream["action"][panel],
        )
        bit = stream["bit"][panel].copy()
        choice, trust = play(*args, bit)
        bit[..., TIME] = 1 - bit[..., TIME]
        bad, wrong = play(*args, bit)
        np.testing.assert_array_equal(choice[..., : TIME + 1], bad[..., : TIME + 1])
        np.testing.assert_array_equal(
            trust[..., : TIME + 1, :], wrong[..., : TIME + 1, :]
        )
        np.testing.assert_array_equal(choice[2:5], bad[2:5])
        del wrong
        bit[..., TIME] = stream["bit"][panel, ..., TIME]
        fixed, back = play(*args, bit)
        ok = (choice == fixed).all((0, -1)) & (trust == back).all((-1, -2))
        for key, value in zip(
            ("choice", "badChoice", "fixedChoice", "trust", "restored"),
            (choice, bad, fixed, trust, ok),
            strict=True,
        ):
            out[key][panel, model] = value
        del choice, bad, fixed, trust, back
    return out


def report():
    p = io.load(src.DEST, PINS[6806])["p"]
    bank = io.load(src.file(6807, "stream"), PINS[6807])
    public = {k: bank[k] for k in PUBLIC}
    del bank
    return {
        "run": 6808,
        "registration": REG,
        "sources": [PINS[n] for n in (6806, 6807)],
        "readers": src.READERS,
        "scenarios": src.SCENARIOS,
        "errorTime": TIME,
        "tolerance": EPS,
        "layout": (
            "Choice before observing the current action outcome by panel, model, reader, "
            "scenario, damage, population, path and time. Trust drops reader and appends "
            "past, reversed past and prompt weights. Restored drops reader and time and "
            "requires exact recovery of every decision and the primary trust trajectory. "
            "One transcription error per path, with all interventions held fixed."
        ),
    }, predict(p, public)


if __name__ == "__main__":
    io.save(DEST, *report())
