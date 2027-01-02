"""R6813. Learn a shared forgetting rate from prior randomized-action outcomes."""

import numpy as np
import rtm_repair_hazard_stream as src
import rtm_repair_outcome_policy as previous

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6813, "policy")
PUBLIC = (*previous.PUBLIC, "style")
READERS = (
    "learned",
    "static",
    "h0",
    "h1024",
    "h256",
    "h64",
    "past",
    "prompt",
    "noInverse",
    "perRequest",
    "cue",
    "repeat",
)


def accumulate(logs, compensation, likelihood):
    """Normalize after adding log evidence without discarding vanishing weights."""
    delta = np.log(likelihood)
    increment = delta - delta[:, :1] - compensation
    total = logs + increment
    compensation[:] = (total - logs) - increment
    logs[:] = total
    weights = np.exp(total - total.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


def repeat(ticket, style, q):
    """Match only the first q seen for this ticket, style and trajectory."""
    if (
        ticket.shape != style.shape
        or ticket.ndim != 3
        or q.ndim != 4
        or q.shape[1:] != ticket.shape
        or ticket.dtype.kind not in "iu"
        or style.dtype.kind not in "iu"
        or not np.isin(style, range(8)).all()
        or not np.isin(ticket, range(48)).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid public request or wording index")
    n = int(np.prod(q.shape[:-1]))
    steps = q.shape[-1]
    row = np.arange(n)
    first = np.full((n, 48 * 8), np.nan)
    keys = np.broadcast_to(8 * ticket.astype(int) + style, q.shape).reshape(n, steps)
    seen = q.reshape(n, steps)
    same = np.empty((n, steps), bool)
    for t in range(steps):
        k = keys[:, t]
        old = first[row, k]
        old = np.where(np.isnan(old), seen[:, t], old)
        first[row, k] = old
        same[:, t] = old == seen[:, t]
    return same.reshape(q.shape)


def play(p, ticket, q, x, y, action, bit, style):
    """Replay one panel and model with a distinct prior per scenario and path."""
    controls, reference = previous.play(p, ticket, q, x, y, action, bit)
    del reference
    shape = controls.shape[1:]
    n, steps = int(np.prod(shape[:-1])), shape[-1]
    choice = np.empty((len(READERS), *shape), np.int8)
    choice[6:10] = controls[[2, 3, 5, 6]]
    prior = p[ticket]
    match = prior * q + (1 - prior) * (1 - q)
    cue = match * prior + (1 - match) * (1 - prior)
    remembered = np.where(repeat(ticket, style, q), prior, 1 - prior)
    for j, use in enumerate((cue, remembered), 10):
        choice[j] = previous.signs(use[:, None] * x - (1 - use[:, None]) * y)
    readers = choice[:6].reshape(6, n, steps)
    r = np.empty((*q.shape, 3))
    r[..., 0], r[..., 1], r[..., 2] = prior, 1 - prior, q
    score = r[:, None] * x[..., None] - (1 - r[:, None]) * y[..., None]
    success = (0.61375 + 0.21375 * action[..., None] * score).reshape(n, steps, 3)
    score = score.reshape(n, steps, 3)
    feedback = np.broadcast_to(bit[:, None], shape).reshape(n, steps)
    trust = np.empty((n, steps, 3))
    hazard = np.empty((n, steps, 4))
    rates = np.asarray(src.HAZARDS)[None, :, None]
    filters = np.full((n, 4, 3), 1 / 3)
    mixing = np.full((n, 4), 0.25)
    logs = np.zeros((n, 4))
    carry = np.zeros_like(logs)
    constant = np.zeros((n, 3))
    error = np.zeros_like(constant)
    for t in range(steps):
        # Both levels are pre-outcome distributions, including at t=0.
        hazard[:, t] = mixing
        trust[:, t] = (filters * mixing[..., None]).sum(1)
        current = score[:, t]
        readers[0, :, t] = previous.signs((trust[:, t] * current).sum(-1))
        readers[1, :, t] = previous.signs((filters.mean(1) * current).sum(-1))
        readers[2:6, :, t] = previous.signs((filters * current[:, None]).sum(-1)).T
        # Score the current bit under the four predictive laws. Only the
        # three-way filters receive a restart probability.
        like = np.where(feedback[:, t, None], success[:, t], 1 - success[:, t])
        joint = filters * like[:, None]
        evidence = joint.sum(-1)
        mixing = accumulate(logs, carry, evidence)
        filters = (1 - rates) * (joint / evidence[..., None]) + rates / 3
        filters[:, 0] = accumulate(constant, error, like)
    np.testing.assert_array_equal(choice[2], controls[1])
    np.testing.assert_array_equal(choice[5], controls[0])
    return choice, hazard.reshape((*shape, 4)), trust.reshape((*shape, 3))


def predict(p, stream):
    if (
        src.READERS != READERS
        or src.SCENARIOS != ("A", "B", "C", "D", "E")
        or src.HAZARDS != (0.0, 1 / 1024, 1 / 256, 1 / 64)
        or src.TIME != 313
        or p.shape != (2, 48)
        or stream["ticket"].shape != (2, 2, 16, 720)
        or stream["action"].shape != stream["ticket"].shape
        or stream["style"].shape != stream["ticket"].shape
        or stream["q"].shape != (2, 2, 5, 2, 16, 720)
        or stream["bit"].shape != (2, 5, 2, 16, 720)
        or stream["x"].shape != (2, 2, 2, 16, 720)
        or stream["y"].shape != stream["x"].shape
    ):
        raise ValueError("Unexpected hazard study layout")
    shape = (2, 2, 5, 2, 2, 16, 720)
    out = {
        k: np.empty((2, 2, len(READERS), *shape[2:]), np.int8)
        for k in ("choice", "badChoice", "fixedChoice")
    }
    out["hazard"] = np.empty((*shape, 4), np.float32)
    out["trust"] = np.empty((*shape, 3), np.float32)
    out["restored"] = np.empty(shape[:-1], bool)
    t = src.TIME
    for i, j in np.ndindex(2, 2):
        args = (
            p[j],
            stream["ticket"][i],
            stream["q"][i, j],
            stream["x"][i],
            stream["y"][i],
            stream["action"][i],
        )
        style = stream["style"][i]
        bit = stream["bit"][i].copy()
        choice, hazard, trust = play(*args, bit, style)
        bit[..., t] = 1 - bit[..., t]
        bad, bad_h, bad_t = play(*args, bit, style)
        np.testing.assert_array_equal(choice[..., : t + 1], bad[..., : t + 1])
        np.testing.assert_array_equal(choice[[6, 7, 10, 11]], bad[[6, 7, 10, 11]])
        for first, wrong in ((hazard, bad_h), (trust, bad_t)):
            np.testing.assert_array_equal(
                first[..., : t + 1, :], wrong[..., : t + 1, :]
            )
        out["badChoice"][i, j] = bad
        del bad, bad_h, bad_t, first, wrong
        bit[..., t] = stream["bit"][i, ..., t]
        fixed, back_h, back_t = play(*args, bit, style)
        restored = (
            (fixed == choice).all((0, -1))
            & (hazard == back_h).all((-1, -2))
            & (trust == back_t).all((-1, -2))
        )
        if not restored.all():
            raise ValueError("Correction failed to restore choices or weights")
        out["restored"][i, j] = restored
        out["choice"][i, j] = choice
        out["fixedChoice"][i, j] = fixed
        out["hazard"][i, j] = hazard
        out["trust"][i, j] = trust
        del choice, hazard, trust, fixed, back_h, back_t
    return out


def report():
    p = io.load(src.old.src.DEST, PINS[6806])["p"]
    stream = io.load(src.DEST, PINS[6812])
    public = {k: stream[k] for k in PUBLIC}
    return {
        "run": 6813,
        "registration": REG,
        "sources": [PINS[6806], PINS[6812]],
        "readers": src.READERS,
        "scenarios": src.SCENARIOS,
        "hazards": src.HAZARDS,
        "errorTime": src.TIME,
        "tolerance": previous.EPS,
        "layout": (
            "Signed choices by panel, model, reader, scenario, damage, population, path "
            "and time. Hazard and trust drop reader and append pre-outcome probabilities "
            "of the four restart rates and of past, inverse and prompt respectively. "
            "Float64 calculations and exact correction checks precede float32 storage. "
            "Restored omits time and reader and requires every choice and both pre-outcome "
            "distributions to be identical after correction."
        ),
    }, predict(p, public)


if __name__ == "__main__":
    io.save(DEST, *report())
