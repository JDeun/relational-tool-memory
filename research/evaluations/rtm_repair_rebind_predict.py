"""R6710. Hold interventions fixed, change only what is inferred from them."""

import numpy as np
import rtm_repair_rebind_stream as src

io = src.io
PINS = src.PINS
DEST = src.file(6710, "predict")
START = np.array([0.9, 0.05, 0.05])
RULES = ("unaltered", "perSource", "marginal", "noSwapTerm", "signOnly", "rebind")


def posterior(d, reply, relational=True):
    if (
        d.shape != reply.shape
        or reply.ndim < 1
        or not reply.size
        or d.dtype.kind != "b"
        or reply.dtype.kind != "i"
        or not np.isin(reply, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid mismatches or paid bits")
    p = np.empty((*reply.shape, 3))
    state = np.broadcast_to(START, (*reply.shape[:-1], 3))
    for t in range(reply.shape[-1]):
        p[..., t, :] = state
        bit = reply[..., t, None]
        one = np.full_like(state, 0.5)
        one[..., 0] = 0.03
        if relational:
            one[..., 1] = 0.03 + 0.94 * d[..., t]
        post = state * np.where(bit < 0, 1, np.where(bit == 1, one, 1 - one))
        state = (95 * post / post.sum(-1, keepdims=True) + START) / 96
    return p


def predict(channel, q, observed, ticket, selected, reply, setting):
    if (
        observed.shape != (*ticket.shape, 2)
        or selected.shape != ticket.shape
        or reply.shape[1:] != ticket.shape
        or ticket.dtype.kind not in "iu"
        or observed.dtype.kind not in "iu"
        or q.shape != (2, 48)
        or channel.ndim != 1
        or (ticket < 0).any()
        or (ticket >= 48).any()
        or (observed < 0).any()
        or (observed >= len(channel)).any()
        or not np.isfinite(channel).all()
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
    ):
        raise ValueError("Unexpected history")
    x = channel[observed]
    d = np.sign(x[..., 0]) != np.sign(x[..., 1])
    full = np.broadcast_to(d, reply.shape)
    prob = posterior(full, reply)
    plain = posterior(full, reply, False)
    independent = src.old.old.forecast(
        np.broadcast_to(selected, reply.shape), reply, setting
    )
    n = prob[..., 0:1]
    s = prob[..., 1:2]
    read = np.stack(
        [
            np.broadcast_to(x, independent.shape),
            (1 - 2 * independent) * x,
            plain[..., 0:1] * x,
            n * x,
            (n + s * (1 - 2 * d[..., None])) * x,
            n * x + s * x[..., ::-1],
        ]
    )
    weight = q[:, ticket][:, None, None]
    margin = weight * read[..., 0] - (1 - weight) * read[..., 1]
    return {
        "prob": prob,
        "marginal": plain,
        "independent": independent,
        "action": np.sign(margin).astype(np.int8),
    }


def report():
    world = io.load(src.DEST, PINS[6709])
    data = src.old.load(6701, "nextcheck-bank")
    result = predict(
        data["channel"],
        data["q"],
        world["observed"],
        world["ticket"],
        world["selected"],
        world["reply"],
        data["setting"],
    )
    return {
        "run": 6710,
        "registration": src.REG,
        "sources": [PINS[k] for k in (6701, 6709)],
        "rules": RULES,
        "layout": "Pre-check normal, swap and replacement probabilities with and without sign coupling. Per-source probability of a noisy mismatch. Actions by old reader, rule, mechanism, population, path and time. All estimates computed in one shared pass before choosing any read.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
