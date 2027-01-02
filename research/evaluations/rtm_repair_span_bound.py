"""R6637. Upper bounds on gains from any shared on/off activation rule."""

import numpy as np
import rtm_repair_span_score as score

io = score.io
data = score.data
PINS = data.PINS
policy = score.policy
REG = "c0292b39daa1fb33c474b4a3e4397449ea37f356"
DEST = data.file(6637, "bound")


def cap(choices, ticket, edge):
    # Reader x path x time. Suppress negative differences either per event
    # or once per ticket. Let every comparator pick a different oracle.
    if choices.shape[1:] != ticket.shape or ticket.shape != edge.shape:
        raise ValueError("Incompatible decision axes")
    delta = (choices[:1] - choices) * edge[None] * 0.21375
    events = np.maximum(delta, 0).mean((1, 2))
    by_ticket = (
        np.array(
            [
                np.bincount(ticket.ravel(), weights=x.ravel(), minlength=48)
                for x in delta
            ]
        )
        / ticket.size
    )
    by_text = np.maximum(by_ticket, 0).sum(1)
    if (by_text > events + 1e-12).any():
        raise ArithmeticError("Invalid oracle order")
    return np.stack((by_text, events), -1), by_ticket


def report():
    v, ticket, _ = score.inputs()
    edges = io.load(score.old.DEST, PINS[6596])["edge"][list(policy.CONDITIONS)]
    out = np.empty((2, 2, len(policy.HEADS), 4, 2, 2))
    contributions = np.empty((*out.shape[:-1], 48))
    for m, s, c, g in np.ndindex(2, 2, 4, 2):
        out[m, s, :, c, g], contributions[m, s, :, c, g] = cap(
            v[m, s, 0, :, c, g], ticket[c, g], edges[c, g]
        )
    bound = np.stack([out[:, :, k].min(2) for k in (policy.EXT, policy.MATCH)], -2)
    witness = np.stack(
        [out[:, :, k].argmin(2) + k.start for k in (policy.EXT, policy.MATCH)], -2
    )
    return {
        "run": 6637,
        "registration": REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6591, 6596, 6622, 6627)],
        "layout": "Bound by model, seed, condition, population, comparator class (direct, fixed), oracle (one decision per text, one per event). Witness gives the reader imposing each bound. Per-reader details and contributions are signed reward units per opportunity. No claim about a changed reader or acquisition policy.",
    }, {
        "bound": bound,
        "witness": witness,
        "perReader": out,
        "byText": contributions,
        "below": bound < 0.01 - 1.0e-12,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
