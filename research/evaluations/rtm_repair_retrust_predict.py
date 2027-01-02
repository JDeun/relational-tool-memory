"""R6689. Freeze pre-check errors and six response policies before grading."""

import numpy as np
import rtm_repair_retrust_search as search
import rtm_repair_retrust_stream as stream

io = search.io
PINS = search.PINS
DEST = search.file(6689, "predict")
RULES = ("old", "selected", "recent", "lifetime", "noReverse", "always")


def forecast(selected, reply, setting):
    if selected.shape != (4, 2, 32, 720) or not ((selected >= 0).sum(-1) == 360).all():
        raise ValueError("Unexpected held trace")
    simple = search.simple(selected, reply)
    x = np.stack(
        [
            search.forecast(selected, reply, search.CONFIG[0]),
            search.forecast(selected, reply, setting),
            *simple,
        ]
    )
    if not np.isfinite(x).all() or x.min() <= 0 or x.max() >= 1:
        raise ValueError("Invalid predictive belief")
    return x


def choose(p, observed, ticket, q):
    # Only observed magnitudes, time-causal beliefs and fixed focus.
    if (
        observed.shape != p.shape[1:]
        or ticket.shape != observed.shape[:-1]
        or q.shape != (2, 48)
        or ticket.min() < 0
        or ticket.max() >= 48
        or not np.isfinite(observed).all()
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1
    ):
        raise ValueError("Invalid features")
    w = 1 - 2 * p
    weights = np.concatenate([w, w[1:2].clip(min=0), np.ones_like(w[:1])])
    focus = q[:, ticket][:, None]
    score = (
        focus * observed[..., 0] * weights[..., 0]
        - (1 - focus) * observed[..., 1] * weights[..., 1]
    )
    return np.sign(score).astype(np.int8)


def report():
    a = io.load(search.file(6688, "stream"), PINS[6688])
    setting = io.load(search.file(6687, "select"), PINS[6687])["setting"]
    p = forecast(a["selected"], a["reply"], setting)
    v = io.load(
        io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
        PINS[6412],
    )
    q = io.load(
        io.ROOT / "rtm-autoresearch-6591-prefix-repair-replica-trust.json", PINS[6591]
    )["q"]
    action = choose(p, v["part"].sum(-1)[a["observed"]], a["ticket"], q)
    return {
        "run": 6689,
        "registration": search.REG,
        "selection": stream.SELECTION,
        "sources": [PINS[k] for k in (6412, 6591, 6687, 6688)],
        "rules": RULES,
        "layout": "Predicted direction mismatch before the current inspection, indexed by the first four rules, condition, population, path, time, source. Actions use only the frozen q and observed signed evidence with each rule. No new full-network inference.",
    }, {"p": p, "action": action}


if __name__ == "__main__":
    io.save(DEST, *report())
