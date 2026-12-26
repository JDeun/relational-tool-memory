"""R7102. Freeze source-aware decisions and counterfactual responses."""

import numpy as np
import rtm_repair_tagbank_data as prev
from rtm_repair_tagbank_tools import execute

io, PINS = prev.io, prev.PINS
REG = "9c37f1ed1a7231a8eb8c85503ed989a241a4ef66"
METHODS = (
    "posteriorSuspend",
    "checkOnly",
    "posteriorHard",
    "keep",
    "suspend",
    "pastOnly",
    "live",
)
QUALITY = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
NOISE = np.array([0, 0.1, 0.2, 0.3, 0.5])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-sourceaudit-{label}.json"


DEST = file(7102, "policy")


def selective(prob):
    return np.where(prob >= 0.75, 1, np.where(prob <= 0.25, -1, 0))


def actions():
    k, same = np.indices((5, 2))
    prior = (k + 1) / 6
    odds = np.where(same == 1, 4.0, 0.25)
    posterior = prior * odds / (prior * odds + (1 - prior))
    unchanged = np.ones_like(same)
    decisions = np.stack(
        [
            selective(posterior),
            2 * same - 1,
            np.where(posterior >= 0.5, 1, -1),
            unchanged,
            0 * unchanged,
            selective(prior),
            unchanged,
        ],
        axis=-1,
    ).astype(np.int8)
    return decisions, posterior


def observe(data):
    history = data["historyExample"].reshape(8, 2, 2, 2, 2)
    if not np.array_equal(history[:, :, 0, :, 0], history[:, :, 1, :, 0]):
        raise ValueError("Different comparison input")
    past = np.asarray(
        [
            execute(g, side, history[g, lng, 0, v, 0])
            for g, lng, v, side in np.ndindex(8, 2, 2, 2)
        ]
    ).reshape(8, 2, 2, 2)
    live = np.asarray(
        [
            [
                execute(g, s, x)
                for g, x in zip(data["index"][:, 0], data["example"][:, 0], strict=True)
            ]
            for s in range(2)
        ]
    )
    if (past[..., 0] == past[..., 1]).any() or (live[0] == live[1]).any():
        raise ValueError("Non-diagnostic reply")
    stored = history[:, :, :, :, 1].transpose(0, 1, 3, 2)
    agree = past[..., None, :] == stored[..., None]
    direct = np.where(live == data["example"][:, 1], 1, -1)
    return {
        "historyReply": past,
        "liveReply": live,
        "agree": agree,
        "liveChoice": direct,
    }


def report():
    data = io.load(prev.DEST, PINS[7096])
    decisions, post = actions()
    return {
        "run": 7102,
        "registration": REG,
        "sources": [PINS[n] for n in (7096, 7099)],
        "methods": METHODS,
        "layout": "Action indexed by prior count, agreement bit and method. Positive retains the label, negative exchanges, zero withholds. Agreement axes are group, language, variant, stored first function, observed function. LiveChoice uses only that response and the visible desired output. Past quality and noise are simulated.",
    }, {
        **observe(data),
        "action": decisions,
        "posterior": post,
        "calls": np.array([1, 1, 1, 0, 0, 0, 1]),
        "quality": QUALITY,
        "noise": NOISE,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
