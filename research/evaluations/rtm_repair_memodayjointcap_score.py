"""R9608. Certify upper bounds against several matched alternatives at once."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayselectgain_data as panel
from rtm_prefix_locks import PINS

REG = "8683ec410e819c37afec6242596bb0c6a179fe57"
NAMES = ("score", "verify")
CONTROLS = (3, 4, 5, 6, 7, 1)


def file(n, label):
    if n not in (9608, 9609) or label != NAMES[n - 9608]:
        raise ValueError("Unexpected joint cap stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayjointcap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9608]), PINS[n])


def tabulate(raw, truth, ticks, labels):
    n = len(truth)
    if (
        truth.shape != (n, 2, 32)
        or ticks.shape != (n, 2, 2, 32)
        or not np.isin(ticks, (0, 4, 8)).all()
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid hard choices")
    counts = np.zeros((2, 16, 3, 2), np.int64)
    for j in range(32):
        for regime in range(2):
            side = (truth[..., j] < 0).astype(int)
            np.add.at(counts[regime, j % 16], (ticks[:, regime, :, j] // 4, side), 1)
    normal, high = (raw[k] for k in ("pred", "boost"))
    if (
        normal.shape != (8, 3, 16, 16)
        or high.shape != normal.shape
        or not np.isfinite([normal, high]).all()
    ):
        raise ValueError("Invalid score grids")
    # The neutral responses of X and Z can differ, even at zero strength.
    grids = np.stack((np.broadcast_to(normal[:, 1:2], normal.shape), normal, high))
    hits = (grids[..., None] > 0) == labels
    net = hits[:, 0:1].astype(np.int64) - hits[:, CONTROLS]
    return np.einsum("satzid,rztd->rzisa", net, counts)


def bound(payoff, k, rounds=1024):
    """Each nonnegative vote vector proves its own upper bound."""
    if (
        k not in (5, 6)
        or payoff.shape[-2:] != (3, 6)
        or payoff.dtype != np.int64
        or rounds not in range(1, 1025)
    ):
        raise ValueError("Expected three strengths and six integer margins")
    values = payoff.reshape(-1, 3, 6)
    votes = np.zeros(6, np.int64)
    votes[0] = 1
    running = np.zeros(6, np.int64)
    best = None
    for denominator in range(1, rounds + 1):
        weighted = values @ votes
        action = weighted.argmax(-1)
        selected = values[np.arange(len(action)), action]
        num = int(weighted.max(1).sum())
        if best is None or num * best[1] < best[0] * denominator:
            best = (num, denominator, votes.copy())
        running += selected.sum(0)
        votes[running[:k].argmin()] += 1
    return best[0], best[2]


def report():
    data = panel.read(9593)
    labels = panel.focus.labels(panel.read(9586)["index"]).reshape(16, 16, 2)
    truth = panel.read(9587)["truth"]
    if len(truth) != 512 or not panel.read(9595)["hooks"].all():
        raise ValueError("Verified twin outcomes required")
    net = np.stack(
        [
            tabulate(panel.read(n), truth, data["ticks"][0, ..., 1, :], labels)
            for n in (9591, 9592)
        ]
    )
    weights = np.empty((2, 2, 2, 6), np.int64)
    num = np.empty((2, 2, 2), np.int64)
    for i, j, c in np.ndindex(2, 2, 2):
        num[i, j, c], weights[i, j, c] = bound(net[i, j], 5 + c)
    denom = 1024 * weights.sum(-1)
    return {
        "run": 9608,
        "registration": REG,
        "sources": [PINS[n] for n in (9586, 9587, 9591, 9592, 9593, 9595)],
        "controls": CONTROLS,
        "layout": "Post hoc upper certificates for common strength by text alone. Model, regime, five matched direct controls or those plus fixed internal, then integer control weights. Sum max of weighted gains by item, divided by vote total and 1024 worlds. A sufficient obstruction only, not a claim of a tight minimax value.",
    }, {
        "net": net,
        "weights": weights,
        "numerator": num,
        "upper": num / denom,
        "excluded": num < 8 * denom,
    }


if __name__ == "__main__":
    io.save(file(9608, "score"), *report())
