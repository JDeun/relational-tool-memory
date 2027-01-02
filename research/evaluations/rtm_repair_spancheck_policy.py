"""R7297. Fit nine usefulness predictors using other panels only."""

import numpy as np
import rtm_repair_fiveway_policy as prior
from rtm_repair_reliant_audit import _vote

io, PINS = prior.io, prior.PINS
REG = "7ce4a3827072ff100219d9db7fa3c99e8e77d016"
SOURCES = tuple(n + k for n, _ in prior.PANELS for k in range(3))
METHODS = (
    "size",
    "length",
    "full",
    "noCharacter",
    "noEdits",
    "noOrder",
    "noGrams",
    "equalTrain",
    "unequalTrain",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-spancheck-{label}.json"


DEST = file(7297, "policy")


def build(data, hidden):
    loc = data["index"][:, :2] @ [2, 1]
    x, part = prior.prev.inputs(data, hidden)
    past = np.char.str_len(data["historyExample"][:, 1]).reshape(16, 2, 2)[loc]
    wanted = np.char.str_len(data["example"][:, 1])[:, None]
    diff = past[:, 0] - past[:, 1]
    projection = np.divide(
        2 * wanted - past.sum(1),
        diff,
        out=np.zeros_like(diff, dtype=float),
        where=diff != 0,
    ).clip(-1, 1)
    sign = data["receipt"].reshape(16, 4)[loc, None, :2] * np.array([1, -1])[:, None]
    evidence = projection[:, None] * sign * _vote(part)
    return np.concatenate([x, evidence[..., None]], -1), part, diff == 0


def fit(x, y, equal):
    if (
        x.shape != (4, 128, 2, 2, 8)
        or y.shape != x.shape[:-1]
        or equal.shape != (4, 128, 2)
        or equal.dtype.kind != "b"
        or not np.isfinite(x).all()
        or not np.isin(y, (0, 0.5, 1)).all()
    ):
        raise ValueError("Expected four training panels")
    beta = np.zeros((9, 8))
    flag = np.broadcast_to(equal[:, :, None], y.shape).ravel()
    all_rows = np.ones_like(flag)
    for i in range(9):
        mask = flag if i == 7 else ~flag if i == 8 else all_rows
        if not mask.any():
            raise ValueError("Empty training stratum")
        cols = np.arange(8) < 7
        if i < 2:
            cols[3:] = False
            cols[7] = i == 1
        elif 3 <= i <= 6:
            cols[i] = False
        a = x.reshape(-1, 8)[mask][:, cols]
        g = a.T @ a
        g[1:, 1:] += 8 * np.eye(len(g) - 1)
        beta[i, cols] = np.linalg.solve(g, a.T @ y.ravel()[mask])
    return beta


def evaluate(panels):
    if len(panels) != 5:
        raise ValueError("Expected five distinct panels")
    x, part, equal = map(np.stack, zip(*(build(d, h) for d, h in panels), strict=True))
    labels = np.stack([d["index"][:, 2] for d, _ in panels])
    y = 0.5 + (0.5 - labels[:, :, None, None]) * np.array([1, -1])[:, None] * _vote(
        part
    )
    beta = []
    for k in range(5):
        keep = np.arange(5) != k
        beta.append(fit(x[keep], y[keep], equal[keep]))
    b = np.stack(beta)
    u = np.einsum("ntvij,nkj->ntvik", x, b).clip(0, 1)
    return {"u": u, "beta": b, "part": part, "equal": equal}


def panels(j):
    return [
        (d, prior.get_raw(n, src, j)["hidden"])
        for d, (n, src) in zip(prior.load_data(), prior.PANELS, strict=True)
    ]


def report():
    records = [evaluate(panels(j)) for j in (0, 1)]
    return {
        "run": 7297,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "methods": METHODS,
        "layout": "Models, held panels, tickets, display, past input, method. Equal length uses the two archived outputs of that input. No alternative query output is read.",
    }, {k: np.stack([x[k] for x in records]) for k in records[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
