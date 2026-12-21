"""R7366. Select two direct controls and near-optimal sets using one source panel at a time."""

import numpy as np
import rtm_repair_rulefresh_score as fresh
import rtm_repair_ruleonce_score as original

io, PINS = original.io, original.PINS
REG = "4f9beb2c4163a08e225293bc3d7499aaea310c52"
EPS = 1e-12
TOL = np.array([0, 0.005, 0.01])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ruletransfer-{label}.json"


DEST = file(7366, "policy")


def select(source):
    if source.shape != (2, 12, 8, 251) or not np.isfinite(source).all():
        raise ValueError("Invalid source")
    values = source[..., 6:].mean(1)
    mean = values.mean(1)
    regret = (values.max(-1, keepdims=True) - values).max(1)
    best = mean.max(1, keepdims=True)
    short = mean[:, None] >= best[:, None] - TOL[None, :, None] - EPS
    top = short[:, 0].argmax(-1)
    candidates = regret <= regret.min(1, keepdims=True) + EPS
    strongest = np.where(candidates, mean, -np.inf).max(1, keepdims=True)
    robust = (candidates & (mean >= strongest - EPS)).argmax(1)
    return {"choice": np.stack((top, robust), -1) + 6, "short": short, "regret": regret}


def inputs():
    a = io.load(original.DEST, PINS[7352])
    b = io.load(fresh.DEST, PINS[7358])
    return np.stack([a["groups"][..., 4, :], b["groups"][0, ..., 4, :]]), np.stack(
        [a["mix"], b["mix"]]
    )[..., 4]


def report():
    results = [select(x) for x in inputs()[0]]
    return {
        "run": 7366,
        "registration": REG,
        "sources": [PINS[7352], PINS[7358]],
        "thresholds": TOL.tolist(),
        "layout": "Source panel, model, selected mean winner and minimax regret winner. Sets of direct methods within the specified source accuracy deficits.",
    }, {k: np.stack([z[k] for z in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
