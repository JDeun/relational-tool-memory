"""R7223. Predictive and repair costs under observationally matched disagreement."""

import numpy as np
import rtm_repair_twinrisk_policy as p
from rtm_repair_gainpair_policy import DEST as GRID
from rtm_repair_gainpair_score import DIRECT, EPS, points, subsets

io, PINS = p.io, p.PINS
DEST = p.file(7223, "score")
LOCK = "aaeee79a27de76d483209f6db0b7807aad652b15e4297e6ec48e3ae3dcca6e20"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"


def groups(index, bank, state, mass):
    if (
        state.shape != (153, 4, 2, 2, 2, 4, 16)
        or not np.isin(state, range(4)).all()
        or mass.shape != (6, 153)
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1), 1, atol=EPS, rtol=0)
        or bank.shape != (2, 4, 149, 128)
    ):
        raise ValueError("Invalid rates or choices")
    rates = p.PROB
    channel = np.stack(
        [0.92 - rates, np.full(6, 0.08), np.full(6, 0.08), rates - 0.08], axis=1
    ).reshape(6, 2, 2)
    prior = np.array([0.7, 0.1, 0.1, 0.1])
    events = np.eye(4)[state].mean(2)
    per_error = np.einsum("w,kwabjsf->kabjsf", prior, events)
    dist = np.einsum("rk,rab,kabjsf->rjsf", mass, channel, per_error, optimize=True)
    wrong = dist.mean(2) @ np.array([0, 1, 0.5, 0.5])
    rates = np.einsum("rjsf,smfn->srmjn", dist, points(index, bank), optimize=True)
    return (rates[::2] + rates[1::2]) / 2, wrong


def evaluate(index, bank, f, passed):
    if (
        f["estimate"].shape != (153, 4)
        or not ((f["estimate"] >= 0) & (f["estimate"] <= 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Expected estimator table and two physical checks")
    rates, wrong = groups(index, bank, f["state"], f["mass"])
    error = (f["estimate"][None] - p.PROB[:, None, None]) ** 2
    mse = np.einsum("rk,rkj->rj", f["mass"], error)
    forecast = mse[[1, 3]].mean(0)
    bad = wrong[[1, 3]].mean(0)
    checks = np.array(
        [
            forecast[2] <= 0.75 * forecast[0] + EPS,
            bad[2] <= bad[0] - 0.01 + EPS,
            bad[2] <= bad[1] - 0.01 + EPS,
            bad[2] <= bad[3] + EPS,
        ]
    )
    primary = subsets(rates[:, [1, 3]].mean(1))
    other = primary[..., 46][..., [0, 1, 3]].max(-1)
    direct = primary[:, :, 2, :][..., DIRECT].max(-1)
    delta = primary[:, :, 2, 46, None] - np.stack((other, direct), -1)
    accepted = passed & (delta[0] >= 0.01 - EPS).all(1) & (delta[1:] > EPS).all((0, 2))
    return {
        "mse": mse,
        "wrong": wrong,
        "mean": rates.mean(0),
        "checks": checks,
        "delta": delta,
        "accepted": accepted,
        "both": np.asarray(accepted.all() and checks.all()),
    }


def inputs():
    d = io.load(p.trust.panel.src.DEST, PINS[7201])
    bank = io.load(p.trust.panel.DEST, PINS[7204])["bank"]
    grid = io.load(GRID, PINS[7213])["grid"]
    passed = io.load(p.trust.panel.src.file(7206, "verify"), PINS[7206])["passed"]
    return d["index"], np.concatenate((bank, grid), axis=2), passed


def report():
    if PINS[7222] != LOCK:
        raise ValueError("Calibration policy changed")
    index, bank, passed = inputs()
    f = io.load(p.DEST, LOCK)
    return {
        "run": 7223,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7201, 7204, 7206, 7213, 7222)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": p.PROB.tolist(),
        "methods": p.METHODS,
        "layout": "Estimator error and label error by true p and policy. Accuracy by p, model, policy, reader. Differences use p=.125 and .275 only, against the best other d+ed and matched direct readers, with re-selection after each omission.",
    }, evaluate(index, bank, f, passed)


if __name__ == "__main__":
    io.save(DEST, *report())
