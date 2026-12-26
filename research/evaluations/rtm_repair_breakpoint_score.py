"""R7319. Conditional check benefits for four starting states, with archive shift."""

import numpy as np
import rtm_repair_breakpoint_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7319, "score")
LOCK = "4e09f93a0e25083a6f1ccce5780955d6c6914f6740d52732212064eda068e044"
COMMIT = "59a2114970c7ee078737cbf82d9207799403ceaa"
MIXTURE = np.array([[0.7, 0.1, 0.1, 0.1], [0.95, 1 / 60, 1 / 60, 1 / 60]])
EPS = 1e-12


def condition(index, f, mass):
    # Remove just the reference probability of the initial state.
    base = p.prior.base.dev.probabilities(mass)
    w = base / np.array([0.7, 0.1, 0.1, 0.1])[None, :, None, None, None]
    np.testing.assert_allclose(w.sum((0, 2, 3, 4)), 1, atol=EPS, rtol=0)
    mix = np.stack(
        [np.einsum("kwvab,pkwvabt->pwt", w, f["state"] == i) for i in range(4)], axis=-1
    )
    cost = 32 + np.einsum("kwvab,pkwvabt->pw", w, f["calls"])
    a = []
    for idx, v, post in zip(index, f["raw"], mix, strict=True):
        slots = idx[:, :2] @ np.array([2, 1])
        label = 0.5 - idx[:, 2]
        prior_score = np.einsum("mwtd,t->wmd", v, label)
        later_score = np.einsum(
            "wts,mstd,t->wmd", post[:, slots], v, label, optimize=True
        )
        a.append(0.5 + np.stack([prior_score, later_score], 1) / 128)
    return {"accuracy": np.stack(a), "cost": cost, "repaired": mix[..., 0].mean(2)}


def boundary(gain):
    # Rows are full average and seven leave-one-panel-out sensitivity results.
    full = gain.mean(0)
    avg = np.concatenate([full[None], (7 * full - gain) / 6])
    bad = np.concatenate([avg[:, 1:].mean(1, keepdims=True), avg[:, 1:]], 1)
    good = np.broadcast_to(avg[:, :1], bad.shape)
    crossing = ((bad > EPS) & (good < -EPS)) | ((bad < -EPS) & (good > EPS))
    root = np.divide(bad, bad - good, out=np.full_like(bad, -1.0), where=crossing)
    return {"atZero": bad, "atOne": good, "root": root}


def summarize(a):
    target = np.einsum("qw,pwamb->qpamb", MIXTURE, a)
    grid = target[..., 4:]
    train = (grid.sum(1, keepdims=True) - grid) / 6
    chosen = (train >= train.max(-1, keepdims=True) - EPS).argmax(-1)
    test = np.take_along_axis(grid, chosen[..., None], -1)
    scores = np.concatenate([target[..., [0, 1, 2, 33, 3]], test], -1)
    gap = scores[..., 2, None] - scores[..., [0, 1, 3, 4, 5]]
    robust = (gap.mean(1) >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - EPS) & (
        ((gap.sum(1, keepdims=True) - gap) / 6).min(1) > EPS
    )
    return {
        "scores": scores,
        "chosen": chosen,
        "robust": robust,
        **boundary(a[:, :, 1, :, 2] - a[:, :, 0, :, 2]),
    }


def inputs():
    if PINS[7318] != LOCK:
        raise ValueError("Wrong vote lock")
    data = p.load_data()
    return (
        np.stack([x["index"] for x in data]),
        io.load(p.DEST, LOCK),
        io.load(p.prior.prior.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    out = condition(*inputs())
    return {
        "run": 7319,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.IDS, 7160, 7318)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "accuracy by panel, starting state, keep/check, model and method. Cost includes 32 calibration calls. Scores and chosen gains for p=.70 and .95, methods off, relation, joint, fixed, pure, cross-fitted. Endpoints and internal roots by full/omitted panel, uniform error or concentrated on both/first/second, and model. Sentinel -1 for no interior sign change.",
    }, {**out, **summarize(out["accuracy"])}


if __name__ == "__main__":
    io.save(DEST, *report())
