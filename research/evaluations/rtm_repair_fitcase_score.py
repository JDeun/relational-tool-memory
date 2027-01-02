"""R7292. Test usefulness prediction and independent per-display transport choices."""

import numpy as np
import rtm_repair_fitcase_policy as p
import rtm_repair_queryfit_score as old

io, PINS = p.io, p.PINS
LOCK = "acc19d3ea3fa4cac2f1371671cd6a4e26a7c10d8531c3fd4f248e2f4e4bccfa9"
COMMIT = "89f789f260cfc014386ffef8d2ba4d9adf2681e8"
DEST = p.file(7292, "score")


def summarize(group, brier, passed):
    if (
        group.shape != (8, 2, 498)
        or brier.shape != (8, 2, 2)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or any(not ((x >= -1e-12) & (x <= 1 + 1e-12)).all() for x in (group, brier))
    ):
        raise ValueError("Invalid scores")
    a = p.prior.prev.base.subsets(group)
    delta = a[..., 0, None] - a[..., 1:]
    targets = np.full(497, 0.01)
    targets[2] = 0.03
    checks = (
        (delta[0] >= targets - 1e-12) & (delta[1:].min(0) > 1e-12) & passed[:, None]
    )
    b = p.prior.prev.base.subsets(brier)
    gain = b[..., 0] - b[..., 1]
    return {
        "group": group,
        "brier": brier,
        "gain": gain,
        "delta": delta,
        "calibrated": (gain > 1e-12).all(0),
        "accepted": checks,
        "both": np.array(checks.all()),
    }


def integrate(index, f, mass):
    oldtable = old.integrate(
        index,
        {
            "raw": f["old"],
            "stages": f["stages"],
            "passed": f["passed"],
            "use": f["use"],
            "calls": f["calls"],
        },
        mass,
    )["group"]
    w = p.prior.prev.dev.probabilities(mass).ravel()
    sign = 0.5 - index[:, 2]
    freqs = []
    counts = []
    brier = []
    for k in range(2):
        choices = f["actions"][k]
        freqs.append(
            np.array(
                [
                    np.bincount(
                        row.ravel(), weights=np.repeat(w / 256, 256), minlength=4
                    )
                    for row in choices
                ]
            )
        )
        mean = np.concatenate(
            (np.einsum("p,ptv->tv", w, f["votes"][k]), (w @ f["small"][k])[:, None]), 1
        )
        credit = 0.5 + mean * sign[:, None]
        counts.append(np.stack([credit[index[:, 0] == i].mean(0) for i in range(8)]))
        target = (
            0.5
            + p._vote(f["part"][k]) * sign[:, None, None] * np.array([1, -1])[:, None]
        )
        loss = np.square(f["u"][k] - target).mean((2, 3))
        brier.append(np.stack([loss[:, index[:, 0] == i].mean(1) for i in range(8)]))
    new = np.stack(counts, 1)
    group = np.concatenate([new[..., [0, -1]], oldtable, new[..., 1:-1]], axis=-1)
    return {
        **summarize(group, np.stack(brier, 1), f["passed"]),
        "frequency": np.stack(freqs),
    }


def inputs():
    if LOCK != PINS[7291]:
        raise ValueError("Changed decisions")
    idx = io.load(p.prior.src.DEST, PINS[7285])["index"]
    mass = io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return idx, io.load(p.DEST, LOCK), mass


def report():
    return {
        "run": 7292,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7285, 7291)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Full model, magnitude model, 252 prior readers, 244 direct readers with learned routing. Positive Brier gain favors full. Accuracy adoption and calibration improvement judged independently.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
