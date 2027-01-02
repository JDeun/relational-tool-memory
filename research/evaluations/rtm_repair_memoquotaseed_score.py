"""R8075. Evaluate the preregistered conditional-use gates per seed and paired order."""

import numpy as np
import rtm_repair_memoquotaact_score as execution
import rtm_repair_memoquotaseed_data as p
import rtm_repair_memoquotause_score as history

io, PINS = p.io, p.PINS
LOCK = "81896f424174bf49f681452dda47fcd317a2eaeb82cbe6bca90a42ee8f47ecde"
COMMIT = "e19f2a07ae61d7fa65a80de3975da7db62d76186"
DEST = p.file(8075, "score")


def one(d, y, design):
    a = execution.score(d, y)
    u = history.evaluate(design, y)
    if np.any(u["aliases"]) or np.any(u["flips"]):
        raise ValueError("Inconsistent paired actions")
    changed = (y["pred"][:, :, 0] != y["pred"][:, :, 7]).any(-1)
    amb = d["mode"][64:] >= 2
    return {
        "accuracy": a["summary"][..., 1],
        "groups": u["counts"][:, 0],
        "flips": np.stack((changed[:, ~amb].sum(1), changed[:, amb].sum(1)), axis=-1),
        "restored": a["restored"],
        "pass": a["pass"] & u["pass"],
        "both": a["both"],
        "internal": a["internal"],
    }


def gates(z):
    gain = z["accuracy"][:, 1, :, 0] - z["accuracy"][:, 0, :, 0]
    improve = z["pass"][:, 1] & (gain >= 0.05 - 1e-12)
    return {
        **z,
        "gain": gain,
        "improve": improve,
        "stable": (improve.sum(0) >= 2) & (np.median(gain, axis=0) >= 0.05 - 1e-12),
    }


def evaluate(d, y, design):
    cells = [
        one(d, {"pred": y["pred"][i, j], "direct": y["direct"]}, design)
        for i, j in np.ndindex(3, 2)
    ]
    return gates(
        {
            k: np.stack([c[k] for c in cells]).reshape((3, 2) + v.shape)
            for k, v in cells[0].items()
        }
    )


def report():
    if LOCK != PINS[8074]:
        raise ValueError("New captures")
    d = io.load(p.DEST, PINS[8071])
    y = io.load(p.file(8074, "policy"), LOCK)
    design = io.load(history.p.DEST, PINS[8047])
    return {
        "run": 8075,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8047, 8071, 8074)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Accuracy and intervention checks by initialization, random or grouped training, and backbone. Groups count complete obvious, ambiguous and both. Pass includes conditional use. Both and internal use the R8045 cumulative gates. Gain is grouped minus random.",
    }, evaluate(d, y, design)


if __name__ == "__main__":
    io.save(DEST, *report())
