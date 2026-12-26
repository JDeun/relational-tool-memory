"""R6188. Convert internal readouts into paid or unassisted repair decisions."""

import json

import numpy as np
import rtm_repair_write_plan as plan

io = plan.io
data = plan.data
PINS = plan.PINS
DEST = data.file(6188, "write-actions")
ARMS = ("mix", "hard", "frozen", "off", "twoTails")


def run(i):
    n = 6186 + i
    name = plan.MODELS[i]
    path = data.file(n, "write-" + name)
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if (
        m["registration"] != plan.REG
        or m["name"] != name
        or m["sources"] != [PINS[6185], PINS[6170], PINS[6171 + i]]
        or m["run"] != n
    ):
        raise ValueError("Unexpected direction fit")
    return z, m


def margin(logits):
    diff = logits[..., 0] - logits[..., 1]
    return (diff[..., 0] - diff[..., 1]) / 2


def probability(score):
    return 1 / (1 + np.exp(-score))


def decide(prob):
    if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Invalid forecast")
    return np.where(np.maximum(prob, 1 - prob) < 0.86, 2, prob >= 0.5).astype(np.uint8)


def strategies(x, y, w):
    # ... by held row, then count. Hard endpoints use a single tail, and
    # the extra diagnostic combines two tail readouts in probability space.
    mix = probability(x)
    rev, off, pos = np.moveaxis(probability(y), -1, 0)
    hard = np.where(
        w > 0.5, pos[..., None], np.where(w < 0.5, rev[..., None], off[..., None])
    )
    both = w * pos[..., None] + (1 - w) * rev[..., None]
    return np.stack(
        np.broadcast_arrays(mix, hard, pos[..., None], off[..., None], both), -3
    )


def report():
    w = io.load(plan.DEST, PINS[6185])["posterior"]
    fits = [run(i)[0] for i in range(2)]
    out = {}
    for pre in plan.COHORTS:

        def scores(k, pre=pre):
            return np.stack(
                [margin(z[pre + "_" + k]).swapaxes(-1, -2) for z in fits], 1
            )

        raw = scores("logits")
        control = scores("control")
        prob = strategies(raw, control, w)
        actions = decide(prob)
        if actions.shape != (2, 2, 5, raw.shape[2], 13):
            raise ValueError("Missing observations")
        out[pre + "_action"] = actions
        out[pre + "_score"] = raw
        out[pre + "_delta"] = scores("changed") - raw
        out[pre + "_control"] = control
    return {
        "run": 6188,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6185, 6186, 6187)],
        "arms": ARMS,
        "layout": "Seed, backbone, arm (actions only), held observation, count. Control margins at reversed, off and original. Delta is the damaged minus original margin. 2 buys a check, 0 or 1 selects the field.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
