"""R6203. Threshold the observed internal readouts without access to repairs."""

import json

import numpy as np
import rtm_repair_scale_plan as plan
import rtm_repair_write_actions as writes

io = plan.io
PINS = plan.PINS
DEST = plan.base.data.file(6203, "scale-policy")
ARMS = (
    "damped",
    "linear",
    "off",
    "external",
    "logistic",
    "outside",
    "counts",
    "double",
)


def read(i):
    name = writes.plan.MODELS[i]
    n = 6201 + i
    path = plan.base.data.file(n, "scale-" + name)
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    old, meta = writes.run(i)
    if (
        m["name"] != name
        or m["registration"] != plan.REG
        or m["sources"] != [PINS[k] for k in (6200, 6185, 6170, 6171 + i)]
        or m["revision"] != meta["revision"]
        or m["run"] != n
        or m["live"] != [4, 16, 28]
        or [j["seed"] for j in m["details"]] != [617002, 617003]
    ):
        raise ValueError("Changed model, record or seed")
    gaps = []
    for pre in plan.COHORTS:
        err = np.abs(z[pre + "_logits"][:, [0, 32]] - old[pre + "_control"][:, [0, 2]])
        for j, info in enumerate(m["details"]):
            data = info[pre]
            if data["live"][0] != 18 or data["ratio"] > 0.20001:
                raise ValueError("Incomplete live checks")
            gaps.append([err[j].max(), data["live"][1], data["baselineGap"]])
    gaps = np.asarray(gaps)
    if (
        not (gaps <= 0.001).all()
        or z["general_flipCount"][:, :, 1].any()
        or z["general_maxLogit"][:, :, 1].max() > 0.001
    ):
        raise ValueError("Failed controls")
    return z, gaps


def select(margins, index):
    # Input seed, model, observed row, measured write level.
    levels = writes.decide(writes.probability(margins))
    return np.stack([levels[..., idx] for idx in index], 2)


def report():
    a = io.load(plan.DEST, PINS[6200])
    p = io.load(plan.prior.policy.DEST, PINS[6179])
    previous = io.load(plan.base.DEST, PINS[6193])
    pairs = [read(i) for i in (0, 1)]
    out = {
        "gaps": np.stack([g for z, g in pairs]),
        "flips": np.stack([z["general_flipCount"] for z, g in pairs]),
        "lost": np.stack([z["general_lostCount"] for z, g in pairs]),
    }
    for pre in plan.COHORTS:
        raw = np.stack(
            [writes.margin(z[pre + "_logits"]).swapaxes(-1, -2) for z, _ in pairs], 1
        )
        forecast = select(raw, a["index"])
        ext = plan.prior.policy.decisions(p[pre + "_prob"], a["grid"])
        np.testing.assert_array_equal(ext[:, :, [0, 2, 5]], previous[pre + "_dense"])
        out[pre + "_decisions"] = np.concatenate(
            [forecast, ext[:, :, [1, 0, 2, 3, 4, 5]]], 2
        )
        off = previous[pre + "_action"][:, :, 2, :, 0]
        np.testing.assert_array_equal(
            out[pre + "_decisions"][:, :, 2],
            np.broadcast_to(off[..., None], ext[:, :, 1].shape),
        )
        out[pre + "_scores"] = raw
    return {
        "run": 6203,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6200, 6201, 6202, 6179, 6193, 6186, 6187)],
        "arms": ARMS,
        "layout": "Decisions by seed, model, policy, row and orientation state. Scores have row and 33 strengths. Gaps by model, cohort-seed and endpoint, live, original. Ordinary controls by model, seed, strength (0,16,32), base/off/forced.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
