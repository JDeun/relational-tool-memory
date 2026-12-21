"""R6570. Lock every reader before consulting clean histories or priorities."""

import numpy as np
import rtm_repair_drift_policy as old
import rtm_repair_tied_trust as trust
from rtm_repair_tied_fusion import ARMS, PRIMARY

io = trust.io
PINS = trust.PINS
data = trust.data
stream = trust.stream
prior = old.prior
HEADS = old.HEADS
EXT = old.EXT
MATCH = old.MATCH
MODELS = trust.MODELS
DEST = data.file(6570, "policy")
MAIN = PRIMARY


def arm(u, label):
    return {
        k.removeprefix(label + "_"): x
        for k, x in u.items()
        if k.startswith(label + "_")
    }


def report():
    z = io.load(trust.DEST, PINS[6567])
    a = io.load(data.DEST, PINS[6563])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    prev = io.load(prior.DEST, PINS[6451])
    parts = v["part"][z["observed"]]
    choice = []
    for j, name in enumerate(MODELS):
        u = io.load(data.file(6568 + j, "apply-" + name), PINS[6568 + j])
        ref = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = prior.readers(u, ref, a["family"], prev["coef"][j])
        xy = (parts * z["weight"][j, ..., None]).sum(-1)[None]
        rows = []
        for label in ARMS:
            sub = {**arm(u, label), "base": u["base"]}
            picked = old.decisions(sub, text, z["gate"][j], z["q"][j], z["ticket"], xy)
            if rows:
                for k in (slice(1, 3), slice(5, EXT.stop)):
                    np.testing.assert_array_equal(rows[0][:, :, k], picked[:, :, k])
            rows.append(picked)
        choice.append(np.concatenate(rows, 1))
    return {
        "run": 6570,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6431, 6432, 6451, 6563, 6567, 6568, 6569)],
        "models": MODELS,
        "arms": ARMS,
        "heads": HEADS,
        "scenarios": stream.SCENARIOS,
        "layout": "Signs by model, seed, write, reader, scenario, population, independent path, time. No outcome or unobserved damage used for selection.",
    }, {"choice": np.stack(choice)}


if __name__ == "__main__":
    io.save(DEST, *report())
