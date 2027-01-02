"""R6595. Lock every reader before consulting clean histories or priorities."""

import json

import numpy as np
import rtm_repair_drift_policy as old
import rtm_repair_replica_gate as gate
import rtm_repair_replica_trust as trust
from rtm_repair_replica_run import ARMS, trace_digest

io = trust.io
PINS = trust.PINS
data = trust.data
stream = trust.stream
prior = old.prior
HEADS = old.HEADS
EXT = old.EXT
MATCH = old.MATCH
MODELS = trust.MODELS
DEST = data.file(6595, "policy")
MAIN = 2


def arm(u, label):
    return {
        k.removeprefix(label + "_"): x
        for k, x in u.items()
        if k.startswith(label + "_")
    }


def report():
    z = io.load(trust.DEST, PINS[6591])
    a = io.load(data.DEST, PINS[6587])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    prev = io.load(prior.DEST, PINS[6451])
    parts = v["part"][z["observed"]]
    choice = []
    use = io.load(gate.DEST, PINS[6594])["active"]
    for j, name in enumerate(MODELS):
        u = io.load(data.file(6592 + j, "apply-" + name), PINS[6592 + j])
        meta = json.loads(data.file(6592 + j, "apply-" + name).read_text())
        trace = {
            k: z[k][j] if k in ("gate", "weight") else z[k]
            for k in ("gate", "weight", "ticket", "observed")
        }
        if trace_digest(trace) != meta["traceDigest"]:
            raise ValueError("Acquired evidence mismatch")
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
    choice = np.stack(choice)
    active = use[:, :, :48][:, :, z["ticket"]]
    on = choice[:, :, MAIN, 0]
    off = choice[:, :, MAIN, 1]
    auto = np.where(active[:, None], on[:, :, None], off[:, :, None])
    np.testing.assert_array_equal(auto[:, :, 4], on)
    np.testing.assert_array_equal(auto[:, :, 5], off)
    return {
        "run": 6595,
        "registration": data.REG,
        "sources": [
            PINS[i] for i in (6412, 6431, 6432, 6451, 6587, 6591, 6592, 6593, 6594)
        ],
        "models": MODELS,
        "arms": ARMS,
        "heads": HEADS,
        "scenarios": stream.SCENARIOS,
        "layout": "Signs by model, seed, write, reader, scenario, population, independent path, time. Auto uses only productSoft and replaces the write and reader axes with gate. No outcome or unobserved damage used for selection.",
    }, {"choice": choice, "auto": auto}


if __name__ == "__main__":
    io.save(DEST, *report())
