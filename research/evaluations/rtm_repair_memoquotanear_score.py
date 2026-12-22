"""R8060. Repeat execution and conditional-use criteria with the new write positions."""

import rtm_repair_memoquotaact_score as prior
import rtm_repair_memoquotanear_data as p
import rtm_repair_memoquotause_score as paired

io, PINS = p.io, p.PINS
LOCK = "LOCK8059"
COMMIT = "COMMIT8059"
DEST = p.file(8060, "score")


def compare(z, old, use):
    gain = z["summary"][:, 0, 1] - old["summary"][:, 0, 1]
    improve = z["pass"] & use["pass"] & (gain >= 0.05 - 1e-12)
    return {
        **z,
        **{"use_" + k: v for k, v in use.items()},
        "gain": gain,
        "improve": improve,
    }


def evaluate(d, y, design, old):
    return compare(prior.score(d, y), old, paired.evaluate(design, y))


def report():
    if PINS[8059] != LOCK:
        raise ValueError("Captures changed")
    d = io.load(p.DEST, PINS[8056])
    y = io.load(p.file(8059, "policy"), LOCK)
    old = io.load(p.base.file(8054, "score"), PINS[8054])
    design = io.load(paired.p.DEST, PINS[8047])
    return {
        "run": 8060,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8054, 8047, 8056, 8059)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Execution as in R8045. use_ keys repeat R8048. Gain over R8054 slot accuracy and per-model improvement criteria.",
    }, evaluate(d, y, design, old)


if __name__ == "__main__":
    io.save(DEST, *report())
