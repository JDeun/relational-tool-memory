"""R8054. Repeat execution and conditional-use criteria with the joint interactions."""

import rtm_repair_memoquotaact_score as prior
import rtm_repair_memoquotapair_data as p
import rtm_repair_memoquotause_score as paired

io, PINS = p.io, p.PINS
LOCK = "eeac5655a5908054c9488888a75d5e9875723dc4525ad584dd17fb6cf513584c"
COMMIT = "ee5ac0f08e048a5fc4a27be4d8d5bc114392ee11"
DEST = p.file(8054, "score")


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
    if PINS[8053] != LOCK:
        raise ValueError("Captures changed")
    d = io.load(p.DEST, PINS[8050])
    y = io.load(p.file(8053, "policy"), LOCK)
    old = io.load(p.base.file(8045, "score"), PINS[8045])
    design = io.load(paired.p.DEST, PINS[8047])
    return {
        "run": 8054,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8045, 8047, 8050, 8053)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Execution as in R8045. use_ keys repeat R8048. Gain over initial slot accuracy and per-model improvement criteria.",
    }, evaluate(d, y, design, old)


if __name__ == "__main__":
    io.save(DEST, *report())
