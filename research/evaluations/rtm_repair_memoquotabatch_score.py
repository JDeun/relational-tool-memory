"""R8066. Repeat execution and conditional-use criteria with the regrouped updates."""

import rtm_repair_memoquotaact_score as prior
import rtm_repair_memoquotabatch_data as p
import rtm_repair_memoquotause_score as paired

io, PINS = p.io, p.PINS
LOCK = "03d83fb9d5142c090931e17fc1b8660371ebcc714687f049c53be8df1f4d0381"
COMMIT = "8bd07aef8c2963e3f7de61834f0822fba08e9b9a"
DEST = p.file(8066, "score")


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
    if PINS[8065] != LOCK:
        raise ValueError("Captures changed")
    d = io.load(p.DEST, PINS[8062])
    y = io.load(p.file(8065, "policy"), LOCK)
    old = io.load(p.base.file(8060, "score"), PINS[8060])
    design = io.load(paired.p.DEST, PINS[8047])
    return {
        "run": 8066,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8060, 8047, 8062, 8065)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Execution as in R8045. use_ keys repeat R8048. Gain over R8060 slot accuracy and per-model improvement criteria.",
    }, evaluate(d, y, design, old)


if __name__ == "__main__":
    io.save(DEST, *report())
