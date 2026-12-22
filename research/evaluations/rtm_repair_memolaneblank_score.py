"""R8039. Score placeholders against the two concrete JSON examples."""

import numpy as np
import rtm_repair_memolane_score as original
import rtm_repair_memolaneblank_data as p
import rtm_repair_memolaneexample_data as example

io, PINS = p.io, p.PINS
LOCK = "407f7127e1432106ff2c14fbd459d091669c959fa75cc058e014139ebdd5770d"
COMMIT = "486c2937e801fd1125fb1b9cb237858d9b0fa970"
DEST = p.file(8039, "score")


def _counts(z):
    checks = z["checks"]
    if checks.shape != (2, 32, 2, 3, 3) or checks.dtype.kind != "b":
        raise ValueError("Expected Boolean model, case, task, arm and metric checks")
    return checks[..., 2].sum(1)


def _compare(z, first, second):
    prior = np.stack((_counts(first), _counts(second)), axis=-1)
    delta = _counts(z)[..., None] - prior
    # Require the gain in each task against both examples, on the slot arm only.
    return {
        "delta": delta,
        "maxPrior": prior.max(-1),
        "improve": z["pass"] & (delta[:, :, 2, :] >= 4).all((1, 2)),
    }


def score(d, y, first, second):
    z = original.score(d, y)
    return {**z, **_compare(z, first, second)}


def report():
    if PINS[8038] != LOCK:
        raise ValueError("Generated continuations changed")
    first = io.load(p.source.file(8027, "score"), PINS[8027])
    second = io.load(example.file(8033, "score"), PINS[8033])
    d = io.load(p.DEST, PINS[8035])
    y = io.load(p.file(8038, "policy"), LOCK)
    return {
        "run": 8039,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8027, 8033, 8035, 8038)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "R8027 metrics with placeholders. Delta counts exact successes minus each concrete example by model, task, arm and previous example (1 then 2). MaxPrior takes the higher previous count per arm. Improve requires original gates and four more slot successes on each task against both examples.",
    }, score(d, y, first, second)


if __name__ == "__main__":
    io.save(DEST, *report())
