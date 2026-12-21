"""R7256. Compare the query intervention with late-only and transported reads."""

import numpy as np
import rtm_repair_gainpair_score as base
import rtm_repair_queryshift_policy as p

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7256, "score")
LOCK = "401593b6eda4f6b70180f227f8f44b608e2458dafcec36da88be2f2fef3a743c"
COMMIT = "8c0c3563cb81147b2b17644328e07d69f31b25ca"
GAPS = ("off", "d", "d+ed", "lateRead", "reverse", "direct141", *p.CONTROL)


def evaluate(index, bank, state, mass, passed):
    if (
        bank.shape != (2, 4, 395, 128)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Expected both models and all controls")
    clean = base.points(index, bank[:, 0]).reshape(8, 2, 2, 395).mean(1)
    stopped = base.rates(index, bank, state, mass)[:, 0].mean(1)
    groups = np.stack((clean, stopped), 1)
    all_rows = base.subsets(groups)
    best = np.stack(
        (
            all_rows[..., base.DIRECT].max(-1),
            *(all_rows[..., k : k + 81].max(-1) for k in (152, 233, 314)),
        ),
        -1,
    )
    gaps = all_rows[..., 150, None] - np.concatenate(
        (all_rows[..., [13, 45, 46, 149, 151]], best), -1
    )
    criteria = np.array([0.03] + [0.01] * 8)
    accept = (
        (gaps[0] >= criteria - 1e-12)
        & (gaps[1:].min(0) > 1e-12)
        & passed[None, :, None]
    )
    return {
        "group": groups,
        "mean": all_rows[0],
        "delta": gaps,
        "accepted": accept,
        "both": np.asarray(accept.all()),
    }


def inputs():
    if PINS[7255] != LOCK:
        raise ValueError("Changed readouts")
    fixed = io.load(p.DEST, LOCK)
    index = io.load(src.DEST, PINS[7252])["index"]
    state = io.load(p.old.DEST, PINS[7231])["stopState"][..., 1, :]
    mass = io.load(p.old.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return index, fixed["bank"], state, mass, fixed["passed"]


def report():
    return {
        "run": 7256,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7231, 7252, 7255)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Clean then selective inspection, Qwen then Gemma. Delta for all operations and for each omission. Candidate 150 uses relation-conditioned shift and late read.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
