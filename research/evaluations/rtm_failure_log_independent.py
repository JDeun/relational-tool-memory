"""R5836. Separate fresh null observations from the hidden state distribution."""

import numpy as np
import rtm_failure_log_adjusted as chosen

io = chosen.io
REG = "3cc7c606058aedddad1be2eaa687a11b7b490fc3"
SEED = 583601
N = 16384
DEST = io.ROOT / "rtm-autoresearch-5836-failure-log-independent.json"


def generate():
    rng = np.random.default_rng(SEED)
    flags = rng.random((N, 8)) < 0.5
    log = rng.random((N, 8)) < 0.5
    tool = 4 + rng.permutation(np.arange(N) % 4)
    a = rng.choice([0.18, 1.7], size=N * 8)
    cut = rng.choice([0, 3, 9], size=N * 8, p=[0.5, 0.25, 0.25])
    h, p, _ = chosen.penalty.base.single.task.sample(rng, a, cut)
    return {
        "history": h.reshape(N, 8, 12),
        "tool": tool,
        "flags": flags,
        "log": log,
    }, p.reshape(N, 8, 3)


def report():
    x, _ = generate()
    keys = set(map(bytes, x["history"]))
    if len(keys) != N:
        raise ValueError("Repeated batch")
    for seed in (582102, chosen.mix.SEED, chosen.penalty.budget.SEED, chosen.SEED):
        old, _ = chosen.mix.plan.blind.generate(seed)
        if keys & set(map(bytes, old["history"])):
            raise ValueError("Earlier batch reused")
    return (
        {
            "run": 5836,
            "registration": REG,
            "fit": chosen.FIT,
            "seed": SEED,
            "n": N,
            "novel": len(keys),
            "axes": "tool=batch; flags,log=batch,8; history=batch,item,12 audits",
        },
        x,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
