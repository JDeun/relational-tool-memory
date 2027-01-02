"""R8134. Freeze calibration data and pre-report provenance probabilities."""

import numpy as np
import rtm_repair_memoorigin_policy as source

io, PINS = source.io, source.PINS
REG = "1ae583458c70c4052ae054ff11b3c74a7a8c27e7"
SEED = 813401
K = (4, 8, 16)
N = 262144


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memooriginbound-{label}.json"


DEST = file(8134, "policy")


def design(n):
    from rtm_repair_memooriginbound_calibration import beliefs, generate

    counts = np.stack(
        [
            generate(s, k, n)
            for s, k in zip(np.random.SeedSequence(SEED).spawn(len(K)), K, strict=True)
        ]
    )
    return {"counts": counts, "belief": np.stack([beliefs(c) for c in counts])}


def report():
    return {
        "run": 8134,
        "registration": REG,
        "seed": SEED,
        "sources": [],
        "budgets": K,
        "groups": N,
        "layout": "R8131 generating model. Per budget and group, calibration counts by eight reporters and (flag, error). Probability of shared interpretation and reporter zero orientation probabilities under each hypothesis, conditional only on calibration.",
    }, design(N)


if __name__ == "__main__":
    io.save(DEST, *report())
