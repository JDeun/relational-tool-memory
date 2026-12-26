"""R8761. Integrate over independent conflict counts using exact fractions."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_memodayriskorder_data as data
from rtm_repair_memodayriskorder_policy import risk


def integrate(obs, a, b):
    p, q = data.SWITCH[a], data.ERROR[b]
    errors = risk(p)
    trial = []
    weights = obs["weights"].tolist()
    counts = obs["counts"].tolist()
    for m in range(6):
        right = spent = F(0)
        for w, row, split in zip(
            weights, counts, obs["allocation"][a, b, :, m].tolist(), strict=True
        ):
            probes = [F(u, v) for u, v in split]
            loss = sum(
                (n - k) * r + k * q for n, k, r in zip(row, probes, errors, strict=True)
            )
            right += w * (8 - loss)
            spent += w * sum(probes)
        trial.append((right / sum(weights), spent / sum(weights)))
    return trial


def report():
    obs = data.read(8760)
    x = np.array(
        [[integrate(obs, a, b) for b in range(3)] for a in range(4)], dtype=object
    )
    gap = x[:, :, 3, 0] - x[:, :, 2, 0]
    # Both fixed strategies spend exactly three checks. Their difference
    # is affine in the switch probability; q cancels.
    lower, upper = gap[0, 0], gap[-1, 0]
    cross = -lower / (2 * (upper - lower))
    for a, p in enumerate(data.SWITCH):
        assert all(v == lower + 2 * p * (upper - lower) for v in gap[a])
    ranked = x[:, :, 4, 0]
    optional = x[:, :, 5, 0]
    noninferior = (
        (ranked >= x[:, :, 2, 0]) & (ranked >= x[:, :, 3, 0]) & (optional >= ranked)
    )
    strict = (optional > ranked) & (x[:, :, 5, 1] < 3)
    return {
        "run": 8761,
        "registration": data.REG,
        "sources": [data.PINS[8760]],
        "arms": data.ARMS,
        "layout": "Expected correct sources and probes per eight. Entries evaluated as rational numbers and returned in double precision. Break-even given as a fraction.",
    }, {
        "expected": x.astype(float),
        "gap": gap.astype(float),
        "threshold": np.array([cross.numerator, cross.denominator], dtype=np.int64),
        "noninferior": noninferior,
        "strict": strict,
    }


if __name__ == "__main__":
    data.io.save(data.file(8761, "score"), *report())
