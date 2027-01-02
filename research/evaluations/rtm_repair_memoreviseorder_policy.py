"""R7864. Convert independent audit counts to a single input ordering."""

import numpy as np
import rtm_repair_memorevise_data as src
from rtm_repair_memofieldaudit_policy import law

io, PINS = src.io, src.PINS
REG = "87e12b066670e95b6ed732df8421b8ba294ba632"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoreviseorder-{label}.json"


DEST = file(7864, "policy")
RATES = np.array([[0.25, 0.10], [0.10, 0.25], [0.45, 0.05], [0.05, 0.45], [0.20, 0.20]])
NAMES = (
    "audit 12",
    "chronological",
    "swapped",
    "random",
    "inverse",
    "known",
    "audit 4",
    "audit 48",
)


def reverse(k, rates):
    if (
        k <= 0
        or rates.ndim != 2
        or rates.shape[1] != 2
        or not ((rates >= 0) & (rates <= 1)).all()
    ):
        raise ValueError("Need valid source and error rates")
    i, j = np.indices((k + 1, k + 1))
    return np.einsum(
        "ir,jr,ij->r",
        law(k, rates[:, 0]),
        law(k, rates[:, 1]),
        (i < j) + 0.5 * (i == j),
    )


def policy():
    a = reverse(12, RATES)
    known = (1 + np.sign(RATES[:, 1] - RATES[:, 0])) / 2
    rates = np.stack(
        [
            a,
            0 * a,
            0 * a + 1,
            0 * a + 0.5,
            1 - a,
            known,
            reverse(4, RATES),
            reverse(48, RATES),
        ],
        1,
    )
    np.testing.assert_allclose(
        rates[:4:2] + rates[1:4:2],
        np.broadcast_to([1, 0, 2, 1, 1, 1, 1, 1], (2, 8)),
        rtol=0,
        atol=1e-12,
    )
    return {"reverse": rates.clip(0, 1), "rates": RATES}


def report():
    return {
        "run": 7864,
        "registration": REG,
        "sources": [],
        "policies": NAMES,
        "layout": "Probability of reversing the displayed records by error regime and audit rule. The lower observed error source goes last. No access to outputs.",
    }, policy()


if __name__ == "__main__":
    io.save(DEST, *report())
