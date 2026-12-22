"""R8014. Choose the check position, or abstain, using pre-call audits only."""

import numpy as np
import rtm_repair_memowitnesscal_policy as cal

io, PINS = cal.io, cal.PINS
REG = "873d7429bbf490bd9c4b989279a0889cde05639b"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnessbudget-{label}.json"
    )


DEST = file(8014, "policy")
RULES = (
    "target if no worse",
    "random if no worse",
    "always target",
    "always random",
    "never",
    "strict target",
)


def assign():
    i, j, k = np.indices((13, 13, 13))
    risk = np.maximum(i, j)
    target = 1 + np.sign(np.stack((i - j, j - i), -1))
    uniform = np.ones_like(target)
    use = (risk >= k)[..., None]
    strict = (risk > k)[..., None]
    return np.stack(
        (use * target, use * uniform, target, uniform, 0 * uniform, strict * target), -2
    ).astype(np.int8)


def report():
    return {
        "run": 8014,
        "registration": REG,
        "sources": [PINS[8008]],
        "rules": RULES,
        "layout": "Three prior audit counts, policy, old/recent slot, half-tickets either zero or two total. Same R8008 calibrated acceptance after the check.",
    }, {"tickets": assign()}


if __name__ == "__main__":
    io.save(DEST, *report())
