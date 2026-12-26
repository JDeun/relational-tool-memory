"""R7605. Choose the input to repeat before accessing its new response."""

import numpy as np
import rtm_repair_memofit_policy as prior

io, PINS = prior.io, prior.PINS
REG = "fbb5bf027414c0fb7a6a5943f7445181a6620a71"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevisit-{label}.json"


DEST = file(7605, "policy")
METHODS = (
    "risk times fit",
    "risk",
    "fit",
    "random",
    "first",
    "recent",
    "verified only",
    "old confidence",
    "vector",
    "external",
    "direct",
    "cosine",
    "weighted cosine",
    "none",
    "full",
    "none full",
)


def decisions(values):
    if values.shape != (32, 2, 2) or not np.isfinite(values).all():
        raise ValueError("Unexpected evidence")
    fidelity, _ = prior.fidelity()
    left = values[:, 0, :, None]
    right = values[:, 1, None, :]
    a, b = abs(left), abs(right)
    u = fidelity[:, 0, None, None, None]
    v = fidelity[:, 1, None, None, None]
    first = (1 - u) / 2
    recent = (1 - v) / 2
    pick = np.empty((81, 32, 2, 2, 6), np.int8)
    for j, difference in enumerate((a * first - b * recent, first - recent, a - b)):
        pick[..., j] = 1 + prior.choose(difference)
    pick[..., 3:] = [1, 2, 0]
    # The replacement is a verified value. Both possible responses are
    # tabulated separately, without granting that choice to the selector.
    after = np.empty((*pick.shape[:-1], 2), np.int8)
    weighted = np.empty_like(after)
    for source, (x, y) in enumerate(((left, v * right), (u * left, right))):
        after[..., source] = np.where(
            abs(x) > 2 * abs(y), 3, np.where(abs(y) > 2 * abs(x), 4, 1 + source)
        )
        weighted[..., source] = prior.choose(x + y)
    return pick, after, weighted


def policy(x):
    table = prior.rerun()
    np.testing.assert_array_equal(table, x["actualReruns"])
    pick, after, weighted = decisions(x["values"])
    return {
        "pick": pick,
        "after": after,
        "weighted": weighted,
        "actions": x["actions"],
        "gate": x["gate"][..., 0],
        "actualReruns": table,
        "rates": x["rates"],
        "groups": x["groups"],
        "methods": np.array(METHODS),
    }


def report():
    x = io.load(prior.DEST, PINS[7599])
    return {
        "run": 7605,
        "registration": REG,
        "sources": [PINS[7599]],
        "layout": "Pick gives twice the probability of repeating the first input by audit counts, operator, first and second observation and selector. After and weighted are indexed by the new observations and the verified source.",
    }, policy(x)


if __name__ == "__main__":
    io.save(DEST, *report())
