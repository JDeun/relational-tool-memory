"""R7408. Match two backbone calls per decision by changing the key or display."""

import numpy as np
import rtm_repair_keycopy_policy as base

io, PINS, src = base.io, base.PINS, base.src
REG = "bc155f8f20cf888f0aa07b09112457fcfd047ba1"
SOURCES = (7400, 7401, 7402)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keybudget-{label}.json"


DEST = file(7408, "policy")


def bind(r, selected, votes):
    logits = np.asarray(r["logits"], dtype=np.float64)
    tokens = r["tokens"][64:].reshape(128, 2)
    if (
        logits.shape != (25, 320, 2)
        or not np.isfinite(logits).all()
        or votes.shape != (160, 2, 9)
        or not np.isin(votes, [-1, 0, 1]).all()
        or not 0 <= selected < 9
        or tokens.min() < 1
        or not np.array_equal(*tokens.T)
    ):
        raise ValueError("Invalid capture or unequal forward budget")
    margin = (logits[:, 64:, 0] - logits[:, 64:, 1]).reshape(25, 128, 2)
    polarity = np.array([1, -1], dtype=np.int8)

    def change_key(j):
        delta = (margin[j] - margin[j + 1]) * polarity
        return base.old.sign(delta)[..., None] * polarity

    def change_display(j):
        return np.broadcast_to(votes[32:, None, :, j], (128, 2, 2))

    y = np.stack(
        [
            change_key(3 + 2 * int(selected)),
            change_display(3),
            change_key(23),
            change_key(1),
            change_display(2),
            change_display(1),
        ],
        -1,
    )
    return y, tokens.sum(1)


def inputs():
    x = [io.load(src.file(i, m), PINS[i]) for i, m in enumerate(src.MODELS, 7400)]
    z = io.load(base.DEST, PINS[7402])
    return x, z


def report():
    x, z = inputs()
    rows = [bind(r, z["selected"][i], z["votes"][i]) for i, r in enumerate(x)]
    return {
        "run": 7408,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Model, held-out event, display, given key, method. Key contrast copy, display contrast copy, key contrast number, key contrast name, ridge, display contrast name. Display contrast choices repeated along display axis. Two equal-length calls per decision with no tuning.",
    }, {
        "votes": np.stack([x[0] for x in rows]),
        "tokens": np.stack([x[1] for x in rows]),
        "passed": z["passed"],
        "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
