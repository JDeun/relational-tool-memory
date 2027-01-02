"""R7617. Freeze the second-check rules and reads after one or two calls."""

import numpy as np
import rtm_repair_memoprobe_data as src

io, PINS = src.io, src.PINS
REG = "1b3f633cfba6e0c894711cb793981eac92c6a48e"
METHODS = (
    "repeat after mismatch",
    "one call",
    "repeat after match",
    "two calls",
    "matched random",
)
# Rows encode a match and a mismatch. A negative entry uses the same
# independent coin in every case. Its rate is set by overall exposure.
CONTINUE = np.array([[0, 0, 1, 1, -1], [1, 0, 0, 1, -1]], np.int8)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocause-{label}.json"


DEST = file(7617, "policy")


def rerun():
    # Materialize the counterfactual responses only on the historical inputs.
    return np.asarray(
        [
            [(repr(args), *(repr(fn(*args)) for fn in pair)) for args in (past, probe)]
            for _, pair, past, probe, _ in src.factories()
        ]
    )


def labels(table):
    if table.shape != (32, 2, 3) or table.dtype.kind != "U":
        raise ValueError("Expected two historical calls per pair")
    rows = table.reshape(8, 4, 2, 3)
    if not (rows[:, :, :, 0] == rows[:, :1, :, 0]).all():
        raise ValueError("Historical arguments are not shared within a family")
    outputs = rows[:, :, :, 1:].transpose(0, 2, 1, 3).reshape(8, 2, 8)
    for group in outputs:
        if (
            len(set(zip(*group, strict=True))) != 8
            or (group[:, ::2] == group[:, 1::2]).any()
        ):
            raise ValueError("Ambiguous rule or within-pair collision")
    return outputs


def validate(z):
    first, votes = z["pick"], z["votes"]
    if (
        first.shape != (32, 8, 8)
        or first.dtype.kind != "i"
        or not np.isin(first, (0, 1, 2)).all()
        or votes.shape != (2, 32, 8, 8, 8, 5, 2)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or not np.array_equal(z["methods"], METHODS)
        or not np.array_equal(z["continue"], CONTINUE)
    ):
        raise ValueError("Invalid check plan or vote bank")
    return labels(z["actualReruns"])


def policy(d, x):
    if (
        d["runs"].shape != (32, 3, 3)
        or x["actions"].shape != (2, 32, 8, 8, 8, 5, 5)
        or x["full"].shape != (2, 32, 8, 8, 8, 5)
    ):
        raise ValueError("Unexpected R7611 or R7614 layout")
    z = {
        "pick": x["pick"].copy(),
        "votes": np.stack((x["actions"][..., 0, :], x["full"]), -1),
        "actualReruns": d["runs"][:, :2].copy(),
        "methods": np.array(METHODS),
        "continue": CONTINUE.copy(),
    }
    validate(z)
    return z


def report():
    d = io.load(src.DEST, PINS[7611])
    x = io.load(src.file(7614, "policy"), PINS[7614])
    z = policy(d, x)
    np.testing.assert_array_equal(z["actualReruns"], rerun())
    return {
        "run": 7617,
        "registration": REG,
        "sources": [PINS[n] for n in (7611, 7614)],
        "layout": "First-check probability in half units. Continue rows are match then mismatch, with -1 for an independent matched-cost second check. Votes by model, item, prompt, two records, action, edit or final logits.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
