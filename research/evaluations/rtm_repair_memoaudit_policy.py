"""R7572. Source-check transfer with a disjoint set of calibration operators."""

import numpy as np
import rtm_repair_memoselect_policy as reader
from rtm_repair_memoprior_policy import RATES, calibration
from rtm_repair_memorepeat_policy import history

io, PINS, src = reader.io, reader.PINS, reader.src
REG = "1d030fddbc3a9e77541916021b303ff1d0ffb283"
METHODS = (
    "audit internal",
    "vector",
    "external",
    "direct",
    "hidden audit",
    "hard internal",
    "hard cosine",
    "hard direct",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoaudit-{label}.json"


DEST = file(7572, "policy")


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memoselect_order as order
    import rtm_repair_memoselect_other as other

    def first(names, functions, past, probe, query):
        return history(functions, past, probe)

    def second(left, right, past, probe, query):
        return history((left[1], right[1]), past, probe)

    return np.asarray(order.build(first) + other.build(second))


def signals(r):
    q = r["audited"]
    if q.shape != (2, 7, 4, 2, 1024, 2):
        raise ValueError("Missing audit conditions")
    np.testing.assert_array_equal(q[:, 0], q[:, 3])
    scores = reader.gap(q.reshape(2, 7, 4, 2, 32, 2, 4, 2, 2, 2))
    base = reader.gap(r["off"].reshape(32, 2, 4, 2, 2, 2))
    scores[:, :, :3] -= base
    votes = reader.choose(scores.transpose(4, 5, 6, 7, 3, 1, 0, 2))
    return votes[:, :, [0, 3]].reshape(32, 8, 2, 7, 2, 4)


def actions(x, raw):
    if (
        len(raw) != 2
        or x["paths"].shape != (2, 32, 2, 2, 2, 2, 2, 7, 10)
        or not np.array_equal(x["methods"], reader.METHODS)
        or not np.array_equal(x["states"], reader.STATES)
    ):
        raise ValueError("Unexpected reader layout")
    v = (
        x["paths"]
        .reshape(2, 32, 2, 4, 2, 2, 7, 10)[:, :, :, [0, 3]]
        .reshape(2, 32, 8, 2, 7, 10)
    )
    marked = np.stack([signals(r) for r in raw])
    result = np.zeros((2, 32, 8, 2, 2, 3, 8), np.int8)
    for a, b in np.ndindex(2, 2):
        state = 0 if a == b else 4
        alternate = 5 if a == b else 1
        np.testing.assert_array_equal(
            marked[..., a, state, :, :], marked[..., 1 - a, alternate, :, :]
        )
        np.testing.assert_array_equal(v[..., a, state, :], v[..., 1 - a, alternate, :])
        dst = result[..., a, b, :, :]
        dst[..., 0, :4] = v[..., a, state, :4]
        dst[..., 1:, :4] = marked[..., a, state, :, :]
        dst[..., 4] = v[..., a, state, 0, None]
        for sign, (world, idx) in enumerate(((a, state), (a, 6), (b, 2))):
            dst[..., sign, 5:] = v[..., world, idx, :][..., [4, 7, 3]]
    return result


def report():
    d = io.load(src.DEST, PINS[7566])
    table = rerun()
    groups, errors = calibration(d["runs"][:, :2], table)
    if not np.array_equal(d["runs"][:, :2], table):
        raise ValueError("Recheck mismatch")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7567)]
    z = io.load(reader.DEST, PINS[7569])
    return {
        "run": 7572,
        "registration": REG,
        "sources": [PINS[n] for n in range(7566, 7570)],
        "layout": "Model, operator, language/mapping/slip group, two observed rules, audit signal tied/first/last, eight methods. Only historical inputs are executed.",
    }, {
        "paths": actions(z, raw),
        "groups": groups,
        "disagreements": errors,
        "rates": RATES,
        "actualReruns": table,
        "methods": np.array(METHODS),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
