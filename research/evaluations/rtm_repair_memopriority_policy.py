"""R7557. Lock common repeat selection and both record priorities."""

import numpy as np
import rtm_repair_memocenter_data as src
from rtm_repair_memocenter_policy import METHODS, STATES, choose, gap
from rtm_repair_memorepeat_policy import RATES, history

io, PINS = src.io, src.PINS
REG = "bbee5e2073b33e89ead51965a5db69117ed9a2b3"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopriority-{label}.json"


DEST = file(7557, "policy")


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memocenter_order as order
    import rtm_repair_memocenter_other as other

    def first(names, functions, past, probe, query):
        return history(functions, past, probe)

    def second(left, right, past, probe, query):
        return history((left[1], right[1]), past, probe)

    return np.asarray(order.build(first) + other.build(second))


def biased(r):
    x = r["priority"]
    if x.shape != (2, 2, 2, 7, 1024, 2) or r["off"].shape != (1024, 2):
        raise ValueError("Unmatched priorities")
    a = gap(x.reshape(2, 2, 2, 7, 32, 2, 4, 2, 2, 2))
    direct = a[:, :, :, 3].copy()
    a -= gap(r["off"].reshape(32, 2, 4, 2, 2, 2))
    a[:, :, :, 3] = direct
    return choose(a[:, :, :, :, :, :, [0, 3]].reshape(2, 2, 2, 7, 32, 8)).transpose(
        3, 4, 5, 0, 1, 2
    )


def actions(x, raw):
    margin = x["margin"]
    if (
        margin.shape != (2, 32, 2, 2, 2, 2, 2, 7, 10)
        or not np.isfinite(margin).all()
        or not np.array_equal(choose(margin), x["paths"])
        or not np.array_equal(x["methods"], METHODS)
        or not np.array_equal(x["states"], STATES)
        or len(raw) != 2
    ):
        raise ValueError("Changed methods")
    v = margin.reshape(2, 32, 2, 4, 2, 2, 7, 10)[:, :, :, [0, 3], :, :, :, :8]
    v = v.reshape(2, 32, 8, 2, 7, 8).transpose(0, 5, 1, 2, 3, 4)
    joint = np.empty((2, 8, 32, 8, 2, 2), np.int8)
    weighted = np.empty((2, 8, 32, 8, 2, 2, 2), np.int8)
    fresh = np.stack([biased(r) for r in raw])
    alone = choose(np.stack([v[..., 6], v[..., 2]], axis=-2))
    left, right = v[:, 7, ..., 6], v[:, 7, ..., 2]
    past = 0.5 + 0.5 * choose(abs(left[..., :, None]) - abs(right[..., None, :]))
    np.testing.assert_array_equal(past[0], past[1])
    for a, b in np.ndindex(2, 2):
        value = choose(v[..., a, 0 if a == b else 4])
        second = choose(v[..., 1 - a, 5 if a == b else 1])
        if not np.array_equal(value, second):
            raise ValueError("Truth-dependent reading")
        joint[..., a, b] = value
        weighted[:, :7, ..., a, b] = fresh[..., int(a != b), a]
        for i, w in enumerate((0.8, 0.2)):
            weighted[:, 7, ..., i, a, b] = choose(
                w * left[..., a] + (1 - w) * right[..., b]
            )
    return {
        "joint": joint,
        "weighted": weighted,
        "alone": alone,
        "past": past,
        "rates": RATES,
        "readers": np.array(METHODS[:8]),
    }


def report():
    d = io.load(src.DEST, PINS[7551])
    table = rerun()
    if not np.array_equal(table, d["runs"][:, :2]):
        raise ValueError("Mismatched actual responses")
    x = io.load(src.file(7554, "policy"), PINS[7554])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7552)]
    return {
        "run": 7557,
        "registration": REG,
        "sources": [PINS[n] for n in range(7551, 7555)],
        "layout": "Model, reader, item, language/mapping/receipt group, optional preferred record, observed values. Past is shared across readers. Only two historical inputs re-executed.",
    }, {**actions(x, raw), "rerun": table}


if __name__ == "__main__":
    io.save(DEST, *report())
