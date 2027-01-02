"""R7563. Lock no-repeat alternatives on the two existing test panels."""

import numpy as np
import rtm_repair_memoskip_policy as old
import rtm_repair_memoskiptest_policy as new
from rtm_repair_memobind_policy import choose

io, PINS, RATES = old.io, old.PINS, old.RATES
REG = "dbf158a599ab1d702d096af09aa211261a9488de"
OPTIONS = ("joint", "first", "last", "larger", "smaller")
NAMES = ("original feedback", "cosine")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memovalue-{label}.json"


DEST = file(7563, "policy")


def panel(x, z, label):
    if not np.array_equal(z["rates"], RATES) or list(z["readers"][[0, 6]]) != [
        label,
        "cosine",
    ]:
        raise ValueError("Changed reader order")
    methods = list(x["methods"])
    if (
        not np.array_equal(x["paths"], choose(x["margin"]))
        or not np.isfinite(x["margin"]).all()
    ):
        raise ValueError("Unmatched margins")
    chosen = [methods.index(name) for name in (label, "cosine")]
    v = np.take(x["margin"], chosen, axis=-1)
    v = (
        v.reshape(2, 32, 2, 4, 2, 2, 7, 2)[:, :, :, [0, 3]]
        .reshape(2, 32, 8, 2, 7, 2)
        .transpose(0, 5, 1, 2, 3, 4)
    )
    first, last = np.broadcast_arrays(v[..., 6][..., :, None], v[..., 2][..., None, :])
    joint = z["joint"][:, [0, 6]]
    for a, b in np.ndindex(2, 2):
        np.testing.assert_array_equal(
            joint[..., a, b], choose(v[..., a, 0 if a == b else 4])
        )
    one, two = choose(first), choose(last)
    past = 0.5 + 0.5 * choose(abs(first) - abs(last))
    repeat = one * two != 1
    for k, val in (("single", two), ("past", past), ("repeat", repeat)):
        np.testing.assert_array_equal(z[k][:, [0, 6]], val)
    return {"joint": joint, "first": one, "last": two, "repeat": repeat, "past": past}


def report():
    a = panel(
        io.load(old.src.file(7539, "policy"), PINS[7539]),
        io.load(old.DEST, PINS[7542]),
        "feedback",
    )
    b = panel(
        io.load(new.source.DEST, PINS[7554]),
        io.load(new.DEST, PINS[7560]),
        "previous feedback",
    )
    return {
        "run": 7563,
        "registration": REG,
        "sources": [PINS[n] for n in (7539, 7542, 7554, 7560)],
        "layout": "Previous and new panels, model, frozen feedback or cosine, operator, language and display group, first and second observed responses.",
    }, {
        **{k: np.stack([a[k], b[k]]) for k in a},
        "rates": RATES,
        "readers": np.array(NAMES),
        "options": np.array(OPTIONS),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
