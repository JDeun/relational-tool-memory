"""R7530. Choose one old input before seeing its repeat response."""

import numpy as np
import rtm_repair_memofrozen_data as src
from rtm_repair_memobind_policy import choose
from rtm_repair_memoconflict_policy import RATES, observed

io, PINS = src.io, src.PINS
REG = "62b1836c3b0a890f6998d1308ed067d1893785c0"
METHODS = (
    "larger",
    "random",
    "past",
    "first check",
    "smaller",
    "cosine larger",
    "none",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorepeat-{label}.json"


DEST = file(7530, "policy")


def history(functions, past, probe):
    return tuple(
        (repr(args), *(repr(fn(*args)) for fn in functions)) for args in (past, probe)
    )


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memofrozen_order as order
    import rtm_repair_memofrozen_other as other

    def first(names, functions, past, probe, query):
        return history(functions, past, probe)

    def second(left, right, past, probe, query):
        return history((left[1], right[1]), past, probe)

    return np.asarray(order.build(first) + other.build(second))


def choices(strength):
    if (
        strength.shape != (3, 32, 8, 2, 2)
        or not np.isfinite(strength).all()
        or (strength < 0).any()
    ):
        raise ValueError("Expected two individual absolute scores per reading")
    # Last two axes now index the observed past and observed first check.
    difference = strength[..., 0, :, None] - strength[..., 1, None, :]
    own = 0.5 + 0.5 * choose(difference)
    return np.stack(
        [
            own,
            np.full_like(own, 0.5),
            np.ones_like(own),
            np.zeros_like(own),
            1 - own,
            np.broadcast_to(own[-1], own.shape),
        ],
        -1,
    )


def policy(d, x, repeated):
    if repeated.shape != (32, 2, 3) or not np.array_equal(repeated, d["runs"][:, :2]):
        raise ValueError("The repeat table disagrees with the observations")
    margin = x["margin"]
    if not np.array_equal(choose(margin), x["paths"]):
        raise ValueError("Reader disagreement")
    phi = d["testPhi"]
    v, _ = observed(x["paths"], phi)
    raw = margin.reshape(2, 32, 2, 4, 2, 2, 16)[:, :, :, [0, 3]].reshape(
        2, 32, 8, 2, 16
    )
    delta = phi[:, 2, 0] - phi[:, 2, 1]
    cos = (phi[:, :2] * delta[:, None, None, :]).sum(-1)
    singles = np.empty((3, 32, 8, 2, 2))
    singles[:2] = np.stack([raw[..., 15], raw[..., 11]], -2)
    singles[2] = cos[:, None]
    for a, b in np.ndindex(2, 2):
        if not np.array_equal(
            v[..., a, b, 1], choose(singles[..., 0, a])
        ) or not np.array_equal(v[..., a, b, 2], choose(singles[..., 1, b])):
            raise ValueError("Unmatched single record")
    strength = abs(singles)
    return {
        "votes": v,
        "strength": strength,
        "pick": choices(strength),
        "rerun": repeated,
        "rates": RATES,
        "methods": np.asarray(METHODS),
    }


def report():
    d = io.load(src.DEST, PINS[7521])
    x = io.load(src.file(7524, "policy"), PINS[7524])
    return {
        "run": 7530,
        "registration": REG,
        "sources": [PINS[7521], PINS[7524]],
        "layout": "Qwen internal, Gemma internal and direct cosine. Use a single repeat on the past or first check. Store potential outcomes outside the decision rule.",
    }, policy(d, x, rerun())


if __name__ == "__main__":
    io.save(DEST, *report())
