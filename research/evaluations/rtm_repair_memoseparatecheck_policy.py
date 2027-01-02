"""R7951. Freeze audit- and impact-based recheck choices before replaying tools."""

import numpy as np
import rtm_repair_memoseparate_data as src
from rtm_repair_memoreviseorder_policy import RATES

io, PINS = src.io, src.PINS
REG = "e4a4ca502cd82bfd3d54c1fda598639cc61bdfcf"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparatecheck-{label}.json"
    )


DEST = file(7951, "policy")
NAMES = ("impact x risk", "random", "audit", "impact", "ridge impact x risk")


def reexecute(d):
    """Materialize the two possible implementations only after selection is pinned."""
    import rtm_repair_memopersist_first as first
    import rtm_repair_memopersist_second as second

    out = np.empty((64, 2, 2), np.int64)
    for t, (name, _, functions, h, b, _, expected) in enumerate(
        (*first.pairs(), *second.pairs())
    ):
        if name != d["names"][t]:
            raise ValueError("Tool order changed")
        for slot, args in enumerate((h, b)):
            if repr(args) != d["runs"][t, slot, 0]:
                raise ValueError("Wrong intervention point")
            for version, fn in enumerate(functions):
                answer = fn(*args)
                if (
                    type(answer) is not int
                    or answer != expected[2 * slot + version]
                    or repr(answer) != d["runs"][t, slot, 1 + version]
                ):
                    raise ValueError("Changed tool execution")
                out[t, slot, version] = answer
    return out


def tickets(a, b):
    gap = a - b
    if not np.isfinite(gap).all():
        raise ValueError("Nonfinite influence")
    return np.where(abs(gap) <= 1e-12, 1, np.where(gap > 0, 2, 0)).astype(np.int8)


def ridge_effect(d, coef):
    # Only the designated individual block is masked; joint evidence survives.
    key = d["testKey"][..., 0, :, :]
    if key.shape != (64, 2, 2, 2, 3, 19) or coef.shape != (171,):
        raise ValueError("Unexpected features")
    rows = []
    for e, f in src.TRUST:
        scale = np.array([1, 1 - 2 * e, 1 - 2 * f])
        weights = scale @ coef.reshape(3, 57)
        rows.append(np.abs((key * weights.reshape(3, 19)).sum(-1))[..., :2])
    return np.stack(rows)


def policy(d, z):
    m = z["margins"]
    if m.shape != (2, 3, 64, 2, 2, 2, 17):
        raise ValueError("Unexpected observation matrix")
    np.testing.assert_array_equal(z["rates"], RATES)
    np.testing.assert_array_equal(d["profiles"], src.TRUST)
    impact = abs(m[..., :1] - m[..., 14:16])
    direct = ridge_effect(d, z["coef"])
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    risk = np.stack((1 + i, 1 + j), -1) / 14
    choices = np.ones((2, 169, 64, 2, 2, 2, 5), dtype=np.int8)
    for k, r in enumerate(profile):
        a, b = risk[k]
        x, y = np.moveaxis(impact[:, r], -1, 0)
        s, t = np.moveaxis(direct[r], -1, 0)
        choices[:, k, ..., 0] = tickets(x * a, y * b)
        choices[:, k, ..., 2] = tickets(i[k], j[k])
        choices[:, k, ..., 3] = tickets(x, y)
        choices[:, k, ..., 4] = tickets(s * a, t * b)
    return {"choice": choices, "profile": profile, "rates": RATES}


def report():
    return {
        "run": 7951,
        "registration": REG,
        "sources": [PINS[7945], PINS[7948]],
        "policies": NAMES,
        "layout": "Two tickets per decision. Array gives tickets for the past slot, remainder for recent. Model, audit i*13+j, tool, order, old observed version, recent observed version, rule. No true implementation or later call supplied.",
    }, policy(
        io.load(src.DEST, PINS[7945]), io.load(src.file(7948, "policy"), PINS[7948])
    )


if __name__ == "__main__":
    io.save(DEST, *report())
