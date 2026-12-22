"""R7759. Repeat one-check allocation on held-out tasks without updating value bins."""

import numpy as np
import rtm_repair_memoallocation_policy as equal
import rtm_repair_memoresidual_data as src
import rtm_repair_memoriskvalue_policy as risk

REG = "5a094a2070216f022e42f16efa8d43e5f76bcce8"
io, PINS = src.io, src.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoallocshift-{label}.json"


DEST = file(7759, "policy")


def policy(test, frozen):
    z = equal.policy(test["margins"])
    rows, w = equal.pairs()
    bounds, values = frozen["bounds"], frozen["values"]
    if (
        bounds.shape != (2, 3, 3)
        or values.shape != (2, 3, 4)
        or (np.diff(bounds, axis=-1) < 0).any()
        or not all(np.isfinite(v).all() for v in (bounds, values))
    ):
        raise ValueError("Broken frozen calibration")
    marg = risk.margin(test).transpose(1, 2, 0, 3)[w, rows].transpose(1, 0, 2, 3)
    b = (marg[..., None] >= bounds).sum(-1)
    k, l = np.indices((2, 3))
    effect = values[k, l, b]
    orders = np.stack(
        [
            [risk.priority(marg, effect, r) for r in (pair, pair[::-1])]
            for pair in risk.RISK
        ]
    )
    np.testing.assert_array_equal(
        orders[..., 1], np.broadcast_to(z["order"][..., :3], orders[..., 1].shape)
    )
    return dict(**z, bounds=bounds, values=values, risk=risk.RISK, orders=orders)


def report():
    d = io.load(src.DEST, PINS[7753])
    test = io.load(src.file(7756, "policy"), PINS[7756])
    earlier = io.load(risk.DEST, PINS[7750])
    repeat = equal.execute(src.factories())
    np.testing.assert_array_equal(repeat, d["runs"][:, :, 0])
    if (repeat[:, :, 1] == repeat[:, :, 2]).any():
        raise ValueError("Uninformative check")
    return {
        "run": 7759,
        "registration": REG,
        "sources": [PINS[k] for k in (7750, 7753, 7756)],
        "layout": "R7746 and R7750 allocations on new past inputs. Use frozen old bounds and conditional gains. No updated fitting.",
    }, dict(repeat=repeat, **policy(test, earlier))


if __name__ == "__main__":
    io.save(DEST, *report())
