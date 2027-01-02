"""R8926. Reconstruct the finite action ceilings from success masks and errors."""

import numpy as np
import rtm_repair_memodayceiling4_data as data
import rtm_repair_memodaythin_data as thin
from rtm_repair_memodayonestate_verify import _check

eq = np.testing.assert_array_equal


def recount(lock, truth):
    """Record four success bits per request, then count unavoidable mistakes."""
    for row, key, shape in (
        (lock, "pred", (2, 7, 64, 4)),
        (lock, "intervention", (2, 4, 64, 4)),
        (truth, "source", (64,)),
        (truth, "truth", (64, 4, 2)),
        (truth, "target", (64, 4)),
    ):
        _check(row[key], shape, key, codes=2)
    reports = truth["truth"]
    eq(np.sort(reports @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    target = reports[np.arange(64), :, truth["source"]]
    eq(target, truth["target"])
    eq(lock["intervention"][:, 0], lock["pred"][:, 3])
    masks = np.zeros((2, 64, 4), dtype=np.uint8)
    errors = np.empty((2, 2, 64), dtype=np.int64)
    sensitivity = np.zeros((2, 2), dtype=np.int64)
    for model, i in np.ndindex(2, 64):
        pred = lock["pred"][model, :, i]
        original, flip = lock["intervention"][model, :2, i]
        for j in range(4):
            actions = (*pred[3:6, j], flip[j])
            masks[model, i, j] = sum(
                1 << bit for bit, answer in enumerate(actions) if answer == target[i, j]
            )
            if flip[j] != original[j]:
                agree = int(reports[i, j, 0] == reports[i, j, 1])
                sensitivity[model, agree] += 1
        # A fixed action must pay every error at its bit position across the policy.
        costs = [np.count_nonzero((masks[model, i] & bit) == 0) for bit in (1, 2, 4, 8)]
        errors[model, :, i] = min(costs[:3]), min(costs)

    direct = lock["pred"][:, 1] == target
    direct_hits = direct.sum(axis=(1, 2))
    missed = masks == 0
    policy_cap = target.size - errors.sum(axis=2)
    request_cap = np.stack(
        [np.count_nonzero(masks & bits, axis=(1, 2)) for bits in (7, 15)], axis=1
    )
    return (
        {
            "policyCap": policy_cap,
            "requestCap": request_cap,
            "room": policy_cap >= direct_hits[:, None] + 6,
            "directHits": direct_hits,
            "missed": missed.sum(axis=(1, 2)),
            "rescued": (missed & direct).sum(axis=(1, 2)),
            "sensitivity": sensitivity,
        },
        masks,
        errors,
    )


def report():
    expected, masks, errors = recount(thin.read(8917), thin.labels())
    saved = data.read(8925)
    if set(saved) != set(expected):
        raise ValueError("Unexpected R8925 fields")
    for key, value in expected.items():
        eq(saved[key], value, strict=True, err_msg=key)
    return {
        "run": 8926,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8913, 8917, 8925)],
        "layout": (
            "Success mask by model, policy and request. Bits from low to high "
            "are soft, hard, neutral and own-source flip. Unavoidable errors by "
            "model, three or four actions and policy. All seven totals reproduced."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "successMask": masks,
        "unavoidable": errors,
    }


if __name__ == "__main__":
    data.io.save(data.file(8926, "verify"), *report())
