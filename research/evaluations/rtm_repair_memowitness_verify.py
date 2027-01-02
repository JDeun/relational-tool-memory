"""R8001. Verify shared expressions, aliases and development scores."""

import numpy as np
import rtm_repair_memowitness_check as check
import rtm_repair_memowitness_policy as p
from rtm_repair_apimemo_verify import _check


def verify(runs, x, y):
    w = check.verify(runs, x["witness"])
    audit = np.broadcast_to(np.arange(3) == 2, (*w.shape, 3))
    votes = w[..., None]
    choices = np.stack(
        (
            (votes > 0) | ((votes == 0) & audit),
            audit,
            (votes < 0) | ((votes == 0) & audit),
        ),
        -1,
    )
    np.testing.assert_array_equal(choices, x["choice"])
    result = check.score(x["base"], x["flip"])
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    meta = {
        "run": 8001,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7993, 7999, 8000)],
        "layout": "Check expression choices and exact integer history counts against frozen reader groups.",
    }
    result = verify(
        p.io.load(p.data.DEST, p.PINS[7993])["runs"],
        p.io.load(p.DEST, p.PINS[7999]),
        p.io.load(p.file(8000, "score"), p.PINS[8000]),
    )
    if save:
        p.io.save(p.file(8001, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
