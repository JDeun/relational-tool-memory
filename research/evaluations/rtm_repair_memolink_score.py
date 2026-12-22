"""R7609. Identify a wrong donor without changing the request text."""

import numpy as np
import rtm_repair_memoblock_policy as block
import rtm_repair_memolink_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7609, "score")
LOCK = "09bf4cf3c9b7c46f204a790e75a4929dfd8f4119ed9fab5ae1f575f50f5fc535"
COMMIT = "29d2996544e0cab920ab391bd8514dbb90bf10d2"


def evaluate(z, q):
    allow = z["allow"]
    if (
        allow.shape != (32, 32, 2, 5)
        or allow.dtype.kind != "b"
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(allow, z["scores"] >= z["cut"] - 1.0e-12)
    ):
        raise ValueError("Changed link decision")
    genuine = np.broadcast_to(np.eye(32, dtype=bool)[:, :, None], allow.shape[:-1])
    wrong = ~genuine
    hard = wrong & allow[..., 1]
    n = hard.sum()
    accepted = allow[genuine].sum(0)
    blocked = (~allow[wrong]).sum(0)
    similar = (~allow[hard]).sum(0)
    valid = accepted / 64
    reject = blocked / 1984
    matched = similar / max(int(n), 1)
    balanced = (valid + reject) / 2
    passed = bool(
        n >= 32
        and valid[0] >= 0.95
        and reject[0] >= 0.90
        and matched[0] >= 0.75
        and (balanced[0] - balanced[1:] >= 0.02 - 1.0e-12).all()
    )
    # For each display, both good and wrong records produce the same
    # text-only decision. Average within each class before balancing.
    _i, _l, m, k, _s, _rev = p.src.ROWS.T
    requests = q["tool"][:, :, m == k].reshape(2, 3, 32, -1)
    held = requests.mean((2, 3))
    denied = (~np.broadcast_to(requests[..., None], (*requests.shape, 62))).mean(
        (2, 3, 4)
    )
    blind = (held + denied) / 2
    np.testing.assert_array_equal(blind, 0.5)
    return {
        "valid": valid,
        "reject": reject,
        "matched": matched,
        "balanced": balanced,
        "passed": np.array(passed),
        "accepted": accepted,
        "blocked": blocked,
        "similar": similar,
        "matchedCount": np.array(n),
        "blind": blind,
        "queryOnlyValid": held,
        "queryOnlyReject": denied,
        "sufficient": np.array(n >= 32),
    }


def report():
    if LOCK != PINS[7608]:
        raise ValueError("Changed choices")
    return {
        "run": 7609,
        "registration": p.REG,
        "sources": [LOCK, PINS[7602]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Valid retention, rejection of all wrong and signature-matched pairs, class-balanced accuracy, supplied-text-only decisions by model and filter.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(block.DEST, PINS[7602]))


if __name__ == "__main__":
    io.save(DEST, *report())
