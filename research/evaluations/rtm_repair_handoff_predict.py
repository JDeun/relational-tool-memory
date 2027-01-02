"""R6784. Transfer only expert trust across independent paid receipt streams."""

from time import perf_counter

import numpy as np
import rtm_repair_handoff_data as src
import rtm_repair_switchboard_policy as policy

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6784, "predict")
blend = src.prior.src
ERROR = (1, 42)


def streams(w):
    u = policy.policy(w["seen"], src.old.receipt.observer(w, w["book"]))
    return {k: u[k][2, [1, 4]] for k in ("flip", "reply", "raw")}


def carry(log_ratio):
    """Input is job, ..., step. Include the last observation only in the next job."""
    if (
        log_ratio.shape[0] != 4
        or log_ratio.shape[-1] == 0
        or not np.isfinite(log_ratio).all()
    ):
        raise ValueError("Expected four finite log likelihood ratio streams")
    prior = np.zeros((3, *log_ratio.shape[1:-1]))
    rows = []
    for delta in log_ratio:
        total = np.cumsum(delta, axis=-1)
        before = prior[..., None] + np.concatenate(
            (np.zeros_like(delta[..., :1]), total[..., :-1]), axis=-1
        )
        dynamic = np.exp(-np.logaddexp(0.0, -before))
        rows.append(np.concatenate((dynamic, np.full_like(dynamic[:1], 0.7))))
        end = prior + total[..., -1]
        half = 0.25 + 0.5 * np.exp(-np.logaddexp(0.0, -end[0]))
        prior[0] = np.log(half) - np.log1p(-half)
        prior[1] = end[1]
    return np.stack(rows, axis=1)


def forecast(seen, flip, reply):
    pairs = [
        blend.experts.replay(x, f, r) for x, f, r in zip(seen, flip, reply, strict=True)
    ]
    prob, like = [np.stack(items, axis=1) for items in zip(*pairs, strict=True)]
    delta = np.log(like[0]) - np.log(like[1])
    predictions = []
    weights = []
    for order in src.ORDERS:
        index = np.array([int(k == "L") for k in order])
        w = carry(delta[np.arange(4), index])
        experts = prob[:, np.arange(4), index]
        predictions.append(np.stack([blend.choose(experts, row) for row in w]))
        weights.append(w)
    return np.stack(weights, axis=1), np.stack(predictions, axis=1)


def panel(a):
    start = perf_counter()
    paid = src.stack([streams(src.unpack(a, j)) for j in range(4)])
    receipt = paid["reply"].copy()

    def replay():
        return forecast(a["seen"], paid["flip"], receipt)

    weight, choice = replay()
    first = perf_counter()
    job, t = ERROR
    receipt[job, ..., t] ^= 1
    bad_weight, bad = replay()
    for good, wrong in ((weight, bad_weight), (choice, bad)):
        np.testing.assert_array_equal(good[:, :, :job], wrong[:, :, :job])
        np.testing.assert_array_equal(
            good[:, :, job, :, :, : t + 1], wrong[:, :, job, :, :, : t + 1]
        )
    raw = paid["raw"][job, ..., t]
    options = a["book"][
        job, np.arange(6)[:, None], a["variant"][job, ..., t], 2 + t % 2
    ]
    if not ((raw[..., None] == options).sum(-1) == 1).all():
        raise ValueError("Ambiguous bit")
    receipt[job, ..., t] = raw == options[..., 1]
    np.testing.assert_array_equal(receipt, paid["reply"])
    fixed_weight, fixed = replay()
    restored = np.array(
        [
            np.array_equal(weight[:, i], fixed_weight[:, i])
            and np.array_equal(choice[:, i], fixed[:, i])
            for i in range(4)
        ]
    )
    return {
        **paid,
        "weight": weight,
        "choice": choice,
        "badWeight": bad_weight,
        "badChoice": bad,
        "fixedWeight": fixed_weight,
        "fixedChoice": fixed,
        "restored": restored,
        "seconds": np.array([first - start, perf_counter() - first]),
    }


def report():
    w = io.load(src.DEST, PINS[6783])
    return {
        "run": 6784,
        "registration": REG,
        "sources": [PINS[i] for i in (6722, 6766, 6783)],
        "readers": src.READERS,
        "orders": src.ORDERS,
        "error": ERROR,
        "layout": "Panel first. Receipts by job and scenario G or L. Weight on joint expert by reader, order, job, library, path and time. Choice adds two services. Corrupt one recorded bit keeping paid probes fixed, then recover it from raw output. Timings separate clean and correction runs.",
    }, src.stack([panel(src.unpack(w, j)) for j in (0, 1)])


if __name__ == "__main__":
    io.save(DEST, *report())
