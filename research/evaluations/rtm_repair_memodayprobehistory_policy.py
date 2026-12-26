"""R9335. Choose history windows using only the observed source checks."""

import numpy as np
import rtm_repair_memodayprobehistory_data as m
import rtm_repair_memodaytransferpair_data as transfer

READERS = (0, 1, 6, 7, 8, 9, 10)
POLICIES = ("old", "recent", "pooled", "institution", "unanimous")


def choose(totals, probe):
    """Return source signs per stream, history size, world, policy and address."""
    if (
        totals.ndim != 4
        or totals.shape[1:] != (3, 2, 32)
        or totals.dtype != np.int64
        or probe.shape != (len(totals), 3, 4, 32)
        or probe.dtype != np.int8
        or not np.isin(probe, [-1, 0, 1]).all()
        or not (np.count_nonzero(probe, axis=-1) == 8).all()
    ):
        raise ValueError("Expected two history sums and eight signed observations")

    # The old window excludes the recent eight. A tie there selects +1.
    total, last = totals[:, :, 0, None], totals[:, :, 1, None]
    old = np.where(total >= last, 1, -1).astype(np.int8)
    recent = np.where(last == 0, old, np.sign(last)).astype(np.int8)
    different = old != recent

    def votes(window):
        supports = different & (probe == window)
        return supports.reshape(*probe.shape[:-1], 2, 16).sum(-1)

    yes, no = votes(recent), votes(old)
    pooled = yes.sum(-1, keepdims=True) > no.sum(-1, keepdims=True)
    local = np.repeat(yes > no, 16, axis=-1)
    unanimous = np.repeat((yes >= 2) & (no == 0), 16, axis=-1)
    out = np.empty((*probe.shape[:-1], 5, 32), np.int8)
    out[..., 0, :] = old
    out[..., 1, :] = recent
    out[..., 2, :] = np.where(pooled, recent, old)
    out[..., 3, :] = np.where(local, recent, old)
    out[..., 4, :] = np.where(unanimous, recent, old)
    observed = probe[..., None, :]
    return np.where(observed != 0, observed, out)


def make_payoff(base, policy):
    """Count correct answers for each chosen and true source, separately."""
    index = base["index"]
    pred, direction = policy["pred"], policy["direction"]
    if (
        index.shape != (64, 4, 2)
        or index.dtype.kind not in "iu"
        or not np.isin(index, [0, 1, 2, 3]).all()
        or pred.shape != (2, 3, 12, 2, 64, 4)
        or not np.isin(pred[:, 0], [0, 1]).all()
        or direction.shape != (3, 2, 64)
        or not np.isin(direction[0], [-1, 1]).all()
        or not np.array_equal(direction[0, 0], -direction[0, 1])
    ):
        raise ValueError("Invalid clean predictions or source assignments")
    # Swap both institutions together wherever the first used source 1.
    clean = pred[:, 0][:, READERS]
    first = direction[0, 0, :, None] > 0
    answers = np.where(first, clean, clean[:, :, ::-1])
    labels = transfer.focus.labels(index)
    correct = answers[..., None] == labels
    # Reduce two questions × two languages × four edges within a context.
    counts = correct.reshape(2, 7, 2, 16, 16, 2).sum(4, dtype=np.int64)
    return counts.swapaxes(2, 3)


def report():
    bank, live = m.read(9333), m.read(9334)
    sign = choose(bank["totals"], live["probe"])
    payoff = make_payoff(transfer.read(9323), transfer.read(9326))
    return {
        "run": 9335,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9323, 9326, 9333, 9334)],
        "policies": POLICIES,
        "readers": [transfer.ARMS[k] for k in READERS],
        "layout": "Sign by stream, size, world, policy and institution-major address. Payoff out of 16 by model, reader, context, chosen source and true source. Index 0 denotes +1 and 1 denotes -1.",
    }, {"sign": sign, "payoff": payoff}


if __name__ == "__main__":
    m.io.save(m.file(9335, "policy"), *report())
