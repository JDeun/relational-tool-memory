"""R9610. Maximum gain from following the DP evidence instead of the prior."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayselectgain_data as m
from rtm_prefix_locks import PINS

REG = "8683ec410e819c37afec6242596bb0c6a179fe57"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(9610, 9612) or label != NAMES[n - 9610]:
        raise ValueError("Unexpected prior cap stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypriorcap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9610]), PINS[n])


def count(scores, hard, prior, truth, labels):
    """Pool all observations per item before choosing one shared write strength."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 26, 3, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
        or any(
            ticks.shape != (n, 2, 2, 32)
            or ticks.dtype.kind not in "iu"
            or not np.isin(ticks, (0, 4, 8)).all()
            for ticks in (hard, prior)
        )
    ):
        raise ValueError(
            "Expected finite R9593 scores, hard and prior ticks, twins and labels"
        )

    # Keep each prior paired with its own posterior choice and correct side.
    freq = np.zeros((2, 16, 3, 3, 2), dtype=np.int64)
    for regime, site in np.ndindex(2, 32):
        pair = (
            hard[:, regime, :, site] // 4,
            prior[:, regime, :, site] // 4,
            (truth[..., site] < 0).astype(np.intp),
        )
        np.add.at(freq[regime, site % 16], pair, 1)
    changed = (hard != prior).sum(axis=(0, 2, 3), dtype=np.int64)

    # Axis order is model, context, item, strength, tick and truth side.
    votes = (scores[:, [1, 12]] > 0).transpose(0, 3, 4, 1, 2)
    hits = (votes[..., None] == labels[None, :, :, None, None, :]).astype(np.int64)
    gap = hits[..., :, None, :] - hits[..., None, :, :]
    net = np.einsum("mcishpd,rchpd->mrcis", gap, freq)

    # Off is worth zero in both routes. The oracle can change strength on each
    # event after seeing the outcome, whereas the item selector cannot.
    pooled = np.maximum(0, net.max(-1)).sum((2, 3))
    best = np.maximum(0, gap.max(axis=3))
    oracle = np.einsum("mcihpd,rchpd->mr", best, freq)
    if (pooled > oracle).any() or (oracle > 16 * changed).any():
        raise ValueError("Inconsistent bounds on gains from changed decisions")
    return {
        "net": net,
        "upper": pooled / (2 * n),
        "oracle": oracle / (2 * n),
        "excluded": pooled < 8 * (2 * n),
        "changed": changed,
    }


def report():
    hooks = m.read(9595)["hooks"]
    if hooks.shape != (2,) or hooks.dtype != np.bool_ or not hooks.all():
        raise ValueError("Both R9595 physical checks required")
    policy = m.read(9593)
    truth = m.read(9587)["truth"]
    if truth.shape != (512, 2, 32) or policy["ticks"].shape != (5, 512, 2, 2, 4, 32):
        raise ValueError("Expected 512 R9587 twin histories and all R9593 routes")
    labels = m.focus.labels(m.read(9586)["index"]).reshape(16, 16, 2)
    hard, prior = policy["ticks"][[0, 2], ..., 1, :]
    return {
        "run": 9610,
        "registration": REG,
        "sources": [PINS[k] for k in (9586, 9587, 9593, 9595)],
        "layout": "Stale SQL evidence minus frozen prior, same internal reader and write strength. Signed net counts by model, regime, context, item and ordinary/doubled strength. Upper chooses off/ordinary/doubled per item within each model and regime. Oracle chooses per event knowing the outcome. Both gains per 512 over 1024 twin worlds. Excluded if upper < 8. Changed counts distinct site decisions with differing ticks before expansion to 16 items.",
    }, count(policy["scores"], hard, prior, truth, labels)


if __name__ == "__main__":
    io.save(file(9610, "score"), *report())
