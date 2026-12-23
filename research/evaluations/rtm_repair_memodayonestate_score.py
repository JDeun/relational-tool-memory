"""R8783. Score source fidelity and actual outcomes only after locking decisions."""

import numpy as np
import rtm_repair_memodayonestate_data as data
from rtm_repair_memodaytransfer_service import labels


def _codes(a, shape, limit=8):
    if a.shape != shape or a.dtype != np.int64 or ((a < 0) | (a >= limit)).any():
        raise ValueError("Unexpected shape, dtype or range for source or digit codes")
    return a


def evaluate(future, choice, raw, lock, truth):
    """Compare readers on identical offers, evidence and independently scored labels."""
    _codes(future, (64, 4, 2))
    _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4))
    if (future[..., 0] == future[..., 1]).any():
        raise ValueError("Each order needs two distinct offers")
    offers = future.transpose(0, 2, 1)
    policies = np.arange(64)
    if not np.array_equal(offers[policies, source], target):
        raise ValueError("Source and target disagree with the locked offers")

    # Each off prediction is shared by both instructions for the same order.
    pred = _codes(lock["pred"], (2, 64, 7, 4))
    native = _codes(lock["native"], pred.shape)
    contrast = _codes(lock["contrast"], (2, 64, 2, 2, 4))
    for rows in (pred, native, contrast.reshape(2, 64, 4, 4)):
        if not (rows[..., None] == future[None, :, None]).any(-1).all():
            raise ValueError("A recorded decision is outside the candidate pair")
    arms = np.array([[0, 0], [1, 2], [3, 4]])
    readers = np.concatenate((pred[:, :, arms], native[:, :, arms], contrast), axis=2)
    matches = readers == offers[None, :, None]
    instructed = matches.sum((1, 4))
    both = matches.all(axis=3)
    joint = both.sum((1, 3))
    groups = both.reshape(2, 4, 16, 8, 4).sum((2, 4)).transpose(0, 2, 1)

    selected = np.where(
        choice[None, :, None, None], readers[..., 1, :], readers[..., 0, :]
    )
    hits = np.empty((2, 9), dtype=np.int64)
    hits[:, :8] = (selected == target[None, :, None]).sum((1, 3))
    hits[:, 8] = (offers[policies, choice] == target).sum()
    opposite = np.where(choice[None, :, None], pred[:, :, 1], pred[:, :, 2])
    damaged = (pred[:, :, 5] == opposite).sum((1, 2))
    restored = (pred[:, :, 6] == selected[:, :, 1]).sum((1, 2))

    arithmetic = np.stack([_codes(r["arithmetic"], (64,)) for r in raw])
    scores = np.stack([r["mathScores"] for r in raw])
    if (
        scores.shape != (2, 64, 7, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Expected finite native scores for eight digits on seven branches"
        )
    math_arms = np.stack((np.zeros_like(choice), 1 + choice, 3 + choice), axis=1)
    math_pred = scores.argmax(-1)[:, policies[:, None], math_arms]
    math_hits = (math_pred == arithmetic[..., None]).sum(1)

    passed = (
        ((joint[:, 1] - joint[:, 4]) * 100 >= 5 * 256)
        & (instructed[:, 1] * 100 >= 90 * 256).all(1)
        & (joint[:, 1] * 100 >= 80 * 256)
        & ((joint[:, 2] - joint[:, 1]) * 100 <= 2 * 256)
        & (hits[:, 1] >= hits[:, 4])
        & (damaged == 256)
        & (restored == 256)
        & ((math_hits[:, 0] - math_hits[:, 1]) * 100 <= 2 * 64)
    )
    return {
        "target": target,
        "correctSources": np.asarray((source == choice).sum()),
        "hits": hits,
        "instructed": instructed,
        "joint": joint,
        "byGroup": groups,
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "passed": passed,
        # This panel has no isolated timing comparison with direct selection.
        "directWin": np.zeros(2, dtype=bool),
    }


def report():
    obs, ep, qwen, gemma, lock = map(data.read, range(8778, 8783))
    results = evaluate(
        obs["future"], ep["choice"], (qwen, gemma), lock, labels(data.SEED)
    )
    return {
        "run": 8783,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8778, 8783)],
        "layout": "Learned off/internal/explicit, native off/internal/explicit, contrast internal/explicit. Hits add direct. Joint counts both instructions per order, grouped by 16 adjacent policies. Arithmetic uses off and chosen internal/explicit. No isolated timing for direct superiority.",
    }, results


if __name__ == "__main__":
    data.io.save(data.file(8783, "score"), *report())
