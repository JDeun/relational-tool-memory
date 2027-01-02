"""R8885. Source corrections and the ceiling of a policy-level choice."""

import numpy as np
import rtm_repair_memodaybulletin_data as bulletin
import rtm_repair_memodayproofread_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 888402


def _paired(initial, informed):
    """Compare internal answers under true and initially inferred sources."""
    diff = informed[:, :, :, 2].astype(np.int64) - initial[:, :, :, 2]
    families = diff.reshape(2, 2, 32, 8).sum(-1)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    sampled = families[:, :, draws].sum(-1) / 256
    ci = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=-1), 0, -1)
    return families.sum(-1) / 256, ci


def _stages(initial, corrected, informed):
    """Exactly one of eight policies is drawn uniformly within each block."""
    expected = (7 * initial + informed) / 8
    return np.stack((initial, corrected, expected, informed), axis=-1)


def summarize(obs, responses, truth):
    choice = _codes(obs["choice"], (64,), 2)
    selected = _codes(obs["selected"], (64,), 2)
    corrected = _codes(obs["corrected"], (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    np.testing.assert_array_equal(target, reports[np.arange(64), :, source])
    if not (selected.reshape(8, 8).sum(1) == 1).all():
        raise ValueError("Expected exactly one confirmation per block")
    if not np.array_equal(corrected, np.where(selected, source, choice)):
        raise ValueError("A confirmation must recover only the selected source")

    pred = _codes(responses["pred"], (2, 2, 64, 4, 2, 4), 2)
    rebuild = _codes(responses["rebuild"], (2, 2, 64, 2, 4), 2)
    right = pred == target[None, None, :, None, None]
    # A policy uses the same instruction for all four answers, even in hindsight.
    hindsight = right.sum(-1).max(-1).sum(2)

    def apply(bit):
        return np.where(
            bit[None, None, :, None, None], right[..., 1, :], right[..., 0, :]
        )

    initial, actual, informed = map(apply, (choice, corrected, source))

    def counts(before, after, all_true):
        return _stages(*(arr.sum((2, 4)) for arr in (before, after, all_true)))

    hits = counts(initial, actual, informed)
    empty = np.zeros_like(initial)
    improved = counts(empty, ~initial & actual, ~initial & informed)
    harmed = counts(empty, initial & ~actual, initial & ~informed)
    source_hits = _stages((choice == source).sum(), (corrected == source).sum(), 64)
    delta, ci = _paired(initial, informed)
    internal = pred[:, :, :, 2]
    bit = choice[None, None, :, None]
    opposite = np.where(bit, internal[..., 0, :], internal[..., 1, :])
    original = np.where(bit, internal[..., 1, :], internal[..., 0, :])
    return {
        "sourceHits": source_hits,
        "hits": hits,
        "improved": improved,
        "harmed": harmed,
        "hindsight": hindsight,
        "damagedMatch": (rebuild[..., 0, :] == opposite).sum((2, 3)),
        "restoredMatch": (rebuild[..., 1, :] == original).sum((2, 3)),
        "delta": delta,
        "ci": ci,
        "sourcePass": np.asarray(source_hits[1] >= source_hits[2] + 2),
        "passed": (hits[:, :, 2, 3] >= hits[:, :, 2, 0] + 6) & (ci[..., 0] > 0),
        "possible": hindsight[:, :, 2] >= hits[:, :, 0, 3] + 6,
    }


def report():
    return {
        "run": 8885,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*range(8873, 8878), 8880, 8884)],
        "seed": SEED,
        "layout": (
            "Model, fixed/trained reader, direct/off/internal/explicit, stage. "
            "Stages are initial, eight confirmations, uniform expected eight and all "
            "true sources. Improved and harmed compare to initial answers. Hindsight "
            "selects the better instruction for each four-request policy. Paired "
            "differences use all true versus initial internal answers. Possible "
            "tests only the hindsight ceiling against direct with true sources."
        ),
    }, summarize(data.read(8884), data.responses(), bulletin.labels())


if __name__ == "__main__":
    data.io.save(data.file(8885, "score"), *report())
