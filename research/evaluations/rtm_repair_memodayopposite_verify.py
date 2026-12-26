"""R8837. Independently replay the six policies and their frozen readers."""

import numpy as np
import rtm_repair_memodayopposite_data as data
import rtm_repair_memodayplatform_data as platform
from rtm_repair_memodayopposite_check import check

eq = np.testing.assert_array_equal


def table(future, scores, native, contrast):
    """For each cache count, selected bit and true bit, count four correct digits."""
    eq(future.shape, (64, 4, 2))
    if (
        not np.isin(future, np.arange(8)).all()
        or (future[..., 0] == future[..., 1]).any()
    ):
        raise ValueError("Expected two different offered digits")
    eq(scores.shape, (64, 9, 4, 8))
    if scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("Invalid frozen scores")
    allowed = np.sort(future, axis=-1)
    logits = scores.astype(np.float64)

    def read(values):
        pair = np.take_along_axis(values, allowed, axis=-1)
        return np.where(pair[..., 1] > pair[..., 0], allowed[..., 1], allowed[..., 0])

    for i in range(9):
        eq(native[:, i], read(logits[:, i]), err_msg="native")
    counts = np.empty((3, 8, 64), dtype=np.int8)
    for code in range(8):
        paired, chosen, actual = code // 4, (code // 2) % 2, code % 2
        if paired:
            internal = read(logits[:, 1 + chosen] - logits[:, 2 - chosen])
            eq(internal, contrast[:, chosen], err_msg="contrast")
            explicit = read(logits[:, 3 + chosen] - logits[:, 4 - chosen])
            blank = allowed[..., 0]
        else:
            internal = native[:, 1 + chosen]
            explicit = native[:, 3 + chosen]
            blank = native[:, 0]
        correct = np.stack((internal, explicit, blank)) == future[..., actual]
        counts[:, code] = correct.sum(-1)
    return counts


def replay(tables, choice, paired, source, regime):
    """Match fixed language prompts to positions, then count outcomes by stream."""
    eq(tables.shape, (2, 3, 8, 64))
    eq(choice.shape, (6, 64, 128, 8))
    eq(paired.shape, choice.shape)
    eq(source.shape, choice.shape[1:])
    eq(regime.shape, source.shape[:2])
    blocks = regime[:, ::32]
    eq(blocks.repeat(32, axis=1), regime)
    eq(np.sort(blocks, axis=1), np.tile(np.arange(4), (64, 1)))
    # Every consecutive block of eight batches covers all 64 position IDs.
    prompt = np.arange(128 * 8).reshape(128, 8) % 64
    code = 4 * paired + 2 * choice + source
    hits = tables[:, :, code, prompt].sum((-2, -1), dtype=np.int64)
    same = choice == source
    source_hits = same.sum((-2, -1))
    recovery = np.zeros((6, 2), dtype=np.int64)
    n = 0
    for stream, sequence in enumerate(blocks):
        high = int(np.argmax(sequence))
        if high < 3 and sequence[high + 1] in (0, 1):
            start = 32 * (high + 1)
            recovery[:, 0] += same[:, stream, start : start + 8].sum((1, 2))
            recovery[:, 1] += same[:, stream, start + 24 : start + 32].sum((1, 2))
            n += 64
    return {
        "sourceHits": source_hits,
        "hits": hits,
        "recovery": recovery,
        "recoveryN": np.asarray(n),
    }


def comparisons(source_hits, hits, recovery, n):
    """All nine paired rate differences share the same stream multiplicities."""
    internal = hits[:, 0, 4]
    # Convert one correct source into its four correct direct answers.
    differences = np.vstack(
        (
            4 * (source_hits[4] - source_hits[3]),
            internal - hits[:, 0, 5],
            internal - 4 * source_hits[4],
            internal - hits[:, 1, 4],
            internal - hits[:, 2, 4],
        )
    )
    draws = np.random.default_rng(883402).integers(64, size=(4096, 64))
    repeat = np.stack([np.bincount(row, minlength=64) for row in draws])
    totals = differences.sum(1)
    denominator = 64 * 4096
    ci = np.percentile(differences @ repeat.T, [2.5, 97.5], axis=1).T / denominator
    passes = (100 * totals >= denominator) & (ci[:, 0] > 0)
    kept = n > 0 and 100 * (recovery[3, 0] - recovery[4, 0]) <= 2 * n
    return {
        "delta": totals / denominator,
        "ci": ci,
        "sourcePass": np.asarray(passes[0] and kept),
        "allocationPass": passes[1:3],
        "unique": passes[3:].reshape(3, 2).all(axis=0),
    }


def report():
    public, policy, truth, score = map(data.read, range(8833, 8837))
    check(public, policy, truth)
    future = platform.read(8826)["future"]
    lock = platform.read(8830)
    counts = np.stack(
        [
            table(
                future,
                platform.read(8828 + i)["scores"],
                lock["native"][i],
                lock["contrast"][i],
            )
            for i in range(2)
        ]
    )
    result = replay(
        counts, policy["choice"], policy["paired"], truth["source"], truth["regime"]
    )
    result.update(
        comparisons(
            result["sourceHits"],
            result["hits"],
            result["recovery"],
            result["recoveryN"],
        )
    )
    for key, value in result.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if key in ("delta", "ci"):
            np.testing.assert_allclose(
                score[key], value, rtol=0, atol=1e-13, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8837,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8826, 8828, 8829, 8830, 8833, 8834, 8835, 8836)
        ],
        "layout": "Replayed delayed source choices and allocation, frozen native and paired decisions, recovery and nine paired stream differences.",
    }, {
        "audited": np.asarray(
            [policy["choice"].size, policy["calls"].sum()], dtype=np.int64
        ),
        "reproduced": np.ones(2, dtype=bool),
        **{k: result[k] for k in ("sourcePass", "allocationPass", "unique")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8837, "verify"), *report())
