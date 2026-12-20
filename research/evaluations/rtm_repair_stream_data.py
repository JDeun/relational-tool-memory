"""R6271. New families, masked reports and observed winner sequences."""

from itertools import product

import numpy as np
import rtm_repair_notice_data as previous
import rtm_repair_stream_text as language
import rtm_repair_stream_tools as tools

io = previous.io
REG = "56b49ccdf112ba004661649ce2a6fa03913f07eb"
SEED = 627101


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-stream-{label}.json"


DEST = file(6271, "data")


def sources(rng):
    n = 4096
    hazard = rng.choice([0.04, 0.22], size=n)
    truth = rng.integers(2, size=n)
    wins = []
    for t in range(7):
        if t:
            truth = truth ^ (rng.random(n) < hazard)
        wins.append(truth ^ (rng.random(n) > 0.85))
    return np.stack(wins, axis=1)


def audits(rng, sequence, family):
    # Evaluate settings once per input. Repeated occurrences of identical
    # deterministic past inputs index the receipt table rather than rerun it.
    n, t = sequence.shape
    forecasts = rng.integers(2, size=(n, t), dtype=np.int8)
    changed = np.where(sequence, forecasts, 1 - forecasts)
    old = rng.integers(2, size=(n, t, 2), dtype=np.int8)
    new = old ^ (changed[:, :, None] == np.arange(2))
    return {"family": family, "forecasts": forecasts, "before": old, "after": new}


def recover(a, prefix):
    f = a[prefix + "family"][:, None, None]
    key = (f, np.arange(2))
    outputs = a["book"][..., 1]
    changed = (
        outputs[(*key, a[prefix + "before"])] != outputs[(*key, a[prefix + "after"])]
    )
    if not np.all(changed.sum(-1) == 1):
        raise ValueError("A unique past change is required")
    return (changed.argmax(-1) == a[prefix + "forecasts"]).astype(np.int8)


def report():
    meta, a = previous.report_for(6271, REG, SEED, tools, language)
    if set(np.asarray(previous.language.NOTICES).flat) & set(
        np.asarray(language.NOTICES).flat
    ):
        raise ValueError("Reused notice")
    rng = np.random.default_rng(627102)
    a["book"] = np.array(
        [tools.call(f, j, m, "past") for f, j, m in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    train = sources(rng)
    histories = np.array(list(product(range(2), repeat=6)))
    for prefix, bits, ids in (
        ("learn_", train, rng.integers(3, size=len(train))),
        ("test_", np.tile(histories, (3, 1)), np.repeat(np.arange(3, 6), 64)),
    ):
        a.update({prefix + k: v for k, v in audits(rng, bits, ids).items()})
        recovered = recover(a, prefix)
        np.testing.assert_array_equal(recovered, bits)
        a[prefix + "observed"] = recovered
    meta.update(
        auditSeed=627102,
        tableCalls=24,
        auditLayout="Seven observations per train sequence. Six per test sequence, repeated for each new family. Observed one means the episode forecast matched the changed output. The generator state, next test bit and current topic labels for held tools are absent.",
    )
    return meta, a


if __name__ == "__main__":
    io.save(DEST, *report())
