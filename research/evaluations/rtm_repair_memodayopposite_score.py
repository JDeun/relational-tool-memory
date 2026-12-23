"""R8836. Replay delayed evidence on frozen platform readers and score by stream."""

import numpy as np
import rtm_repair_memodayopposite_data as data
import rtm_repair_memodayplatform_data as board
from rtm_repair_memodayplatform_policy import decode


def replay(future, choice, paired, source, native, contrast, explicit):
    # Each eight-policy batch uses one template and all eight positions.
    pos = (np.arange(128)[:, None] * 8 + np.arange(8)) % 64
    target = future[pos, :, source]
    answers = []
    for single, double in (
        (native[:, 1:3], contrast),
        (native[:, 3:5], explicit),
        (
            np.repeat(native[:, :1], 2, axis=1),
            np.repeat(future.min(-1)[:, None], 2, axis=1),
        ),
    ):
        pred = np.where(paired[..., None], double[pos, choice], single[pos, choice])
        answers.append((pred == target).sum((2, 3, 4)))
    return np.stack(answers)


def phases(correct, regime):
    if not (regime.reshape(64, 4, 32) == regime[:, ::32, None]).all():
        raise ValueError("Unexpected regime length")
    blocks = regime[:, ::32]
    batches = (blocks[:, :-1] == 3) & (blocks[:, 1:] < 2)
    mask = np.pad(batches, ((0, 0), (1, 0)))
    n = int(mask.sum()) * 64
    if n == 0:
        raise ValueError("No recovery to evaluate")
    wins = correct.reshape(6, 64, 4, 32, 8)[:, mask]
    recovery = np.stack(
        [wins[:, :, :8].sum((1, 2, 3)), wins[:, :, -8:].sum((1, 2, 3))], -1
    )
    by = np.stack(
        [(correct * (regime == i)[None, :, :, None]).sum((1, 2, 3)) for i in range(4)],
        -1,
    )
    return {"recoveryN": np.asarray(n), "recovery": recovery, "byRegime": by}


def contrast_test(sourceHits, hits, recovery, recoveryN):
    acc = sourceHits / 1024
    a = hits / 4096
    selected = a[:, 0, 4]
    diff = np.vstack(
        (
            acc[4] - acc[3],
            selected - a[:, 0, 5],
            selected - acc[4],
            selected - a[:, 1, 4],
            selected - a[:, 2, 4],
        )
    )
    delta = diff.mean(1)
    draws = np.random.default_rng(883402).integers(64, size=(4096, 64))
    ci = np.quantile(diff[:, draws].mean(-1), [0.025, 0.975], axis=1).T
    gain = (delta >= 0.01) & (ci[:, 0] > 0)
    return {
        "delta": delta,
        "ci": ci,
        "sourcePass": gain[0]
        & ((recovery[3, 0] - recovery[4, 0]) * 100 <= 2 * recoveryN),
        "allocationPass": gain[1:3],
        "unique": gain[3:].reshape(3, 2).all(0),
    }


def report():
    policy, hidden = data.read(8834), data.read(8835)
    future = board.read(8826)["future"]
    frozen = board.read(8830)
    correct = policy["choice"] == hidden["source"]
    sourceHits = correct.sum((2, 3))
    rows = []
    for m in range(2):
        raw = board.read(8828 + m)
        _, explicit = decode(raw["scores"], raw["mathScores"], np.sort(future, axis=-1))
        rows.append(
            replay(
                future,
                policy["choice"],
                policy["paired"],
                hidden["source"],
                frozen["native"][m],
                frozen["contrast"][m],
                explicit,
            )
        )
    hits = np.stack(rows)
    extra = phases(correct, hidden["regime"])
    gates = contrast_test(sourceHits, hits, extra["recovery"], extra["recoveryN"])
    return {
        "run": 8836,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8826, 8828, 8829, 8830, 8834, 8835)],
        "layout": "Source hits per arm, stream. Four departures per policy from fixed template t mod 8. Hits by model, internal/explicit/off, arm, stream. Recovery first and last 8 after 75 to <=10. Paired rate deltas signed minus ignore (source), then internal signed minus uniform allocation, direct, explicit and off (Qwen, Gemma each). Estimates conditional on this fixed reader panel.",
    }, {"sourceHits": sourceHits, "hits": hits, **extra, **gates}


if __name__ == "__main__":
    data.io.save(data.file(8836, "score"), *report())
