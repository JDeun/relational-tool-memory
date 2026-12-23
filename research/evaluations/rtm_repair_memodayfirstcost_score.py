"""R9246. Compare first and repeated decisions by correct actions per second."""

import numpy as np
import rtm_repair_memodayfirstcost_measure as m


def grade(raw, reference, correct):
    scores = raw["scores"]
    if (
        scores.shape != (32, 5, 4, 2, 8)
        or reference.shape != (32, 4, 2, 8)
        or correct.shape != (32, 4)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Misaligned decision scores")
    error = np.abs(scores - reference[:, None]).max((0, 1, 3, 4))
    wrong = np.count_nonzero(
        (scores > 0) != (reference[:, None] > 0), axis=(0, 1, 3, 4)
    )
    valid = (error <= 1e-4) & (wrong == 0)

    def times(key, common):
        repeated = np.median(raw[key], axis=1)
        return np.stack([repeated + raw[common][:, None], repeated]) / 1e9

    elapsed = times("wall", "common")
    seconds = elapsed.sum(1)
    cpu = times("cpu", "commonCPU").sum(1)
    hits = correct.sum(0)
    good = hits / seconds

    def compare(rates):
        return rates[..., 0, None] / rates[..., 2:] - 1

    ids = np.random.default_rng(924601).integers(32, size=(4096, 32))
    gains = compare(correct[ids].sum(1)[None] / elapsed[:, ids].sum(2))
    ci = np.moveaxis(np.quantile(gains, [0.025, 0.975], axis=1), 0, -1)
    repeats = np.array([1, 10, 100, 1000])[:, None]
    per_read = seconds[1] + raw["common"].sum() / 1e9 / repeats
    return {
        "maxError": error,
        "mismatch": wrong,
        "valid": valid,
        "hits": hits,
        "seconds": seconds,
        "cpuSeconds": cpu,
        "p95ms": np.quantile(elapsed, 0.95, axis=1) * 1000,
        "rate": 512 / seconds,
        "good": good,
        "relative": compare(good),
        "ci": ci,
        "wins": valid.all() & (ci[:, :, 0] > 0).all(1),
        "repeatGood": hits / per_read,
    }


def report():
    ref = m.only.read(9239)
    labels = m.only.pairing()[1]
    target = (
        np.where(ref["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1])
        .reshape(2, 32, 8)
        .transpose(1, 0, 2)
    )
    y = ref["scores"][0, [0, 1, 3, 4]].reshape(4, 2, 32, 8).transpose(2, 0, 1, 3)
    correct = ((y > 0) == target[:, None]).sum((2, 3))
    np.testing.assert_array_equal(
        correct.sum(0), m.only.read(9240)["hits"][0, [0, 1, 3, 4]]
    )
    return {
        "run": 9246,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9237, 9239, 9240, 9245)],
        "arms": m.ARMS,
        "seed": 924601,
        "layout": "First and cached stages. Summed wall and CPU seconds, p95 in ms per 16 decisions, actions and correct actions per second. Relative goodput vs concat and post. Repetition counts 1, 10, 100, 1000.",
    }, grade(m.read(9245), y, correct)


if __name__ == "__main__":
    m.io.save(m.file(9246, "score"), *report())
