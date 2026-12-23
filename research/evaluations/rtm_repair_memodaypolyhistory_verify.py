"""R9429. Independently check evidence, prior model outputs, storage and costs."""

import numpy as np
import rtm_repair_memodaypolyhistory_qwen as m
from rtm_repair_memodaypolyhistory_audit import expectations, qwen, reference

eq = np.testing.assert_array_equal


def close(a, b, tol=1e-9):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def check(j, raw, s, p, truth, freq):
    eq(raw["p"], p)
    assert 0 < p.min() <= p.max() < 1
    eq(raw["ns"].shape, (24, 3, 6, 9, 3))
    eq(raw["scores"].shape, (3, 6, 9, 32, 16))
    eq(raw["errors"].shape, (3, 9, 3))
    eq(raw["restoration"].shape, (3, 4, 6))
    assert (
        np.min(raw["ns"]) > 0
        and min(raw["errors"].min(), raw["restoration"].min()) >= 0
    )
    rng = np.random.default_rng(942601)
    eq(raw["order"], np.stack([rng.permutation(18) for _ in range(24)]))
    scores = raw["scores"]
    direct = reference(j, p)
    err = np.abs(scores[:, 2:].swapaxes(1, 2) - direct).max()
    close(scores[:, 2:].swapaxes(1, 2), direct, 1e-4)
    if j == 0:
        poly = qwen(p)
        close(scores[:, 0], poly, 1e-4)
        err = max(err, abs(scores[:, 0] - poly).max())
    hits = 512 - np.count_nonzero(
        (scores.reshape(3, 6, 9, 2, 16, 16) > 0) != truth, axis=(-3, -2, -1)
    )
    eq(s["hits"], hits)
    flip = np.sum((scores[:, 0] > 0) ^ (scores[:, 1] > 0))
    difference = abs(scores[:, 0] - scores[:, 1]).max()
    eq(s["error"], [difference, raw["errors"].max(), flip])
    restored = not np.any(raw["restoration"]) and all(
        np.array_equal(scores[:, :, step], scores[:, :, 0]) for step in (2, 4, 6, 8)
    )
    eq(s["restored"], restored)
    valid = (
        restored and not flip and raw["errors"].max() <= 0.001 and difference <= 0.0001
    )
    eq(s["valid"], valid)
    for i, n in enumerate((16, 256, 4096)):
        cpu = n * 32 * 10 + 768
        cache_bytes = (
            np.array([0, 2, 0, 1, 1, 1]) * 256 * (1024 if j == 0 else 1536) * 4
        )
        eq(s["bytes"][i, :, 0], cpu)
        eq(s["bytes"][i, :, 1], cache_bytes)
        eq(raw["storage"][:, i], np.broadcast_to(s["bytes"][i], (24, 6, 2)))
        wall, processor, peak = raw["ns"][:, i].transpose(3, 0, 1, 2)
        total = wall.sum(-1)
        mean = total.mean(0)
        close(
            s["timing"][i],
            np.stack(
                [
                    mean,
                    np.percentile(total, 95, axis=0),
                    processor.sum(2).mean(0),
                    wall[:, :, 0].mean(0),
                    wall[:, :, 1:].sum(2).mean(0),
                ],
                axis=-1,
            )
            / 1e6,
        )
        eq(s["peak"][i], peak.max(axis=(0, 2)))
        successes = hits[i].sum(1)
        close(s["rate"][i], successes * 1e9 / mean, 1e-6)
        for k in range(4):
            times = freq @ total
            if k == 0:
                draws = 1 - times[:, 1] / times[:, 0]
                point = 1 - mean[1] / mean[0]
            else:
                draws = (
                    times[:, 1 + k] * successes[1] / (times[:, 1] * successes[1 + k])
                )
                point = mean[1 + k] * successes[1] / (mean[1] * successes[1 + k])
            close(s["point"][i, k], point)
            close(s["ci"][i, k], np.percentile(draws, [2.5, 97.5]))
    eq(s["reuse"], valid and s["ci"][2, 0, 0] >= 0.2)
    win = valid and all(
        s["point"][2, k] >= 1.1 and s["ci"][2, k, 0] > 1 for k in (1, 2, 3)
    )
    eq(s["win"], win and max(successes[2:5]) - successes[1] <= 9)
    return err


def report():
    p, truth = expectations()
    scores = m.read(9428)
    draws = np.random.default_rng(942801).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in draws])
    discrepancies = [
        check(j, m.read(9426 + j), {k: a[j] for k, a in scores.items()}, p, truth, freq)
        for j in (0, 1)
    ]
    return {
        "run": 9429,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9386, 9392, 9426, 9427, 9428)],
        "layout": "Independent history joins and replay, direct and Qwen reference scores, full output restoration, retained bytes and paired throughput.",
    }, {
        "reproduced": np.asarray(True),
        "referenceError": np.array(discrepancies),
        "reuse": np.asarray(scores["reuse"].all()),
        "win": np.asarray(scores["win"].all()),
    }


if __name__ == "__main__":
    m.io.save(m.file(9429, "verify"), *report())
