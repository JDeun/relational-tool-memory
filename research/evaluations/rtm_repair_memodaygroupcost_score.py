"""R9350. Compute paired correct-throughput ratios for routed GPU readers."""

import numpy as np
import rtm_repair_memodaygroupcost_qwen as m


def compare(raw, reference, selection, model, labels, truth, draws):
    sign = selection["sign"][:24, :, :, 6].transpose(0, 2, 1, 3)[:, :, None]
    prefer = selection["prefer"][:24].transpose(0, 2, 1)[:, :, None]
    slot = np.repeat(sign.reshape(24, 6, 1, 3, 2, 16), 4, axis=-1)
    lookup = reference["scores"][model, 0, [0, 1, 6, 7, 10]]
    source = reference["direction"][0, 0]
    expected = np.where(
        (slot == source)[..., None],
        lookup[None, None, :, None, 0, None],
        lookup[None, None, :, None, 1, None],
    )
    target = np.where(
        np.repeat(truth[:24].reshape(24, 6, 2, 16), 4, axis=-1)[..., None] > 0,
        labels[..., 0],
        labels[..., 1],
    )
    hits = (raw["pred"] == target[:, :, None, None]).sum((-1, -2, -3))
    stable = bool(
        np.array_equal(raw["group"], selection["group"][:24])
        and np.all(raw["prefer"] == prefer)
        and np.all(raw["sign"] == sign)
        and np.all(raw["error"] <= 1e-4)
        and np.all(np.abs(expected - raw["scores"]) <= 1e-4)
        and np.array_equal(expected > 0, raw["pred"])
        and np.array_equal(raw["pred"], raw["scores"] > 0)
        and np.array_equal(raw["scores"][:, :, :, 0], raw["scores"][:, :, :, 2])
    )
    axes = (0, 1, 3)
    correct = hits.sum((1, 3))
    times = raw["wall"].sum((1, 3))
    rate = correct.sum(0) * 1e9 / times.sum(0)
    paired = correct[draws].sum(1) / times[draws].sum(1)
    bounds = np.quantile(paired[:, :1] / paired[:, 2:], [0.025, 0.975], axis=0).T
    total = correct.sum(0)
    superior = bool(
        stable
        and total[0] > total[1]
        and np.all(total[0] >= total[2:])
        and np.all(bounds[:, 0] > 1)
    )
    return {
        "hits": hits,
        "stable": stable,
        "superior": superior,
        "meanUs": raw["wall"].mean(axes) / 1e3,
        "p95Us": np.quantile(raw["wall"], 0.95, axis=axes) / 1e3,
        "cpuUs": raw["cpu"].mean(axes) / 1e3,
        "peakBytes": raw["peak"].max(axes),
        "rate": rate,
        "ratio": rate[0] / rate[2:],
        "ci": bounds,
    }


def report():
    ref = m.transfer.read(9326)
    labels = m.transfer.focus.labels(m.transfer.read(9323)["index"])
    truth = m.compete.read(9343)["truth"]
    selection = m.compete.read(9345)
    draws = np.random.default_rng(935001).integers(24, size=(4096, 24))
    out = [
        compare(m.read(n), ref, selection, i, labels, truth, draws)
        for i, n in enumerate((9348, 9349))
    ]
    return {
        "run": 9350,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9323, 9326, 9343, 9345, 9348, 9349)],
        "seed": 935001,
        "layout": "Per-model full-state readout time per batch of 512 decisions, incremental peak, and correct rate versus direct attention, original block and hz.",
    }, {k: np.stack([v[k] for v in out]) for k in out[0]}


if __name__ == "__main__":
    m.io.save(m.file(9350, "score"), *report())
