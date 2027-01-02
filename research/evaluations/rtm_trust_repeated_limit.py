"""R1648. Bound three signed trust updates with matched decisions on indistinguishable pairs."""

import numpy as np
import rtm_trust_blocks_score as score
import torch

blocks = score.study
b = score.b
LOCKS = {
    "olmo-1b": (
        "c7380a7816142e08afc0764671ed3ef189cc85aad5023156331eb87823b89bdc",
        "de47a6c574768f3f6f1a1dad26119dd3e0271e3c59615e4f9715793258dc2df1",
    ),
    "qwen-2b": (
        "aa50c400637bdade6043d4f1f587b2b927f2420201ab93fcafbad9eb507a76ee",
        "3ea54af8eb432f4679c109bb544a56b37f9d64d0b329815775d8079cb7a7583a",
    ),
    "gemma-e2b": (
        "4e49dfe88589616e7941af5254b8f6e86597f63a16aceae67a3fa5889102e759",
        "f067f11618708a2871abb5f86ad9cef62f8915f5bd79b62671b0ff644161f7d8",
    ),
}
SPAN = 0.001
MODES = ("block", "until_check")


def envelope(curves, labels, z):
    """Columns give the grid witness, certified upper bound, and full action gain."""
    assert len(curves) == len(labels) and len(labels) in (1, 2)
    n = max(1, int(np.ceil(abs(z) / SPAN)))
    grid = np.linspace(0, z, n + 1)
    predictions = np.stack([blocks.surf.predict(curve, grid) for curve in curves])
    assert predictions.shape == (len(labels), n + 1, 16)
    loss = ((predictions - labels[:, None, :]) ** 2).mean((0, 2)) / 4
    witness = loss[0] - loss.min()
    slack = (1 / 8 + np.sqrt(3) / 9) * (z / n) ** 2 / 32 + 1e-12
    return np.array([witness, witness + slack, loss[0] - loss[-1]])


def data():
    doc = b.fresh.read(blocks.PATH)
    assert score.digest(doc) == score.LOCK
    old, _ = blocks.study.inputs()
    direct = score.base.link(None, blocks.surf.DIRECT)
    assert blocks.forecasts(doc["data"], direct, old) == doc["forecasts"]
    signals = dict(direct["signals"])
    forecasts = dict(doc["forecasts"])
    for model, (key, lock) in LOCKS.items():
        aligned = score.base.link(model, key)
        rec = b.fresh.read(score.path(model))
        assert (
            score.digest(rec) == lock and rec["parent"] == key and rec["model"] == model
        )
        assert (
            rec["source"] == score.LOCK
            and blocks.forecasts(doc["data"], aligned, old) == rec["forecasts"]
        )
        signals.update(aligned["signals"])
        forecasts.update(rec["forecasts"])
    assert len(signals) == 6 and len(forecasts) == 12
    return doc["data"], old, signals, forecasts


def evaluate(name, signal, forecasts, parts, y, first, ref):
    model = name if name in LOCKS else None
    values = np.empty((3, 128, 2, 3))
    for j, cut in enumerate(blocks.CUTS):
        slot = blocks.surf.baseline.trial.data.ORDER.index(("active", cut))
        zs = np.array([16 * blocks.aligned_signal(model, row[slot]) for row in signal])
        span = slice(cut, cut + 16)
        targets = y[:, span]
        for mode, label in enumerate(MODES):
            curves = [score.curve(row[j], bool(mode)) for row in parts]
            p = np.asarray(forecasts[name + "_" + label])[:, span, :, 1].sum(-1)
            full = np.array(
                [blocks.surf.predict(c, z) for c, z in zip(curves, zs, strict=True)]
            )
            off = np.array([blocks.surf.predict(c, 0.0) for c in curves])
            np.testing.assert_allclose(full, p, rtol=0, atol=1e-10)
            np.testing.assert_allclose(off, ref[:, span], rtol=0, atol=1e-10)
            for i, t in enumerate(first):
                for start in range(2 * i, 2 * i + 2, 2 if t >= cut else 1):
                    group = slice(start, start + (2 if t >= cut else 1))
                    z = zs[group]
                    assert np.all(z == z[0])
                    values[j, group, mode] = envelope(
                        curves[group], targets[group], z[0]
                    )
            actual = ((off - targets) ** 2 - (p - targets) ** 2).mean() / 4
            np.testing.assert_allclose(
                values[j, :, mode, 2].mean(), actual, atol=1e-10, rtol=0
            )
    return values


def summarize(values):
    # The group average is copied to each member so a pair has the same weight
    # whether its two actions were constrained to agree or not.
    best = np.stack(values).max(0)
    result = {}
    for i, k in enumerate((*MODES, "either")):
        arr = best[:, :, i] if i < 2 else best.max(2)
        cuts = arr.mean(1)
        grid, upper, discrete = cuts.sum(0)
        assert 0 <= grid <= upper < grid + 1e-7 and discrete <= upper
        result[k] = {
            "grid": float(grid),
            "upper": float(upper),
            "upperByCut": cuts[:, 1].tolist(),
            "fullOrOff": float(np.maximum(arr[..., 2], 0).mean(1).sum()),
            "below": bool(upper < 0.0005),
        }
    return result


def report():
    parts, old, signals, forecasts = data()
    _, y, _ = score.plan.age.controls()["pairs"]
    y = y.reshape(128, 64)
    first = old["firstDifference"]["active"]
    ref = np.array([r["active"]["joint"] for r in old["paths"]])[..., 1].sum(-1)
    stats = {
        k: evaluate(k, v, forecasts, parts, y, first, ref) for k, v in signals.items()
    }
    out = {k: summarize([v]) for k, v in stats.items()}
    for key, internal in (("allInternal", True), ("allDirect", False)):
        out[key] = summarize([v for k, v in stats.items() if (k in LOCKS) == internal])
    return {
        "run": 1648,
        "source": score.LOCK,
        "parents": LOCKS,
        "newTargets": 0,
        "pairs": 64,
        "shared": [int((np.asarray(first) >= cut).sum()) for cut in blocks.CUTS],
        "base": float(((ref - y) ** 2).mean()),
        "span": SPAN,
        "bounds": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
