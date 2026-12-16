"""R931. Sum loss on the exact two-dimensional partition of admissible discounts."""

import argparse

import numpy as np
import rtm_recheck_early as early
import torch

p, b, r = early.p, early.b, early.r
LOCK = r.ROOT / "rtm-autoresearch-931-choices.json.gz"
FIRST = np.array([i < 0 for i, j in p.NODES])


def choose(q, rates):
    return p.rank(q - np.where(FIRST, *rates))


def cells(q, loss):
    axes = (early.grid(q[:, FIRST]), early.grid(q[:, ~FIRST]))
    diff = np.zeros(tuple(len(x) + 1 for x in axes))
    counts = np.zeros(diff.shape, dtype=int)

    def intervals(prior, row, axis):
        left = 0
        for j in range(prior + 1, 7 if prior < 0 else 8):
            node = p.NODES.index((prior, j))
            forced = j == (6 if prior < 0 else 7)
            right = (
                len(axis) if forced else int(axis.searchsorted(row[node], side="right"))
            )
            if left < right:
                yield j, left, right
                left = right
            if left == len(axis):
                break
        assert left == len(axis)

    for row, values in zip(q, loss, strict=True):
        for i, a, c in intervals(-1, row, axes[0]):
            for j, d, e in intervals(i, row, axes[1]):
                val = values[p.PAIRS.index((i, j))]
                for u, v, sign in ((a, d, 1), (a, e, -1), (c, d, -1), (c, e, 1)):
                    diff[u, v] += sign * val
                    counts[u, v] += sign
    assert (counts.cumsum(0).cumsum(1)[:-1, :-1] == len(q)).all()
    return axes, diff.cumsum(0).cumsum(1)[:-1, :-1] / len(q)


def sweep(q, loss):
    axes, table = cells(q, loss)
    idx = np.flatnonzero(table <= table.min() + 1e-12)[-1]
    rates = [
        float(a[k])
        for a, k in zip(axes, np.unravel_index(idx, table.shape), strict=True)
    ]

    def actual(z):
        return float(loss[np.arange(len(q)), choose(q, z)].mean())

    for i, j in ((0, 0), (-1, -1), (0, -1), (-1, 0)):
        assert abs(actual((axes[0][i], axes[1][j])) - table[i, j]) < 1e-12
    rate = early.grid(q)
    diagonal = table[axes[0].searchsorted(rate), axes[1].searchsorted(rate)]
    shared = early.sweep(q, loss)
    assert abs(diagonal.min() - shared["loss"]) < 1e-12
    fit = actual(rates)
    assert abs(fit - table.min()) < 2e-12
    return {
        "rates": rates,
        "checked": table.size,
        "loss": fit,
        "gain": actual((1.0, 1.0)) - fit,
        "sharedGain": shared["gain"],
        "residual": abs(float(table.flat[idx]) - fit),
    }


def prepare():
    src, held, ref, archive, prices, train = early.training_inputs()
    fitted = sweep(*train)
    q = early.ratios(np.array([v["x"] for v in held]), prices)
    np.testing.assert_array_equal(choose(q, [1, 1]), ref["value"])
    np.testing.assert_array_equal(choose(q, [0, 0]), ref["first"])
    selected = choose(q, fitted["rates"])
    return (
        {
            "run": 931,
            "source": src["source"],
            "training": fitted,
            "selected": selected.tolist(),
        },
        held,
        ref,
        archive,
        q,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not LOCK.exists()
        doc = prepare()[0]
        b.fresh.write(LOCK, doc)
        print(doc["training"], r.trial.digest(doc))
    else:
        b.decoder.print_report(early.evaluate(prepare(), LOCK, sweep, 1e-10))
