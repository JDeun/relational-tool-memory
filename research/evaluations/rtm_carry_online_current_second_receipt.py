"""R3179. Recover receipt-time probabilities without second answers or targets."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_replication as rep
import torch

panel = rep.panel
archive = rep.archive
RUNS = (*rep.TRIALS, 3086)
LOCKS = ["fcb24d626ad1dd2dc3a8b9c68c36e79c6afae736498e8bf7657bf3e75f685162", "10940ec64b88adf6e7f3821bfd3b7c4851dff9d842cc0a8672a747c0ec17d5ab", "d8d45c67acde8b21b0f0e4b8dde8463d0feba393b98b60d7318e157109db3acc", "b0ed716ce423680536cdb50ce5a9f7f56efef7a2bbbfa266f5cd8a9d4beacc31", "6164a910a2ba1c50d36fc500e70938742f6aa992ab9cac3797df4f07eb89846b", "d2d286bc14017777571b185f1b176b3c18fb60086f82c6963d479b81b6bb500d"]
PATHS = {
    n: panel.PATH.with_name(f"rtm-autoresearch-3179-receipt-{n}.npz") for n in RUNS
}


def inputs(n):
    lock = LOCKS[RUNS.index(n)]
    if n != 3086:
        d, _, first, _, doc = archive.load(n, lock)
    else:
        assert panel.seal.sha(panel.PATH) == lock
        steps, flips, _, _, first, one = panel.inputs()
        with np.load(panel.frozen.data.PATH) as f, np.load(panel.PATH) as g:
            d = {k: f[k] for k in ("x", "steps", "flips", "grid")}
            doc = {k: g[k] for k in g.files}
        panel.check(doc, steps, flips, first, one)
    return d, first, doc["grid"], doc["blind"]


def receipt(raw, steps, received):
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    result = []
    for j, step in enumerate(steps[:6]):
        k = 2 << j
        ids = np.arange(k)
        log = raw[0, starts[step] + ids]
        err = (received[:, None] % k) ^ ids
        mass = panel.WEIGHTS.reshape(-1, k).sum(0)[err] * np.exp(log - log.max())
        result.append((mass * ((err >> j) & 1)).sum(1) / mass.sum(1))
    return np.stack(result, -1)


def build(n):
    ref = archive.archive.reference
    src = panel.panel if n == 3086 else archive.archive.TRIALS[n].panel
    d, first, _, blind = inputs(n)
    result = []
    with patch.object(ref, "panel", src):
        for i, (args, slots, bits) in enumerate(ref.rows()):
            np.testing.assert_array_equal(args[3], d["steps"][i])
            raw = panel.mix.tree.tree(args, slots)
            obs = int(bits @ (1 << np.arange(8))) ^ d["flips"][i]
            result.append(receipt(raw, args[3], obs))
    values = np.stack(result)
    assert values.shape == (256, 9, 6) and (first < 4).all()
    idx = np.arange(4)
    np.testing.assert_allclose(
        values[:, :, :4], d["grid"][:, :, idx, idx, 0], rtol=0, atol=1e-12
    )
    for layer in blind:
        np.testing.assert_allclose(
            values[:, :, 5], layer[:, :, 5, 0], rtol=0, atol=1e-12
        )
    return {
        "receipt": values,
        "trial": np.array(n),
        "source": np.array(LOCKS[RUNS.index(n)]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in map(int, sys.argv[1:]):
        panel.frozen.model.save(PATHS[n], build(n))
