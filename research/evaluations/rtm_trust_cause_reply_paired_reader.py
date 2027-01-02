"""R1705. Freeze paired R1116 reads, including removal and restoration probes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_reply_discount as fit
import rtm_trust_cause_reply_pairs as pairs
import torch

seal = pairs.timing
LOCK = "c5f41fff3eddf2dc92cd739eaf278ca1cdc3253db46f2d38efda673a5c6e7ae8"
READER = "7a952153cc2d861c9fe0486347c8ae210e82bbbd5acafc0f3947b22736d901f8"
PATH = seal.root / "rtm-autoresearch-1705-paired.npz"
TIMES = seal.root / "rtm-autoresearch-1705-times.json"
ARMS = fit.ARMS
NAMES = ("original", "flipped")


def discounts(z, omit):
    factor = fit.old.last.factor
    a, c, _ = factor(z[-1])
    b, h, _ = factor(omit)
    d = np.where((a > 0) & (b > 0), c - h, 0)
    weights = []
    for v in z:
        m = c - factor(v)[1]
        w = np.divide(m, d, out=np.zeros_like(m), where=abs(d) > 1e-12).clip(0, 1)
        np.testing.assert_allclose(w * d, m, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            pairs.source.cause_only(z[-1], v), v, rtol=0, atol=1e-10
        )
        weights.append(w)
    return d, np.stack(weights)


def prepare(path):
    assert seal.sha(pairs.PATH) == LOCK and seal.sha(fit.PATH) == READER
    with (
        np.load(pairs.PATH, allow_pickle=False) as src,
        np.load(fit.PATH, allow_pickle=False) as f,
    ):
        assert str(src["source"]) == pairs.source.SOURCE
        assert tuple(f["names"]) == ARMS
        matrix = dict(zip(fit.net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
        data = src["joint"].reshape(3, -1, 4, 2)
        latest = src["latest"].ravel()
    t = perf_counter()
    reader = fit.Reader(path)
    times = {"model": perf_counter() - t, "read": {}}
    before = reader.base.net.ordinary()
    omit = data[2]
    seq = []
    checks = {}
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    probe = None
    for label, off in zip(NAMES, data[:2], strict=True):
        x = torch.from_numpy(np.stack([omit, off], 1).reshape(-1, 16) / 2)
        rows = []
        times["read"][label] = {}
        for k in ARMS:
            w = matrix.get(k, matrix["internal"])
            t = perf_counter()
            v = fit.trial.fit.infer(reader, x, w, k).numpy()
            times["read"][label][k] = perf_counter() - t
            np.testing.assert_allclose(
                v[latest < 0], off[latest < 0], atol=1e-10, rtol=0
            )
            rows.append(v)
            print(label, k, times["read"][label][k], flush=True)
        z = np.stack(rows)
        np.testing.assert_allclose(z[5], off, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(z[-1], off)
        d, weights = discounts(z, omit)
        checks[label] = reader.check(x[ids], matrix["internal"])
        if probe is None:
            probe = (x[ids], z[0, ids.numpy()])
        seq.append((d, weights, z[..., 1].sum(-1)))
    replay = fit.trial.fit.infer(
        reader, probe[0], matrix["internal"], "internal"
    ).numpy()
    np.testing.assert_allclose(replay, probe[1], rtol=0, atol=1e-10)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    delta, weights, tool = map(np.stack, zip(*seq, strict=True))
    assert tool.shape == (2, 8, 16384) and tool.min() >= 0 and tool.max() <= 1 + 1e-12
    return {
        "source": np.array(pairs.source.SOURCE),
        "pairs": np.array(LOCK),
        "reader": np.array(READER),
        "names": np.array(ARMS),
        "conditions": np.array(NAMES),
        "delta": delta,
        "discount": weights,
        "tool": tool,
        "checks": np.array(json.dumps(checks, sort_keys=True)),
        "ordinary": np.array([6, 248320, 0]),
        "restore": np.array(abs(replay - probe[1]).max()),
        "ids": ids.numpy(),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.trial.fit.save(doc, times, PATH, TIMES, 1705)
