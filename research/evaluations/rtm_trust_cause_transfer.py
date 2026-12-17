"""R1681. Transfer the frozen state-supervised reader to R1116 without targets."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_timing_seal as timing
import rtm_trust_cause_factors as factors
import torch

archive = factors.archive
study, net = archive.study, archive.net
fit = study.fit
PATH = timing.root / "rtm-autoresearch-1681-transfer.npz"
TIMES = timing.root / "rtm-autoresearch-1681-times.json"
SOURCE = "a9cadc742679e50b13e1a81cbd6b37629eeecc7fb08c9e8500069e543d78fd3c"
KINDS = net.KINDS + ("same_mixed",)


def inputs():
    items, _, key = timing.load()
    assert key == SOURCE
    panel = timing.panel.panel
    h, training = panel.source.learn()
    assert training == panel.b.fresh.read(panel.fixed.direct.data.PATH)["training"]
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    xs = []
    for i, item in enumerate(items):
        with timing.panel.fresh.active(item["version"]):
            z = panel.batch(weights, item["data"], h, i, item["matched"])
        predicted = panel.predictions(z, z, h)
        for k, p in predicted["predictions"].items():
            if k not in ("ignore", "legacy_ignore"):
                np.testing.assert_allclose(
                    p, item["predictions"][k], rtol=0, atol=1e-10
                )
        xs.append(predicted["x"])
        print("replayed", item["version"], flush=True)
    return torch.tensor(xs, dtype=torch.float64).reshape(16384, 16)


def cause_only(off, full):
    a, _, r = factors.factors(off)
    c = factors.factors(full)[1]
    mass = factors.combine(a, c, r)
    cond = factors.ratio(off[..., 1], off.sum(-1))
    out = mass[..., None] * np.stack((1 - cond, cond), -1)
    np.testing.assert_allclose(
        out[..., [0, 3], :], off[..., [0, 3], :], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        out[..., 1].sum(-1), factors.variants(off, full)[2], atol=1e-10, rtol=0
    )
    return out


def prepare(path):
    x = inputs()
    off = 2 * x[:, 8:].numpy().reshape(-1, 4, 2)
    assert timing.sha(fit.PATH) == archive.LOCK
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.ARMS
        matrix = dict(zip(net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
    start = perf_counter()
    reader = net.Reader(path)
    times = {"model": perf_counter() - start, "read": {}}
    before = reader.base.net.ordinary()
    values = {"no_relation": off}
    for k in KINDS:
        w = matrix.get(k, matrix["internal"])
        start = perf_counter()
        full = fit.fit.infer(reader, x, w, k).numpy()
        times["read"][k] = perf_counter() - start
        values["full_" + k] = full
        values[k] = cause_only(off, full)
        print(k, times["read"][k], flush=True)
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    w = matrix["internal"]
    checks = reader.check(x[ids], w)
    for kind in ("no_relation", "no_episode", "internal"):
        p = fit.fit.infer(reader, x[ids], w, kind).numpy()
        base = off[ids.numpy()]
        target = values["internal"][ids.numpy()] if kind == "internal" else base
        np.testing.assert_allclose(cause_only(base, p), target, rtol=0, atol=1e-10)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    z = np.stack(list(values.values()))
    assert z.shape == (13, 16384, 4, 2) and z.min() >= 0 and z.max() <= 1 + 1e-12
    np.testing.assert_allclose(z.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    return {
        "source": np.array(SOURCE),
        "weights": np.array(archive.LOCK),
        "names": np.array(list(values)),
        "joint": z,
        "checks": np.array(json.dumps(checks, sort_keys=True)),
        "ordinary": np.array([6, 248320, 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, elapsed = prepare(Path(sys.argv[1]))
    fit.fit.save(doc, elapsed, PATH, TIMES, 1681)
