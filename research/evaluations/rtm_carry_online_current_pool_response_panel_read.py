"""R2847–2848. Use frozen R2830 reads on five panels, deduplicating identical inputs."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_response_panels as panels
import rtm_carry_online_current_pool_response_write_slopes as locked
import torch

fit = panels.fit
PATH = fit.PATH.with_name("rtm-autoresearch-2848-response-read.npz")


def load(n):
    d, stops, x, j, key = panels.archive.inputs(n)
    combined = panels.archive.verify(n, d, j, key)
    with np.load(panels.PATHS[n]) as r:
        assert int(r["trial"]) == n and str(r["source"]) == key
        assert str(r["combined"]) == fit.model.sha(panels.archive.PATHS[n])
        c = r["checks"]
        assert c.shape == (6,) and c[:4].max() < 1e-11 and c[4] > 0 and c[5] < 1e-10
        v, stats = r["evidence"], r["stats"]
    assert v.shape == (256, 9, 4, 64, 4) and stats.shape == (256, 9, 4, 64, 2, 4)
    np.testing.assert_allclose(stats.sum(-2), combined, atol=1e-11, rtol=0)
    p, q, h, w = np.moveaxis(v, -1, 0)
    assert v.min() >= 0 and v.max() <= 1 + 1e-11
    np.testing.assert_allclose(h, p * w + (1 - w) * q, atol=1e-11, rtol=0)
    steps = d["steps"]
    t = np.arange(64)
    eligible = (steps[:, :, None] == t).any(1)[:, None, None, :] & (
        t >= steps[:, None, :4, None] + 2
    )
    np.testing.assert_array_equal(w > 0, np.broadcast_to(eligible, w.shape))
    np.testing.assert_allclose(p, stats[..., 0, 2] * eligible, atol=1e-11, rtol=0)
    e, live = fit.evidence(v)
    return d, stops, fit.rows(x, e), live, combined, stats


def unique():
    rows = []
    for n in panels.TRIALS:
        pairs = load(n)[2]
        rows.append(pairs.reshape(-1, 2, 8))
    raw = np.concatenate(rows)
    u, idx = np.unique(raw, axis=0, return_inverse=True)
    np.testing.assert_array_equal(u[idx.ravel()], raw)
    return u, idx.reshape(5, 256, 9, 4, 2)


@torch.no_grad()
def evaluate(reader, raw):
    start = perf_counter()
    times = []
    scores = []
    with np.load(fit.PATH) as f:
        for name in fit.READ:
            w = torch.from_numpy(f[name if name in fit.FIT else "internal"])
            k = "internal" if name == "reversed" else name
            x = raw
            if name == "reversed":
                x = raw.clone()
                x[:, 1, 4] *= -1
            start = perf_counter()
            s = torch.cat([fit.joint.read(reader, b, w, k) for b in x.split(256)])
            times.append(perf_counter() - start)
            assert s.isfinite().all()
            if k == "relationOff":
                assert s.abs().max() < 1e-10
                s.zero_()
            scores.append(s.numpy())
            print(name, times[-1], flush=True)
        probe = raw[torch.linspace(0, len(raw) - 1, 16).long()]
        checks = fit.joint.audit(reader, probe, torch.from_numpy(f["internal"]))
    return np.stack(scores), np.array(times), checks


def run(path):
    assert not PATH.exists() and fit.model.sha(fit.PATH) == locked.LOCK
    keys = [fit.model.sha(p) for p in panels.PATHS.values()]
    u, index = unique()
    print("unique", len(u), flush=True)
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    source = fit.train.old.score.test
    assert fit.model.sha(source.PATHS["0.8B"]) == source.LOCKS[0]
    with np.load(source.PATHS["0.8B"]) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["mixed"])
        assert float(f["scale"]) == reader.scale[False]
    scores, times, checks = evaluate(reader, torch.from_numpy(u))
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    fit.model.save(
        PATH,
        {
            "sources": np.array(keys),
            "inputs": u,
            "index": index,
            "scores": scores,
            "seconds": times,
            "checks": checks,
            "weights": np.array(locked.LOCK),
            "names": np.array(fit.READ),
            "ordinary": np.array([6, 0]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
