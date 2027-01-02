"""R2561–2564. Write the same experience alongside each new relation state."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_stability as stable
import torch

centers = stable.fit.centers
data = stable.train.data
model = stable.model
folded = centers.folded
fit = folded.fit
PATH = centers.PATH.with_name("rtm-autoresearch-2564-refresh.npz")
READ = (*centers.READ, "relationOff", "experienceOff")
S, T = np.triu_indices(8)
S, T = S[S < 4], T[S < 4]
FIRST = np.flatnonzero(S == T)


def refresh(x, old, chosen, steps):
    assert old.shape == (*chosen.shape, 2, 8)
    assert (chosen >= 0).all() and (chosen <= np.arange(4)).all()
    rows = old[:, :, S].copy()
    h, p = np.indices(chosen.shape[:2])
    j = chosen[:, :, S]
    np.testing.assert_array_equal(
        rows[..., 0, :], x[h[..., None], p[..., None], j, 0, :]
    )
    rows[..., 1, 1] = (steps[:, None, T] - steps[h[..., None], j]) / 63
    state = x[:, :, T, 1, :]
    rows[..., 1, 5:] = state[..., [2, 3, 1]]
    np.testing.assert_array_equal(rows[:, :, FIRST], old)
    np.testing.assert_array_equal(rows[..., 1, 2:5], old[:, :, S, 1, 2:5])
    assert np.isfinite(rows).all() and abs(rows).max() <= 1 + 1e-10
    return rows


def inputs():
    memory = data.score.previous.memory
    sources = [
        (data.PATH, stable.train.old.SOURCE),
        (data.old.data.PATH, data.old.SOURCE),
        (memory.PATH, data.score.previous.LOCK),
        (fit.PATH, folded.SOURCE),
    ]
    assert all(model.sha(p) == key for p, key in sources)
    with (
        np.load(data.PATH) as f,
        np.load(data.old.data.PATH) as src,
        np.load(memory.PATH) as dev,
    ):
        x = refresh(src["test_x"], f["test_x"], f["test_j"], dev["steps"])
        assert x.shape == (384, 9, 26, 2, 8)
        for t in range(8):
            keys = 256 * np.arange(384)[:, None] + dev["flips"] % (2 ** (t + 1))
            _, ix, rev = np.unique(keys.ravel(), return_index=True, return_inverse=True)
            v = x[:, :, T == t].reshape(keys.size, -1)
            np.testing.assert_array_equal(v, v[ix][rev.ravel()])
    return x


def run(path):
    x = inputs()
    u, inv = np.unique(x.reshape(-1, 2, 8), axis=0, return_inverse=True)
    index = inv.ravel().reshape(x.shape[:-2])
    np.testing.assert_array_equal(u[index], x)
    print("unique", len(u), flush=True)
    rows = torch.from_numpy(u)
    with np.load(fit.PATH) as f:
        params = {
            k: torch.from_numpy(f[k if k in fit.FIT else "internal"]) for k in READ
        }
        ref = dict(zip(fit.READ, f["scores"], strict=True))
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    reduced = folded.Folded(reader)
    checks = folded.check(
        reader,
        reduced,
        rows[torch.linspace(0, len(rows) - 1, 64).long()],
        params["internal"],
    )
    assert checks.max() < 1e-8
    setup = perf_counter() - start
    scores = []
    times = []
    with torch.no_grad():
        for k in (*READ, "original"):
            start = perf_counter()
            mode = "internal" if k == "original" else k
            net = (
                reduced if k in ("internal", "relationOff", "experienceOff") else reader
            )
            result = torch.cat(
                [fit.read(net, b, params[mode], mode) for b in rows.split(256)]
            )
            times.append(perf_counter() - start)
            print(k, times[-1], flush=True)
            assert result.isfinite().all()
            if k == "original":
                error = folded.maxima(result, torch.from_numpy(scores[0]))
                assert error < 1e-8
                break
            if k in ("relationOff", "experienceOff"):
                assert result.abs().max() < 1e-9
                result.zero_()
            v = result.numpy()
            np.testing.assert_allclose(v[index[:, :, FIRST]], ref[k], rtol=0, atol=1e-8)
            scores.append(v)
        assert before.shape[0] == 6 and torch.equal(before, reader.base.net.ordinary())
    model.save(
        PATH,
        {
            "names": np.array(READ),
            "source": np.array(folded.SOURCE),
            "rows": u,
            "index": index,
            "scores": np.stack(scores),
            "setup": np.array(setup),
            "seconds": np.array(times),
            "checks": checks,
            "ordinary": np.array([6, 0]),
            "error": np.array(error),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
