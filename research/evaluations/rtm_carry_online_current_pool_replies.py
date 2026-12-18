"""R2593–2595. Two possible replies to the same verification, one observed response."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_refresh as source
import torch

fit = source.fit
model = source.model
folded = source.folded
centers = source.centers
READ = source.READ
PATH = source.PATH.with_name("rtm-autoresearch-2595-replies.npz")


def cases(x):
    e, r, delta = np.moveaxis(x[..., 1, 2:5], -1, 0)
    assert np.isin(r, (0, 1)).all() and 0 <= e.min() <= e.max() <= 1
    np.testing.assert_array_equal(r - e, delta)
    pair = np.repeat(x[..., None, :, :], 2, axis=-3)
    pair[..., 1, 3] = [0, 1]
    pair[..., 1, 4] = [0, 1] - e[..., None]
    observed = np.take_along_axis(pair, r.astype(int)[..., None, None, None], axis=-3)
    np.testing.assert_array_equal(observed[..., 0, :, :], x)
    return pair


def inputs():
    assert model.sha(fit.PATH) == folded.SOURCE
    assert model.sha(centers.PATH) == source.stable.fit.study.prior.CENTER
    assert model.sha(source.data.PATH) == source.stable.train.old.SOURCE
    with np.load(source.data.PATH) as f:
        actual = np.concatenate([f["x"], f["test_x"]])
    assert actual.shape == (512, 9, 4, 2, 8)
    return cases(actual), actual[..., 1, 3].astype(int)


def verify_scores(index, r, scores):
    actual = np.take_along_axis(index, r[..., None], axis=-1)[..., 0]
    gaps = []
    for path, sl in [(centers.PATH, slice(0, 128)), (fit.PATH, slice(128, None))]:
        with np.load(path) as f:
            for name, v in zip(f["names"], f["scores"], strict=True):
                if name in READ:
                    error = float(abs(scores[READ.index(name)][actual[sl]] - v).max())
                    assert error < 1e-8
                    gaps.append(error)
    return np.array(gaps)


def run(path):
    x, r = inputs()
    u, inv = np.unique(x.reshape(-1, 2, 8), axis=0, return_inverse=True)
    index = inv.ravel().reshape(x.shape[:-2])
    np.testing.assert_array_equal(u[index], x)
    print("unique", len(u), flush=True)
    rows = torch.from_numpy(u)
    with np.load(fit.PATH) as f:
        params = {
            k: torch.from_numpy(f[k if k in fit.FIT else "internal"]) for k in READ
        }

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
            "actualErrors": verify_scores(index, r, scores),
            "input": np.array(source.stable.train.old.SOURCE),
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
