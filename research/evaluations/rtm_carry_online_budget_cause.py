"""R3361–3367. Replace three deterministic summaries with request-time cause masses."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_order_score as score
import torch

fit = score.fit
data = score.data
train = score.train
SEEDS = train.SEEDS
FILES = ("3361-cause-first", "3362-cause-refresh")


def output(seed, folder=data.root):
    return folder / f"rtm-autoresearch-{3363 + SEEDS.index(seed)}-cause.npz"


def paths(folder):
    return [folder / f"rtm-autoresearch-{k}.npz" for k in FILES]


def masses():
    assert data.sha(fit.base.base.PATH) == fit.base.INPUT
    assert data.sha(data.fit.seal.frozen.PATH) == fit.request.SOURCES[-1]
    with np.load(fit.base.base.PATH) as old, np.load(data.fit.seal.frozen.PATH) as new:
        assert tuple(old["runs"]) == data.RUNS[:-1]
        x = np.concatenate([old["x"][old["index"][..., -1]], new["rows"][None]])
    assert x.shape == (7, 2, 256, 9, 2, 8)
    cause = x[..., 1, 5:]
    assert cause.min() >= -1e-12 and cause.max() <= 1 + 1e-12
    np.testing.assert_allclose(cause.sum(-1) + x[..., 0, 6], 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(cause[:, 0], cause[:, 1])
    return cause


def prepare():
    d, old = fit.inputs()
    # Build the later second write before replacing features. It needs
    # the original request mean, formerly stored at index six.
    later, idx, pos = train.trial.update.update(d, old)
    original = later[idx].reshape(-1, 2, 8)
    cause = masses()
    rows = old.copy()
    rows[..., 0, 4:7] = cause
    e, q0, q1 = np.moveaxis(rows[..., 0, 1:4], -1, 0)
    original_summary = np.stack(
        [q1 - q0, np.sqrt(e * (1 - e) * (q1 - q0) ** 2), q0 + e * (q1 - q0)], -1
    )
    np.testing.assert_allclose(original_summary, old[..., 0, 4:7], atol=1e-14, rtol=0)
    i, t, h, p = pos
    new = original.copy()
    new[:, 0, :] = rows[i + 5, t, h, p, 0]
    np.testing.assert_array_equal(new[:, 1], original[:, 1])
    np.testing.assert_array_equal(rows[..., 1, :], old[..., 1, :])
    first, index = np.unique(rows[5:].reshape(-1, 16), axis=0, return_inverse=True)
    second, back = np.unique(new.reshape(-1, 16), axis=0, return_inverse=True)
    inputs = [
        {
            "unique": first,
            "index": index.reshape(2, 2, 256, 9),
            "cause": cause,
            "source": np.array(fit.prev.LOCK),
        },
        {
            "unique": second,
            "index": back.ravel(),
            "positions": pos,
            "source": np.array(fit.prev.LOCK),
        },
    ]
    return d, rows, inputs


def run(model, folder):
    d, rows, docs = prepare()
    first, second = paths(folder)
    for name, doc in zip((first, second), docs, strict=True):
        fit.model.save(name, doc)
    tests = tuple(torch.from_numpy(f["unique"].reshape(-1, 2, 8)) for f in docs)
    batch = fit.training(d, rows)
    reader = fit.model.net.Reader(model)
    ordinary = reader.base.net.ordinary()
    assert ordinary.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    # Reuse the exact optimizer and write the hashes of the new inputs.
    with (
        patch.object(fit, "PATH", first),
        patch.object(train.trial.update, "PATH", second),
    ):
        for seed in SEEDS:
            dest = output(seed, folder)
            if dest.exists():
                with np.load(dest) as z:
                    assert tuple(z["inputs"]) == (data.sha(first), data.sha(second))
                    assert int(z["seed"]) == seed and dest.with_suffix(".json").exists()
                continue
            print("start", seed, flush=True)
            train.train(seed, reader, ordinary, batch, tests, dest)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else data.root)
