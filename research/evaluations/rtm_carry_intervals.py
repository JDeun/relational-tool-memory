"""R1103. Filter observable histories into interval masses without target labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_fit as fit
import rtm_carry_state as state
import torch

b, root = state.b, state.root
PATH = root / "rtm-autoresearch-1103-intervals.npz"


def build(data, start, length):
    first, prior, _, obs, fault, same = data
    assert 0 <= start and start + length <= len(same)
    n, k = start + length, len(first)
    fixed, waiting = 0.75 * first, 0.25 * first
    active = np.zeros((2, n, k))
    temporary = np.zeros((n, k))
    finished = np.zeros((2, length, length, k))
    exit_rate = state.factors.age.hazard(state.factors.age.baseline(n)[1])
    spans = np.zeros((length, 2, length, length, 2))
    none = np.empty((length, 1, 2))
    for t in range(n):
        j = t - start
        normal = (fixed + waiting) @ obs[t] * same[t]
        pred = temporary[:t] @ obs[t]
        like = pred.sum(-1)
        live = active[:, :t]
        changed = live[0].sum(-1)[:, None] * pred * same[t]
        live *= like[None, :, None]
        broken = live[1] @ fault[t]
        normalizer = normal.sum() + changed.sum() + broken.sum()
        if j >= 0:
            stage = spans[j]
            stage[:, :, :j] = (finished[:, :, :j] @ obs[t]) * same[t]
            normalizer += stage.sum()
            current = np.stack((changed, broken))
            # Episodes that started before the block all touch its first position.
            stage[:, 0, j] = current[:, :start].sum(1)
            stage[:, 1 : j + 1, j] = current[:, start:]
            stage /= normalizer
            none[j, 0] = normal / normalizer
        obs_like = obs[t].sum(-1)
        factor = obs_like * same[t] / normalizer
        fixed *= factor
        waiting *= factor
        live[0] *= same[t] / normalizer
        live[1] *= fault[t].sum(-1) / normalizer
        end = exit_rate[:t][::-1]
        terminated = live * end[None, :, None]
        if j < 0:
            fixed += terminated.sum((0, 1))
        else:
            finished[:, :, :j] *= factor
            finished[:, 0, j] = terminated[:, :start].sum(1)
            finished[:, 1 : j + 1, j] = terminated[:, start:]
        live *= 1 - end[None, :, None]
        active[:, t] = waiting / 64
        waiting *= 31 / 32
        temp = temporary[:t]
        temp *= obs_like
        np.divide(temp, like[:, None], out=temp, where=like[:, None] > 0)
        temporary[t] = prior
    a, c = np.triu_indices(length)
    table = np.concatenate((none, spans[:, :, a, c, :].reshape(length, -1, 2)), axis=1)
    np.testing.assert_allclose(table.sum((1, 2)), 1, rtol=0, atol=1e-10)
    assert table.min() >= 0 and not np.any(
        table[:, 1:].reshape(length, 2, len(c), 2)
        * (c[None, None, :, None] > np.arange(length)[:, None, None, None])
    )
    return table


def prepare(folder):
    meta = json.loads(state.PATH.read_bytes())
    assert meta["inputs"] == state.aligned.INPUT
    indices, tables, traces = [], [], []
    rng = np.random.default_rng(110301)
    order = rng.permutation(128)
    for i, v in enumerate(state.factors.history.versions[:4]):
        data = state.factors.load(folder, v)
        assert state.factors.digest(data) == meta["versions"][str(v)]["factors"]
        for g, row in enumerate(zip(*data, strict=True)):
            j = (i + g) % 4 * 16
            indices.append((32 * i + g) * 64 + j + np.arange(16))
            tables.append(build(row, j, 16))
            scores = np.zeros((3, 64, 3))
            scores[1:, j : j + 16] = rng.normal(size=(2, 16, 3))
            observed = state.kernel(row, scores)[2][:, j : j + 16, :, 1].sum(-1)
            traces.append((scores[:, j : j + 16], observed))
    tables = np.stack(tables)
    idx = np.stack(indices)
    streams, actual = map(np.stack, zip(*traces, strict=True))
    pred = fit.intervals(
        torch.from_numpy(streams.reshape(-1, 16, 3)),
        torch.from_numpy(np.repeat(tables, 3, axis=0)),
    )
    error = float(abs(pred.numpy().reshape(128, 3, 16) - actual).max())
    assert error < 1e-10, error
    print("max error", error, flush=True)
    return {"table": tables[order], "indices": idx[order]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    data = prepare(args.folder)
    if not PATH.exists():
        with PATH.open("xb") as stream:
            np.savez_compressed(stream, **data)
    with np.load(PATH, allow_pickle=False) as previous:
        for key, v in data.items():
            np.testing.assert_array_equal(v, previous[key])
    print(b.decoder.sha256_file(PATH))
