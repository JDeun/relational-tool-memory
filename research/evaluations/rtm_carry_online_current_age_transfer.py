"""R2232–2233. Read time-aligned 0.8B writes on the frozen 2B checkpoint."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_postcheck_large as prior
import torch

model = prior.model
size = prior.size
LOCK = "c3e6b25ff89e7b0059aa0c2e6ce7c72a6d889675c2858f6c0b7630fc844c01f3"
NAMES = prior.NAMES


def inputs(x, use):
    i, j, t = np.nonzero(use)
    first = use.argmax(-1)[i, j]
    assert (first <= t).all()
    c = x[i, j, t]
    b = x[i, j, first]
    b[:, 1, 6] = c[:, 1, 6]
    np.testing.assert_array_equal(b[:, 0], c[:, 0])
    rows = np.stack((c, b), axis=1).reshape(-1, 2, 8)
    unique, idx = np.unique(rows, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    np.testing.assert_array_equal(unique[idx], rows)
    return rows, unique, idx


def main(path):
    source = prior.old.PATH.with_name("rtm-autoresearch-2192-postcheck.npz")
    weight = prior.old.PATH.with_name("rtm-autoresearch-2214-age-weights.npz")
    assert model.sha(source) == prior.INPUT and model.sha(weight) == LOCK
    with np.load(weight) as g, np.load(source) as f:
        assert str(g["source"]) == prior.INPUT
        np.testing.assert_array_equal(g["ids"], model.net.base.IDS)
        assert str(g["prompt"]) == model.net.base.PROMPT
        a = torch.from_numpy(g["internal"])
        rows, u, idx = inputs(f["test_x"], f["test_use"])
    assert len(rows) == 63028 and len(u) == 19901
    with (
        patch.object(size.cp, "FILES", size.FILES),
        patch.object(size.qwen, "Frozen", size.Larger),
    ):
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    probe = np.linspace(0, len(rows) - 1, 64, dtype=int)
    v = torch.from_numpy(rows[probe])
    checks = model.audit(reader, v[:16], a)
    values = []
    seconds = []
    errors = []
    with torch.no_grad():
        for name in NAMES:
            start = perf_counter()
            raw = torch.cat(
                [model.read(reader, b, a, name) for b in torch.from_numpy(u).split(256)]
            ).numpy()
            seconds.append(perf_counter() - start)
            delta = abs(model.read(reader, v, a, name).numpy() - raw[idx[probe]]).max()
            assert delta < 1e-10
            errors.append(delta)
            values.append(raw)
            print(name, seconds[-1], delta, flush=True)
    result = np.stack(values)
    assert np.isfinite(result).all() and abs(result[1]).max() < 1e-10
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "source": np.array(prior.INPUT),
        "weights": np.array(LOCK),
        "names": np.array(NAMES),
        "checks": checks,
        "repeat": np.array(errors),
        "raw": result,
        "idx": idx,
        "seconds": np.array(seconds),
        "revision": np.array(size.REVISION),
        "scale": np.array(reader.scale[False]),
        "ordinary": np.array([6, 0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(Path(sys.argv[2]), main(Path(sys.argv[1])))
