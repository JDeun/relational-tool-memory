"""R2210–2211. Separate elapsed time from the other updated features."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_arrival_score as previous
import torch

trial = previous.trial
model = trial.model
PATH = trial.PATH.with_name("rtm-autoresearch-2211-elapsed.npz")
WEIGHT = "e50b2f9a4184e1cafbe4812fb78ae990616e20a2f7dc54116ace06e4cbf31c67"
NAMES = trial.FIT[:3]
MODES = ("full", "time", "update")


def time_only(pairs):
    b = pairs[:, 1].clone()
    b[:, 1, 6] = pairs[:, 0, 1, 6]
    return b


def decompose(raw, b, same):
    c, a = raw[..., 0], raw[..., 1]
    assert c.shape == a.shape == b.shape
    d = np.stack((c - a, b - a, c - b))
    np.testing.assert_allclose(d[0], d[1] + d[2], rtol=0, atol=1e-12)
    assert abs(d[..., same]).max() < 1e-10
    d[..., same] = 0
    return d


def rebuild(doc, raw, b):
    use = doc["test_use"]
    keep = doc["test_keep"]
    d = decompose(raw, b, doc["test_x"][use][:, 1, 6] == 0)
    s = np.zeros((*d.shape[:2], *keep.shape))
    s[:, :, use] = d
    return s, np.clip(keep + np.tanh(s) * (keep - doc["test_base"]), 0, 1)


@torch.no_grad()
def prepare(path, lock):
    assert model.sha(trial.WEIGHTS) == WEIGHT and model.sha(trial.PATH) == lock
    doc = trial.data.load(previous.controls.gate.scalar.LOCK)
    pairs = trial.pairs(doc["test_x"], doc["test_use"])
    b = time_only(pairs)
    # The frozen reader uses input gradients for initialization.
    with torch.enable_grad():
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    idx = torch.linspace(0, len(b) - 1, 32).long()
    values = []
    errors = []
    seconds = []
    with np.load(trial.PATH) as f, np.load(trial.WEIGHTS) as g:
        assert tuple(f["names"][:3]) == NAMES and str(f["weights"]) == WEIGHT
        raw = f["raw"][:3]
        for i, k in enumerate(NAMES):
            w = torch.from_numpy(g[k])
            ref = trial.data.fit.scores(reader, pairs[idx], k, w).numpy()
            errors.append(abs(ref - raw[i, idx.numpy()]).max())
            assert errors[-1] < 1e-10
            start = perf_counter()
            values.append(
                torch.cat(
                    [trial.data.fit.scores(reader, v, k, w) for v in b.split(256)]
                ).numpy()
            )
            seconds.append(perf_counter() - start)
            print(k, seconds[-1], errors[-1], flush=True)
        extra = np.stack(values)
        _, p = rebuild(doc, raw, extra)
        np.testing.assert_allclose(p[0], f["forecast"][:3], rtol=0, atol=1e-12)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "source": np.array(lock),
        "weights": np.array(WEIGHT),
        "names": np.array(NAMES),
        "modes": np.array(MODES),
        "ordinary": np.array([6, 0]),
        "checks": np.array(errors),
        "timeOnly": extra,
        "forecast": p,
        "seconds": np.array(seconds),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, prepare(Path(sys.argv[1]), sys.argv[2]))
