"""R1780. Cross frozen weights with scaling of the previous and current evidence."""

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import rtm_trust_cause_norm_fit as norm
import torch

fit, reader = norm.fit, norm.reader
LOCKS = (
    norm.study.LOCK,
    "819d2d719570f69b89363f0b9435af75a5ada3ea0e27fbcd2de193c88fe1b327",
)
PATH = reader.root / "rtm-autoresearch-1780-cross.npz"
TIMES = reader.root / "rtm-autoresearch-1780-times.json"
KINDS = ("internal", "direct")


def select(raw, scaled, previous, current):
    return torch.cat(
        (
            raw[..., :8],
            (scaled if previous else raw)[..., 8:16],
            (scaled if current else raw)[..., 16:],
        ),
        -1,
    )


def verify(pred, off, before):
    assert pred.shape == (2, 2, 2, 2, 2, 256, 64)
    assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
    errors = []
    for i, path in enumerate((norm.old.PATH, norm.PATH)):
        assert reader.sha(path) == LOCKS[i]
        with np.load(path, allow_pickle=False) as f:
            ref = f["prob"][[fit.ARMS.index(k) for k in KINDS]]
            errors.append(abs(pred[:, i, i, i] - ref).max())
    errors.append(abs(pred[..., before] - off[:, before]).max())
    assert max(errors) <= 1e-10
    return np.asarray(errors)


def prepare(path):
    _, held, _, raw = norm.old.inputs()
    scaled = norm.normalize(raw)
    matrices = []
    policy = None
    for i, source in enumerate((norm.old.PATH, norm.PATH)):
        assert reader.sha(source) == LOCKS[i]
        with np.load(source, allow_pickle=False) as f:
            assert tuple(f["names"]) == fit.ARMS
            if i:
                np.testing.assert_array_equal(policy, f["heldMask"])
            policy = f["heldMask"]
            matrices.append(torch.from_numpy(f["matrix"]))
    model = fit.net.Reader(path)
    elapsed = {}
    pred = np.empty((2, 2, 2, 2, 2, 256, 64))
    with torch.no_grad():
        for kind, refit, previous, current in product(range(2), repeat=4):
            k = KINDS[kind]
            w = matrices[refit][fit.net.KINDS.index(k)]
            x = select(raw, scaled, previous, current)
            start = time.monotonic()
            values = torch.cat(
                [fit.forecast(model, b, w, k) for b in x.reshape(-1, 24).split(128)]
            )
            pred[kind, refit, previous, current] = (
                values[..., 1].sum(-1).reshape(2, 256, 64).numpy()
            )
            tag = f"{k}_{refit}{previous}{current}"
            elapsed[tag] = time.monotonic() - start
            print(tag, round(elapsed[tag], 2), flush=True)
    errors = verify(pred, held[3][:2], held[1] < 1)
    return {
        "prob": pred,
        "locks": np.array(LOCKS),
        "kinds": np.array(KINDS),
        "policy": policy,
        "errors": errors,
    }, elapsed


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1780)
