"""R1777. Keep the current belief unchanged and rescale each intervention vector."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_consecutive_norm as study
import torch

reader, fit, old = study.reader, study.fit, study.old
FLOOR = 0.05
PATH = reader.root / "rtm-autoresearch-1777-normalized.npz"
TIMES = reader.root / "rtm-autoresearch-1777-times.json"


def normalize(x):
    v = x[..., 8:].reshape(*x.shape[:-1], 2, 8)
    scaled = v / v.norm(dim=-1, keepdim=True).clamp_min(FLOOR)
    return torch.cat([x[..., :8], scaled.flatten(-2)], -1)


def inputs():
    train, held, x, rows = old.inputs()
    a, b = normalize(x), normalize(rows)
    for raw, new in ((x, a), (rows, b)):
        assert torch.equal(new[..., :8], raw[..., :8])
        assert torch.equal(raw == 0, new == 0)
        for u, v in zip(study.lengths(raw), study.lengths(new), strict=True):
            np.testing.assert_allclose(v, np.minimum(1, u / FLOOR), atol=1e-12, rtol=0)
    return train, held, a, b


def prepare(path):
    assert reader.sha(old.PATH) == study.LOCK
    doc, times = fit.prepare(path, load_inputs=inputs)
    _, held = reader.inputs()
    before = held[1] < 1
    off = held[3][:2, before]
    chosen = doc["prob"][:, :, before]
    np.testing.assert_allclose(
        chosen, np.broadcast_to(off, chosen.shape), atol=1e-10, rtol=0
    )
    with np.load(old.PATH, allow_pickle=False) as f:
        for k in (
            "names",
            "policy",
            "trainMask",
            "heldMask",
            "ids",
            "order",
            "ordinary",
        ):
            np.testing.assert_array_equal(f[k], doc[k])
    doc.update(
        training=np.array(fit.early.seal.hist.TRAIN),
        held=np.array(old.data.HELD),
        contrasts=np.array(old.LOCK),
        floor=np.array(FLOOR),
        previous=np.array(study.LOCK),
    )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1777)
