"""Factor diagnostics and release notes into writes, with matched readout controls."""

import numpy as np
from rtm_context_policy import unit

ARMS = (
    "rtm",
    "noWrite",
    "both",
    "episode",
    "relation",
    "separate",
    "permuted",
    "product",
    "concat",
    "interaction",
)
PERM = 583810


def writes(x, records, ids, dev_notes):
    x, records = np.asarray(x, dtype=float), np.asarray(records, dtype=float)
    if (
        x.ndim != 2
        or records.ndim != 2
        or x.shape[1] != records.shape[1]
        or ids.shape != (len(x), 3)
        or ids.dtype.kind not in "iu"
        or dev_notes.dtype.kind not in "iu"
        or not len(dev_notes)
        or min(ids.min(), dev_notes.min()) < 0
        or max(ids.max(), dev_notes.max()) >= len(records)
        or not np.isfinite(x).all()
        or not np.isfinite(records).all()
    ):
        raise ValueError("Invalid indices or record values")
    q, a, b = ids.T
    e = records[q] - records[dev_notes].mean(0)
    r = records[a] - records[b]
    scale = 0.1 * np.linalg.norm(x, axis=-1, keepdims=True)
    return scale * unit(e), scale * unit(r)


def inputs(x, e, r):
    x = np.asarray(x, dtype=float)
    perm = np.random.default_rng(PERM).permutation(x.shape[-1])
    z = np.stack((x, x + e + r, x + e, x + r))
    return np.concatenate((z, z[..., perm]), axis=0)


def features(h, e, r):
    z, both, ep, rel, p0, pb, pe, pr = np.asarray(h, dtype=float)
    baseline = unit(z)

    def joined(v):
        return np.concatenate((baseline, unit(v)), axis=-1)

    interaction = (both - ep) - (rel - z)
    return (
        joined(interaction),
        baseline,
        joined(both - z),
        joined(ep - z),
        joined(rel - z),
        joined((ep - z) + (rel - z)),
        joined((pb - pe) - (pr - p0)),
        joined(e * r),
        joined(np.concatenate((e, r), axis=-1)),
        unit(interaction),
    )
