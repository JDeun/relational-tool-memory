"""R8314. Compare permission gates with independently resampled nouns and verbs."""

import numpy as np


def _cells(noun, verb):
    for ids in (noun, verb):
        if (
            ids.shape != (128,)
            or ids.dtype.kind not in "iu"
            or not np.isin(ids, np.arange(8)).all()
        ):
            raise ValueError("Expected noun and verb indices from zero through seven")
    cells = 8 * noun.astype(int) + verb.astype(int)
    if not (np.bincount(cells, minlength=64) == 2).all():
        raise ValueError("Each noun-verb cell must have two requests")
    return cells


def _gaps(totals):
    # Pool the full crossed sample before selecting the strongest text control.
    references = np.stack(
        (totals[..., 1], totals[..., 2], totals[..., 3:].max(axis=-1)), axis=-1
    )
    return (totals[..., :1] - references) / 256


def metrics(allow, noun, verb, top, kl):
    """Score one backbone, retaining both languages and orders inside each cell."""
    allow, noun, verb, top, kl = map(np.asarray, (allow, noun, verb, top, kl))
    if allow.shape != (128, 2, 2, 6) or allow.dtype.kind != "b":
        raise ValueError("Expected binary permission decisions for six gates")
    if top.shape != (128, 2, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError("Expected paired nonnegative token IDs on revoked inputs")
    if (
        kl.shape != (128, 2)
        or kl.dtype.kind != "f"
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Expected finite nonnegative KL divergences")
    cells = _cells(noun, verb)
    permit = allow[:, :, 1]
    deny = ~allow[:, :, 0]
    pair = permit & deny
    counts = np.stack(
        (
            permit.sum((0, 1)),
            deny.sum((0, 1)),
            pair.sum((0, 1)),
            pair.all(axis=1).sum(axis=0),
        ),
        axis=1,
    ).astype(np.int64)
    changes = np.count_nonzero(top[..., 0] != top[..., 1])
    mean_kl = kl.mean(dtype=np.float64)
    transfer = (
        (counts[0, :3] >= [244, 244, 231]).all() & (changes <= 2) & (mean_kl <= 0.01)
    )

    grouped = np.zeros((64, 6), np.int64)
    np.add.at(grouped, cells, pair.sum(axis=1))
    draws = np.random.default_rng(831404).integers(8, size=(4096, 2, 8))
    frequency = (draws[..., None] == np.arange(8)).sum(axis=2)
    # The multiplicity of a cell is the product of the two marginal counts.
    weights = frequency[:, 0, :, None] * frequency[:, 1, None, :]
    gains = _gaps(weights.reshape(4096, 64) @ grouped)
    interval = np.quantile(gains, (0.025, 0.975), axis=0).T
    delta = _gaps(counts[:, 2])
    passed = (delta >= 0.02) & (interval[:, 0] > 0)
    return {
        "counts": counts,
        "changes": np.asarray(changes),
        "meanKL": np.asarray(mean_kl),
        "transfer": np.asarray(transfer),
        "noRead": np.asarray(counts[0, 1] == 256),
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(passed[:2].all()),
        "better": np.asarray(passed[2]),
    }
