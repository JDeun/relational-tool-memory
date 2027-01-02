"""Reconstruct the two current-report write vectors without a model or labels."""

from itertools import permutations

import numpy as np


def endpoints(a, pre, z):
    """Return float64 [seed, row, original/reversed, report/triplet] coordinates.

    The reversal changes only the current report. The historical receipts,
    address comparisons, and attention weights are shared by both endpoints.
    """
    if pre not in ("two", "three"):
        raise ValueError("Expected a two- or three-path prefix")
    edges = 6 if pre == "two" else 9
    source, context, query, report, receipt, raw = (
        np.asarray(a[f"{pre}_{name}"])
        for name in ("source", "context", "query", "report", "receipt", "raw")
    )
    if raw.ndim != 1 or not len(raw):
        raise ValueError("Expected a vector of current reports")
    n = len(raw)
    if (
        any(x.shape != (n, edges) for x in (source, context, report, receipt))
        or query.shape != (n, 2)
        or any(x.dtype.kind not in "iu" for x in (source, context, query))
        or receipt.dtype.kind != "U"
        or any(
            x.dtype.kind not in "iuf" or not np.isin(x, (-1, 1)).all()
            for x in (report, raw)
        )
    ):
        raise ValueError("Invalid addresses, signed reports or historical receipts")
    weight = np.asarray(z["jointMem_weight"], dtype=np.float64)
    values = np.asarray(z["jointMem_values"], dtype=np.float64)
    if (
        weight.shape != (2, 12)
        or values.shape != (2, 16)
        or not np.isfinite(weight).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected finite parameters for two fitted seeds")

    # A successful first-field repair is recorded as the empty string.
    agrees = (report == 1) == (receipt == "")
    triples = np.array(list(permutations(range(edges), 3)))
    # Append the query to each ID array, referring to it as the final column.
    vertices = np.column_stack((np.full(len(triples), edges), triples))
    i, j = np.triu_indices(4, k=1)
    left, right = vertices[:, i], vertices[:, j]
    value = np.tanh(values)
    out = np.empty((2, n, 2, 2), dtype=np.float64)
    out[:, :, 0, 0] = raw
    out[:, :, 1, 0] = -out[:, :, 0, 0]
    for start in range(0, n, 256):
        sl = slice(start, start + 256)
        scores = np.zeros((2, len(raw[sl]), len(triples)), dtype=np.float64)
        for axis, ids in enumerate((source, context)):
            x = np.column_stack((ids[sl], query[sl, axis]))
            same = x[:, :, None] == x[:, None, :]
            scores += np.einsum(
                "bpc,sc->sbp", same[:, left, right], weight[:, 6 * axis : 6 * axis + 6]
            )
        scores -= scores.max(axis=2, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=2, keepdims=True)
        bins = agrees[sl][:, triples] @ np.array([1, 2, 4])
        bins += 8 * (raw[sl, None] > 0)
        for endpoint, codes in enumerate((bins, bins ^ 8)):
            out[:, sl, endpoint, 1] = np.einsum("sbp,sbp->sb", scores, value[:, codes])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite endpoint coordinates")
    return out
