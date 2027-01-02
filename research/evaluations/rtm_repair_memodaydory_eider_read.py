"""EIDER. Position and lexical controls with nested tool-level calibration.

The two readings of a source-conditioned example share a tool exclusion
and split its weight. Outer predictions are calibrated using only the
remaining tools. One solve per unordered pair serves both inner folds.
"""

from itertools import combinations, pairwise

import numpy as np
import torch
from rtm_repair_memodaydory_dovekie_capture import spans

SLOPES = (1, 2, 4, 8, 16)


def position(emb, masks):
    """Return field means with one-based positions restarted at each field."""
    if (
        emb.ndim != 3
        or masks.shape != (len(emb), 3, emb.shape[1])
        or masks.dtype != torch.bool
        or not emb.is_floating_point()
        or not masks.any(-1).all()
        or (masks.sum(1) > 1).any()
    ):
        raise ValueError("Expected three nonempty, disjoint field masks")
    w = (masks.cumsum(-1) * masks).to(emb.dtype)
    return torch.bmm(w / w.sum(-1, keepdim=True), emb)


def lexical(prompts):
    """One pass over train then validation, with IDs by first occurrence.

    Return nonzero unigram and directed bigram IDs in A, B, finish order.
    Repeated IDs represent counts. A zero is padding. The context and
    field markers are excluded. No term crosses a field boundary.
    Replaying the same text in the same order reconstructs the vocabulary.
    """
    vocab = {}

    def encode(text):
        words = text.split()
        if not words:
            raise ValueError("Empty text field")
        terms = [(word,) for word in words]
        terms.extend(pairwise(words))
        return [vocab.setdefault(term, len(vocab) + 1) for term in terms]

    rows = [[encode(text[a:b]) for a, b in spans(text)] for text in prompts]
    width = max(len(ids) for row in rows for ids in row)
    result = np.zeros((len(rows), 3, width), dtype=np.int32)
    for i, row in enumerate(rows):
        for j, ids in enumerate(row):
            result[i, j, : len(ids)] = ids
    return result


def _counts(x, keys):
    """Project word counts onto training IDs, keeping the full query norm.

    The last coordinate is the norm of the out-of-vocabulary counts. It
    vanishes on training rows, so novel terms never contribute overlap.
    Only query-to-training dot products are used, never query-to-query.
    """
    if x.dtype not in (torch.int32, torch.int64) or (x < 0).any():
        raise ValueError("Expected nonnegative integer IDs")
    width = x.size(-1)
    rows = x.reshape(-1, width).contiguous()
    output = torch.zeros((len(rows), len(keys) + 1), dtype=torch.float64)
    indices = torch.searchsorted(keys, rows)
    matched = (indices < len(keys)) & (keys[indices.clamp_max(len(keys) - 1)] == rows)
    output.scatter_add_(1, indices, matched.double())
    # Count each pair of equal unknown terms, including repeated occurrences.
    unknown = (rows != 0) & ~matched
    if unknown.any():
        same = rows[:, :, None] == rows[:, None, :]
        output[:, -1] = (same & unknown[:, :, None]).sum((1, 2)).double().sqrt()
    if not (rows != 0).any(-1).all():
        raise ValueError("Empty lexical histogram")
    return output.reshape(*x.shape[:-1], -1)


def _unit(x):
    x = x.double()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _solve(gram, target):
    factor = torch.linalg.cholesky(gram)
    weights = torch.cholesky_solve(target.reshape(len(target), -1), factor)
    return weights.reshape_as(target)


def _scale(logits, y):
    losses = torch.stack(
        [((torch.sigmoid(s * logits) - y) ** 2).mean() for s in SLOPES]
    )
    return SLOPES[int(losses.argmin())], losses


def _nested(gram, y, ids):
    """Input gram already includes the diagonal regularizer."""
    tools, owner = torch.unique(ids, sorted=True, return_inverse=True)
    if len(tools) < 3:
        raise ValueError("At least three tools required")
    target = 2 * y - 1
    outer = torch.empty_like(y)
    inner = y.new_zeros((len(tools), *y.shape))
    ix = [(owner == i).nonzero(as_tuple=True)[0] for i in range(len(tools))]

    def omit(mask):
        keep = (~mask).nonzero(as_tuple=True)[0]
        fit = _solve(gram[keep[:, None], keep], target[keep])
        return lambda rows: gram[rows[:, None], keep] @ fit

    for i, rows in enumerate(ix):
        outer[rows] = omit(owner == i)(rows)
    for i, j in combinations(range(len(tools)), 2):
        read = omit((owner == i) | (owner == j))
        inner[i, ix[j]] = read(ix[j])
        inner[j, ix[i]] = read(ix[i])

    held = torch.empty_like(y)
    scales = []
    for i, rows in enumerate(ix):
        other = owner != i
        slope, _ = _scale(inner[i, other], y[other])
        scales.append(slope)
        held[rows] = torch.sigmoid(slope * outer[rows])
    # The final scale is calibrated on training-only outer logits.
    slope, loss = _scale(outer, y)
    return held, tools, torch.tensor(scales), slope, loss


@torch.no_grad()
def _estimate(key, x, y, ids, quad, arrays, copies, words):
    n = len(ids)
    if (
        x.ndim != 2
        or y.ndim not in (1, 2)
        or len(y) != n
        or ids.ndim != 1
        or not 0 < n < len(x)
        or copies not in (1, 2)
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected aligned training labels, tools and held-out rows")
    y = y.double()
    if words:
        keys = torch.unique(x[:n][x[:n] > 0], sorted=True)
        if not len(keys):
            raise ValueError("Missing training vocabulary")

        def encode(rows):
            return _unit(_counts(rows, keys))
    else:
        encode = _unit

    x0 = encode(x[:n])

    def kernel(z):
        sim = z @ x0.T
        return ((1 + sim) / 2).square() if quad else sim

    gram = kernel(x0)
    gram.diagonal().add_((0.001 if quad else 0.1) * copies)
    held, tools, scales, slope, loss = _nested(gram, y, ids)
    head = _solve(gram, 2 * y - 1)
    if quad:
        # Sparse IDs reconstruct the normalized lexical basis exactly.
        arrays["basis_" + key] = (x[:n] if words else x0).numpy()
    else:
        head = x0.T @ head
        if words:
            arrays["vocab_" + key] = keys.numpy()

    # A linear reader needs only its projected weights when applied again.
    project = kernel if quad else None

    def apply(rows):
        z = encode(rows)
        return torch.sigmoid(
            slope * ((project(z) if project is not None else z) @ head)
        )

    test = apply(x[n:])
    for name, values in (
        ("w", head),
        ("scale", torch.tensor([slope])),
        ("loss", loss),
        ("oof", held),
        ("outerTools", tools),
        ("outerScale", scales),
        ("estimate", test),
    ):
        if not values.isfinite().all():
            raise ArithmeticError("Non-finite readout")
        arrays[name + "_" + key] = values.numpy()
    return test, held, apply


def estimate(key, x, y, ids, quad, arrays, copies=1):
    """x contains train then validation. y and ids refer only to train."""
    return _estimate(key, x, y, ids, quad, arrays, copies, False)


def lexical_estimate(key, x, y, ids, quad, arrays, copies=1):
    """Apply the same nested estimator to sparse IDs from lexical()."""
    return _estimate(key, x, y, ids, quad, arrays, copies, True)
