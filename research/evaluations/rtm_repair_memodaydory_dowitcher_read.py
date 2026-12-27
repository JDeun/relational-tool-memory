"""DOWITCHER direct controls. Every landmark bank belongs to one fit."""

from itertools import combinations

import numpy as np
import torch
from rtm_repair_memodaydory_dovekie_capture import spans
from rtm_repair_memodaydory_eider_read import _scale, _solve, _unit


def lexical3(prompts):
    """Sparse word counts through length three. Zero denotes padding."""
    vocab = {}

    def encode(text):
        words = text.split()
        if not words:
            raise ValueError("Empty text field")
        return [
            vocab.setdefault(tuple(words[i : i + n]), len(vocab) + 1)
            for n in (1, 2, 3)
            for i in range(len(words) - n + 1)
        ]

    rows = [[encode(text[a:b]) for a, b in spans(text)] for text in prompts]
    width = max(len(ids) for row in rows for ids in row)
    output = np.zeros((len(rows), 3, width), dtype=np.int32)
    for i, row in enumerate(rows):
        for j, ids in enumerate(row):
            output[i, j, : len(ids)] = ids
    return output


def _check(emb, masks):
    if (
        emb.ndim != 3
        or masks.shape != (len(emb), 3, emb.shape[1])
        or masks.dtype != torch.bool
        or not emb.is_floating_point()
        or not masks.any(-1).all()
        or (masks.sum(1) > 1).any()
    ):
        raise ValueError("Expected three nonempty, disjoint field masks")


def _mean(x, mask):
    weights = mask.to(x.dtype)
    return torch.bmm(weights / weights.sum(-1, keepdim=True).clamp_min(1), x)


def triples(emb, masks):
    """Mean coordinate product per contiguous triple. Short fields give zero."""
    _check(emb, masks)
    valid = masks[:, :, :-2] & masks[:, :, 1:-1] & masks[:, :, 2:]
    return _mean(emb[:, :-2] * emb[:, 1:-1] * emb[:, 2:], valid)


def bins(emb, masks):
    """Three equal relative intervals per field, assigned by token midpoint."""
    _check(emb, masks)
    rank = masks.cumsum(-1)
    index = (3 * (2 * rank - 1)) // (2 * masks.sum(-1, keepdim=True))
    return torch.cat([_mean(emb, masks & (index == k)) for k in range(3)], -1)


def _anchors(keep):
    """Include both ends of the retained training rows, round down."""
    n = min(32, len(keep))
    return keep[torch.arange(n) * (len(keep) - 1) // max(1, n - 1)]


def _kernel(projected, basis):
    return ((1 + projected @ basis.T) / 2).square()


@torch.no_grad()
def landmark_estimate(key, x, y, ids, quad, arrays, copies=1):
    """EIDER API for concatenated bin means. Only the quadratic arm is used."""
    n = len(ids)
    if (
        not quad
        or x.ndim != 2
        or not x.size(-1)
        or x.size(-1) % 3
        or y.ndim not in (1, 2)
        or len(y) != n
        or ids.ndim != 1
        or not 0 < n < len(x)
        or copies not in (1, 2)
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected three bins, aligned labels and quadratic readout")
    tools, owner = torch.unique(ids, sorted=True, return_inverse=True)
    if len(tools) < 3:
        raise ValueError("At least three tools required")
    y = y.double()
    target = 2 * y - 1
    train = _unit(x[:n].reshape(n, 3, -1))
    # No global centering or fitting. Only dot products to the surviving
    # anchor columns will ever participate in the corresponding fit.
    sims = torch.bmm(train.transpose(0, 1), train.permute(1, 2, 0))

    def fit(keep):
        anchors = _anchors(keep)
        z = _unit(sims[:, :, anchors].transpose(0, 1).reshape(n, -1))
        basis = z[keep]
        gram = _kernel(basis, basis)
        gram.diagonal().add_(0.001 * copies)
        return z, anchors, basis, _solve(gram, target[keep])

    def predict(excluded):
        z, _, basis, head = fit((~excluded).nonzero(as_tuple=True)[0])
        return _kernel(z[excluded], basis) @ head

    outer = torch.empty_like(y)
    inner = y.new_zeros((len(tools), *y.shape))
    masks = [owner == i for i in range(len(tools))]
    for mask in masks:
        outer[mask] = predict(mask)
    for i, j in combinations(range(len(tools)), 2):
        both = masks[i] | masks[j]
        logits = predict(both)
        inner[i, masks[j]] = logits[masks[j][both]]
        inner[j, masks[i]] = logits[masks[i][both]]

    held = torch.empty_like(y)
    scales = []
    for i, mask in enumerate(masks):
        slope, _ = _scale(inner[i, ~mask], y[~mask])
        scales.append(slope)
        held[mask] = torch.sigmoid(slope * outer[mask])
    slope, loss = _scale(outer, y)
    _, indices, basis, head = fit(torch.arange(n))
    bank = train[indices].permute(1, 2, 0).contiguous()

    def apply(rows):
        query = _unit(rows.reshape(len(rows), 3, -1))
        sim = torch.bmm(query.transpose(0, 1), bank)
        z = _unit(sim.transpose(0, 1).reshape(len(rows), -1))
        return torch.sigmoid(slope * (_kernel(z, basis) @ head))

    test = apply(x[n:])
    for name, values in (
        ("anchors", bank),
        ("basis", basis),
        ("w", head),
        ("scale", torch.tensor([slope])),
        ("loss", loss),
        ("oof", held),
        ("outerTools", tools),
        ("outerScale", torch.tensor(scales)),
        ("estimate", test),
    ):
        if not values.isfinite().all():
            raise ArithmeticError("Non-finite readout")
        arrays[name + "_" + key] = values.numpy()
    return test, held, apply
