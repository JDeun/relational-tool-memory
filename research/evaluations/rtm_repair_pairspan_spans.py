"""R7313/R7314. Pool visible inputs and outputs in the unchanged prompts."""

import re

import numpy as np


def _literal(tok, text):
    line = "\n" + text
    match = re.fullmatch(r"\n`([^`]+)` -> `([^`]+)`:", line)
    if not match:
        raise ValueError("Malformed input/output literal")
    encoded = tok(line, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    offsets = np.asarray(encoded.offset_mapping)
    if (
        not len(ids)
        or offsets.shape != (len(ids), 2)
        or offsets.dtype.kind not in "iu"
        or (offsets[:, 0] < 0).any()
        or (offsets[:, 0] > offsets[:, 1]).any()
        or (offsets[:, 1] > len(line)).any()
    ):
        raise ValueError("Invalid token offsets")

    # Tokenizers can split a single character into several byte tokens.
    # Count each token's overlap, including repeated offsets, then normalize.
    chars = np.arange(len(line))
    covered = (offsets[:, :1] <= chars) & (chars < offsets[:, 1:])
    weights = np.empty((2, len(ids)), dtype=np.float64)
    for i in range(2):
        start, end = match.span(i + 1)
        overlap = covered[:, start:end]
        if not overlap.any(axis=0).all():
            raise ValueError("Incomplete character coverage")
        weights[i] = overlap.sum(axis=1) / overlap.sum()
    if (weights > 0).all(axis=0).any():
        raise ValueError("A token crosses both values")
    return ids, weights


def spans(tok, data, prompts, pos):
    """Return [display, example or query, input or output, token] weights."""
    order = np.asarray(data["order"])
    pos = np.asarray(pos)
    if (
        len(prompts) != 256
        or len(data["history"]) != 64
        or len(data["query"]) != 128
        or order.shape != (128, 4)
        or order.dtype.kind not in "iu"
        or (order < 0).any()
        or (order >= 64).any()
        or pos.shape != (256, 5)
        or pos.dtype.kind not in "iu"
        or not np.array_equal(pos[::2], pos[1::2])
    ):
        raise ValueError("Invalid prompt layout")
    history = [_literal(tok, x) for x in data["history"]]
    query = [_literal(tok, x) for x in data["query"]]
    mask = np.zeros((256, 5, 2, max(map(len, prompts))), dtype=np.float64)
    marker = None
    for row, prompt in enumerate(prompts):
        n = row // 2
        lines = [history[j] for j in order[n]] + [query[n]]
        previous = -1
        for j, (ids, weights) in enumerate(lines):
            end = int(pos[row, j])
            start = end - len(ids)
            if (
                start <= previous
                or end >= len(prompt)
                or not np.array_equal(prompt[start:end], ids)
            ):
                raise ValueError("Literal tokens do not match prompt")
            if marker is None:
                marker = prompt[end]
            if prompt[end] != marker:
                raise ValueError("Inconsistent neutral marker")
            mask[row, j, :, start:end] = weights
            previous = end
    return mask
