"""Locate paired report content in the exact three-piece Dory prompt encoding."""

from numbers import Integral

import numpy as np
import torch


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _ids(encoded):
    ids = list(encoded.ids)
    if not ids or any(not _integer(i) or i < 0 for i in ids):
        raise ValueError("Expected a nonempty sequence of token IDs")
    return ids


def _report(tokenizer, header, report, base):
    source = header + report
    boundary = len(header)
    encoded = tokenizer.encode(source, add_special_tokens=False)
    ids = _ids(encoded)
    offsets = encoded.offsets
    if len(offsets) != len(ids):
        raise ValueError("Every report token needs its own character offsets")
    first = None
    previous = covered = 0
    for i, (start, stop) in enumerate(offsets):
        # Multiple byte pieces may point to the same Unicode character.
        # Trimmed whitespace is allowed between covered runs.
        if (
            not _integer(start)
            or not _integer(stop)
            or not previous <= start < stop <= len(source)
            or stop < covered
            or source[covered:start].strip()
        ):
            raise ValueError("Invalid or incomplete report character offsets")
        if stop > boundary:
            if source[start:boundary].strip():
                raise ValueError("A token mixes header characters and report content")
            if first is None:
                first = base + i
        previous, covered = start, stop
    if first is None or source[covered:].strip():
        raise ValueError("Report content is missing from the encoding")
    return ids, (first, base + len(ids) - 1)


def locate(tokenizer, text, tokens, marks):
    """Return inclusive [selected, other] spans for each flattened adjacent A/B pair."""
    if (
        not isinstance(text, np.ndarray)
        or text.dtype.kind != "U"
        or text.ndim != 2
        or text.shape[1] != 3
        or not len(text)
        or any(not s.strip() for s in text.flat)
    ):
        raise ValueError("Expected nonempty Unicode question and two reports per row")
    n = 2 * len(text)
    for x in (tokens, marks):
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.dtype != torch.long
            or x.layout != torch.strided
            or x.ndim != 2
            or len(x) != n
        ):
            raise ValueError("Expected flattened paired int64 CPU tensors")
    if marks.shape[1] != 3 or tokens.shape[1] == 0:
        raise ValueError("Expected tokens and three marks per prompt")

    spans = []
    for question, left, right in text:
        a, span_a = _report(tokenizer, "Answer Yes or No.\nRecord A: ", left, 1)
        b, span_b = _report(tokenizer, "\nRecord B: ", right, 1 + len(a))
        for letter, selected, other in (("A", span_a, span_b), ("B", span_b, span_a)):
            tail = f"\nUse only record {letter}.\nQuestion: {question}\nAnswer:"
            suffix = _ids(tokenizer.encode(tail, add_special_tokens=False))
            expected = [1, *a, *b, *suffix]
            row = len(spans)
            end = len(expected)
            actual = tokens[row].tolist()
            if actual[:end] != expected or any(actual[end:]):
                raise ValueError("Prompt token IDs or right padding differ")
            if marks[row].tolist() != [end - 1, selected[1], other[1]]:
                raise ValueError("Prompt end or ordered report marks differ")
            spans.append((selected, other))
    return torch.tensor(spans, dtype=torch.long, device="cpu")
