"""Extract the selected report under a shared Record A header and question."""

from numbers import Integral

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def _shape(tokens, marks, spans):
    for array in (tokens, marks, spans):
        if (
            not isinstance(array, torch.Tensor)
            or array.dtype != torch.long
            or array.device.type != "cpu"
            or array.layout != torch.strided
        ):
            raise ValueError("Expected dense CPU int64 tensors")
    if tokens.ndim != 2 or min(tokens.shape) < 1 or len(tokens) % 2:
        raise ValueError("Expected adjacent A/B prompt pairs")
    n, width = tokens.shape
    if marks.shape != (n, 3) or spans.shape != (n, 2, 2):
        raise ValueError("Expected three marks and two inclusive spans per prompt")
    start, end = spans.unbind(-1)
    last = marks[:, 0]
    if (
        (start < 1).any()
        or (start > end).any()
        or (end >= last[:, None]).any()
        or (last >= width).any()
        or (end[::2, 0] >= start[::2, 1]).any()
        or not torch.equal(end, marks[:, 1:])
        or not torch.equal(spans[::2], spans[1::2].flip(1))
    ):
        raise ValueError("Invalid report order, spans or endpoints")
    if (tokens[:, 0] != 1).any() or (tokens < 0).any():
        raise ValueError("Invalid prompt start or token ID")
    if tokens[torch.arange(width, device="cpu") > last[:, None]].any():
        raise ValueError("Expected zero right padding")


def _choice(a, b):
    # A selection token may include the period on only one side. Align the
    # remaining question and answer suffix from the right in that case.
    n = min(len(a), len(b))
    diff = (a[:n] != b[:n]).nonzero()
    if not len(diff) or abs(len(a) - len(b)) > 1:
        raise ValueError("Expected a single source choice in the tail")
    common = n - int(diff[0, 0]) - 1
    if not common or not torch.equal(a[-common:], b[-common:]):
        raise ValueError("The question or answer suffix differs")


def select(tokens, marks, spans):
    """Keep only the selected content. Use the first row's header and tail twice."""
    _shape(tokens, marks, spans)
    rows, loc = [], []
    for i in range(0, len(tokens), 2):
        (a, _), (_, b) = spans[i].tolist()
        if not torch.equal(tokens[i, : b + 1], tokens[i + 1, : b + 1]):
            raise ValueError("A/B prompts must share the original reports")
        header = tokens[i, :a]
        tail = tokens[i, b + 1 : marks[i, 0] + 1]
        _choice(tail, tokens[i + 1, b + 1 : marks[i + 1, 0] + 1])
        for j in (i, i + 1):
            start, end = spans[j, 0].tolist()
            body = tokens[j, start : end + 1]
            rows.append(torch.cat((header, body, tail)))
            body_end = len(header) + len(body) - 1
            loc.append((len(rows[-1]) - 1, body_end, body_end))
    return pad_sequence(rows, batch_first=True), torch.tensor(
        loc, dtype=torch.long, device="cpu"
    )


def verify(tokenizer, text, tokens, marks, spans):
    """Before measurement compare every splice against independent tokenization."""
    ids, loc = select(tokens, marks, spans)
    if (
        not isinstance(text, np.ndarray)
        or text.dtype.kind != "U"
        or text.shape != (len(tokens) // 2, 3)
        or any(not s.strip() for s in text.flat)
    ):
        raise ValueError("Expected a question and two reports per pair")

    def encode(s):
        result = list(tokenizer.encode(s, add_special_tokens=False).ids)
        if not result or any(
            not isinstance(x, Integral) or isinstance(x, bool) or x < 0 for x in result
        ):
            raise ValueError("Invalid encoded token IDs")
        return result

    for pair, (question, left, right) in enumerate(text):
        tails = [
            encode(f"\nUse only record {letter}.\nQuestion: {question}\nAnswer:")
            for letter in "AB"
        ]
        for side, report in enumerate((left, right)):
            i = 2 * pair + side
            end = int(marks[i, 1:].max())
            if tokens[i, end + 1 : marks[i, 0] + 1].tolist() != tails[side]:
                raise ValueError("Unexpected original choice or prompt tail")
            prefix = [1, *encode("Answer Yes or No.\nRecord A: " + report)]
            expected = prefix + tails[0]
            body_end = len(prefix) - 1
            if (
                loc[i].tolist() != [len(expected) - 1, body_end, body_end]
                or ids[i, : len(expected)].tolist() != expected
                or ids[i, len(expected) :].any()
            ):
                raise ValueError("Single-report tokens or positions differ")
