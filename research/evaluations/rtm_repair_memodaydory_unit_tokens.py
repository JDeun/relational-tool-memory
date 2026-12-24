"""Exact unit conversion in the question only, retaining both report encodings."""

import re
from fractions import Fraction
from numbers import Integral

import torch
from torch.nn.utils.rnn import pad_sequence

UNITS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
QUANTITY = re.compile(
    r"(?<![A-Za-z0-9_.+−-])([0-9]+(?:\.[0-9]+)?) (min|h|s|m)(?![A-Za-z])"
)


def normalize(question: str) -> str:
    """Replace one unsigned decimal measurement, without rounding or cascading."""
    if not isinstance(question, str):
        raise TypeError("Expected a string question")
    first = next((i for i, c in enumerate(question) if c.isdigit()), None)
    if first is None:
        return question
    found = QUANTITY.match(question, first)
    if found is None or any(c.isdigit() for c in question[found.end() :]):
        raise ValueError("Expected exactly one supported number and unit")
    amount, unit = found.groups()
    factor, target = UNITS[unit]
    converted = Fraction(amount) * factor
    if converted <= 0 or converted.denominator != 1:
        raise ValueError("Conversion must yield a positive integer")
    return (
        question[:first] + f"{converted.numerator} {target}" + question[found.end() :]
    )


def _check(tokens, marks):
    for x in (tokens, marks):
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.dtype != torch.long
            or x.layout != torch.strided
        ):
            raise ValueError("Expected dense CPU int64 tensors")
    if (
        tokens.ndim != 2
        or len(tokens) != 8
        or not tokens.size(1)
        or marks.shape != (8, 3)
    ):
        raise ValueError("Expected four A/B input pairs and three marks per row")
    last, selected, other = marks.unbind(1)
    if (
        (tokens[:, 0] != 1).any()
        or (tokens < 0).any()
        or (marks[:, 1:] < 1).any()
        or (selected[::2] >= other[::2]).any()
        or not torch.equal(marks[::2, 1:], marks[1::2, 1:].flip(1))
        or (marks[:, 1:] >= last[:, None]).any()
        or (last >= tokens.size(1)).any()
    ):
        raise ValueError("Invalid report order, token IDs or position bounds")
    position = torch.arange(tokens.size(1), device="cpu")
    if tokens[position > last[:, None]].any():
        raise ValueError("Expected zero right padding")
    if ((tokens[::2] != tokens[1::2]) & (position <= other[::2, None])).any():
        raise ValueError("The two source choices must share both reports")


def retokenize(tokenizer, questions, tokens, marks):
    """Encode only the suffix of each already verified two-report prompt."""
    if (
        not isinstance(questions, tuple)
        or len(questions) != 4
        or any(not isinstance(q, str) or not q.strip() for q in questions)
        or not callable(getattr(tokenizer, "encode", None))
    ):
        raise ValueError("Expected a tokenizer and four question strings")
    _check(tokens, marks)
    normalized = tuple(map(normalize, questions))
    rows = []
    updated = marks.clone()
    for i, question in enumerate(normalized):
        stop = int(marks[2 * i, 2]) + 1
        for side, letter in enumerate("AB"):
            j = 2 * i + side
            tail = f"\nUse only record {letter}.\nQuestion: {question}\nAnswer:"
            encoded = tokenizer.encode(tail, add_special_tokens=False)
            try:
                ids = list(encoded.ids)
            except (AttributeError, TypeError) as exc:
                raise ValueError("Missing encoded token IDs") from exc
            if not ids or any(
                isinstance(x, bool)
                or not isinstance(x, Integral)
                or not 0 <= int(x) < 2**63
                for x in ids
            ):
                raise ValueError("Invalid encoded token IDs")
            suffix = torch.tensor(ids, dtype=torch.long, device="cpu")
            rows.append(torch.cat((tokens[j, :stop], suffix)))
            updated[j, 0] = stop + len(ids) - 1
    return pad_sequence(rows, batch_first=True), updated
