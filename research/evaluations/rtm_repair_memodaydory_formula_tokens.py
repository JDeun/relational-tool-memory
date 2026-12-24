"""Append a literal measurement comparison to isolated, unit-normalized questions."""

import re
from numbers import Integral

import torch
from rtm_repair_memodaydory_unit_tokens import normalize
from torch.nn.utils.rnn import pad_sequence

_VALUE = re.compile(r"(?<![A-Za-z0-9_.+−-])([0-9]+) (min|ms|s|cm)(?![A-Za-z0-9_/])")
_OP = re.compile(r"\bmore than\b|\bless than\b|초과|미만", re.IGNORECASE)
_SYMBOL = {"more than": ">", "less than": "<", "초과": ">", "미만": "<"}
_AMBIGUOUS = re.compile(
    r"[<>=≤≥≠]|\b(?:not|no|never|more|less|than|equal|at least|at most|above|below)\b"
    r"|n['’]t\b|이상|이하|이내|않|아니|아닌|아닙|아닐|못|또는",
    re.IGNORECASE,
)


def _quantity(text):
    first = next((i for i, c in enumerate(text) if c.isdigit()), None)
    match = None if first is None else _VALUE.match(text, first)
    if (
        match is None
        or not match[1].strip("0")
        or any(c.isdigit() for c in text[match.end() :])
    ):
        raise ValueError("Expected one positive integer with a supported unit")
    return match


def _operator(q, value):
    ops = list(_OP.finditer(q))
    if len(ops) != 1 or _AMBIGUOUS.search(_OP.sub(" ", q)):
        raise ValueError("Expected one unambiguous strict comparison")
    op = ops[0]
    name = op[0].lower()
    if name in ("more than", "less than"):
        if not q[op.end() : value.start()].isspace():
            raise ValueError("Expected a quantity immediately after the comparator")
    elif op.start() < value.end() or not re.fullmatch(
        r"(?:을|를|이|가|은|는)? *", q[value.end() : op.start()]
    ):
        raise ValueError("Expected a quantity immediately before the comparator")
    return _SYMBOL[name]


def _questions(records):
    if not isinstance(records, (list, tuple)) or len(records) != 4:
        raise ValueError("Expected four question and report triples")
    for row in records:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(not isinstance(s, str) or not s.strip() for s in row)
        ):
            raise ValueError("Expected a question and two nonempty reports")
        question, a, b = row
        q = normalize(question)
        if q == question:
            yield a, q, False
            yield b, q, False
            continue
        right = _quantity(q)
        op = _operator(q, right)
        for report in (a, b):
            left = _quantity(report)
            if left[2] != right[2]:
                raise ValueError("Report and normalized question units differ")
            # Copy the digit strings in source order. No numerical decision.
            yield report, f"{q}\n{left[1]} {op} {right[1]}?", True


def _check(tokenizer, ids, loc):
    if not callable(getattr(tokenizer, "encode", None)) or any(
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.dtype != torch.long
        or x.layout != torch.strided
        for x in (ids, loc)
    ):
        raise ValueError("Expected a tokenizer and dense CPU int64 tensors")
    if ids.ndim != 2 or len(ids) != 8 or not ids.size(1) or loc.shape != (8, 3):
        raise ValueError("Expected eight isolated prompts with three marks each")
    last, end, other = loc.unbind(1)
    if (
        (ids[:, 0] != 1).any()
        or (ids < 0).any()
        or (end < 1).any()
        or (end != other).any()
        or (end >= last).any()
        or (last >= ids.size(1)).any()
        or ids[torch.arange(ids.size(1), device="cpu") > last[:, None]].any()
    ):
        raise ValueError("Invalid isolated prompt, endpoint or padding")


def _encode(tokenizer, text):
    try:
        ids = list(tokenizer.encode(text, add_special_tokens=False).ids)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Missing encoded token IDs") from exc
    if not ids or any(
        not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= int(t) < 2**63
        for t in ids
    ):
        raise ValueError("Invalid encoded token IDs")
    return ids


def augment(tokenizer, records, ids, loc):
    """Keep each report intact and replace only the numeric prompt suffixes."""
    _check(tokenizer, ids, loc)
    updated = loc.clone()
    rows = []
    for i, (_, q, numeric) in enumerate(_questions(records)):
        if not numeric:
            rows.append(ids[i, : loc[i, 0] + 1])
            continue
        stop = int(loc[i, 1]) + 1
        tail = _encode(tokenizer, f"\nUse only record A.\nQuestion: {q}\nAnswer:")
        rows.append(torch.cat((ids[i, :stop], ids.new_tensor(tail))))
        updated[i, 0] = len(rows[-1]) - 1
    return pad_sequence(rows, batch_first=True), updated


def verify(tokenizer, records, ids2, loc2):
    """Independently encode both segments of every isolated source from raw text."""
    _check(tokenizer, ids2, loc2)
    if ids2.size(1) != int(loc2[:, 0].max()) + 1:
        raise ValueError("Expected independent right padding")
    for i, (report, q, _) in enumerate(_questions(records)):
        head = [1, *_encode(tokenizer, "Answer Yes or No.\nRecord A: " + report)]
        tail = _encode(tokenizer, f"\nUse only record A.\nQuestion: {q}\nAnswer:")
        end = len(head) - 1
        last = end + len(tail)
        if (
            loc2[i].tolist() != [last, end, end]
            or ids2[i, : last + 1].tolist() != head + tail
        ):
            raise ValueError("Isolated source, question or endpoint differs")
