"""Map the two displayed option bodies back to their canonical feature order."""

from operator import index

import torch


def _spans(text):
    markers = ("\nA. ", "\nB. ", "\nAnswer:")
    if any(text.count(m) != 1 for m in markers) or not text.endswith(markers[2]):
        raise ValueError("Ambiguous option layout")
    a, b, end = (text.index(m) for m in markers)
    if not (0 < a < b < end):
        raise ValueError("Unexpected option order")
    spans = ((a + len(markers[0]), b), (b + len(markers[1]), end))
    options = [text[lo:hi] for lo, hi in spans]
    if options[0] == options[1] or any(
        not s or s != s.strip() or "\n" in s or "\r" in s for s in options
    ):
        raise ValueError("Expected two distinct single-line options")
    return spans


def _offsets(tok, text, ids):
    encoded = tok(text, return_offsets_mapping=True, return_tensors="pt")
    try:
        actual = torch.as_tensor(encoded["input_ids"])
        offsets = torch.as_tensor(encoded["offset_mapping"])
    except (KeyError, TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("Tokenizer must provide ids and character offsets") from exc
    n = len(ids)
    if (
        actual.shape != (1, n)
        or actual.dtype not in (torch.int32, torch.int64)
        or not torch.equal(actual[0].cpu(), ids.cpu())
        or offsets.shape != (1, n, 2)
        or offsets.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Offsets and captured token ids disagree")
    if "attention_mask" in encoded:
        attention = torch.as_tensor(encoded["attention_mask"])
        if attention.shape != (1, n) or not (attention == 1).all():
            raise ValueError("Expected an unpadded prompt")
    result = offsets[0].tolist()
    if any(not 0 <= start <= stop <= len(text) for start, stop in result):
        raise ValueError("Invalid character offsets")
    return result


def masks(tok, prompts, orders, tokens):
    """Return [batch, canonical option, token] masks, without headings or answer cue."""
    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.dtype != torch.long
        or tokens.ndim != 2
        or tokens.numel() == 0
        or len(prompts) != len(tokens)
        or len(orders) != len(tokens)
    ):
        raise ValueError("Expected matched prompts, display orders and token rows")
    result = torch.zeros(len(tokens), 2, tokens.size(1), dtype=torch.bool)
    for i, (prompt, order) in enumerate(zip(prompts, orders, strict=True)):
        try:
            first = index(order)
        except TypeError as exc:
            raise ValueError("Expected integer display order") from exc
        if first not in (0, 1):
            raise ValueError("Invalid display order")
        text = str(prompt)
        spans = _spans(text)
        offsets = _offsets(tok, text, tokens[i])
        for display, (lo, hi) in enumerate(spans):
            cursor = lo
            row = result[i, first ^ display]
            for j, (start, stop) in enumerate(offsets):
                if start == stop or stop <= lo or start >= hi:
                    continue
                # Byte-level tokenizers often merge the space after the heading.
                if stop > hi or (start < lo and not text[start:lo].isspace()):
                    raise ValueError("Token crosses an option boundary")
                start = max(lo, start)
                if start < cursor or text[cursor:start].strip():
                    raise ValueError("Overlapping or incomplete option offsets")
                if text[start:stop].strip():
                    row[j] = True
                cursor = stop
            if cursor != hi or not row.any():
                raise ValueError("Missing option content")
        if torch.any(result[i, 0] & result[i, 1]):
            raise ValueError("Token belongs to both options")
    return result.to(tokens.device)
