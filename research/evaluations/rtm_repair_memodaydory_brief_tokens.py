"""Use just the symbolic question on numerical single-report prompts."""

import torch
from rtm_repair_memodaydory_formula_tokens import (
    _check,
    _encode,
    _operator,
    _quantity,
    _questions,
)
from rtm_repair_memodaydory_unit_tokens import normalize
from torch.nn.utils.rnn import pad_sequence


def augment(tokenizer, records, ids, loc):
    """Splice the last line of each numeric formula prompt after its report."""
    _check(tokenizer, ids, loc)
    updated = loc.clone()
    rows = []
    for i, (_, q, numeric) in enumerate(_questions(records)):
        if not numeric:
            rows.append(ids[i, : loc[i, 0] + 1])
            continue
        # The shared parser has already validated the units and operator.
        # Re-encode the whole tail because token boundaries can change.
        expression = q.rsplit("\n", 1)[1]
        tail = _encode(
            tokenizer, f"\nUse only record A.\nQuestion: {expression}\nAnswer:"
        )
        stop = int(loc[i, 1]) + 1
        rows.append(torch.cat((ids[i, :stop], ids.new_tensor(tail))))
        updated[i, 0] = len(rows[-1]) - 1
    return pad_sequence(rows, batch_first=True), updated


def verify(tokenizer, records, ids2, loc2):
    """Rebuild both encoded segments from raw records without splitting formula text."""
    _check(tokenizer, ids2, loc2)
    if ids2.size(1) != int(loc2[:, 0].max()) + 1:
        raise ValueError("Expected independent right padding")
    if not isinstance(records, (list, tuple)) or len(records) != 4:
        raise ValueError("Expected four question and report triples")
    for pair, row in enumerate(records):
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(not isinstance(s, str) or not s.strip() for s in row)
        ):
            raise ValueError("Expected a question and two nonempty reports")
        q = normalize(row[0])
        for side, report in enumerate(row[1:]):
            question = q
            if q != row[0]:
                observed = _quantity(report)
                threshold = _quantity(q)
                if observed[2] != threshold[2]:
                    raise ValueError("Report and normalized question units differ")
                question = f"{observed[1]} {_operator(q, threshold)} {threshold[1]}?"
            head = [1, *_encode(tokenizer, "Answer Yes or No.\nRecord A: " + report)]
            tail = _encode(
                tokenizer, f"\nUse only record A.\nQuestion: {question}\nAnswer:"
            )
            i = 2 * pair + side
            end = len(head) - 1
            last = end + len(tail)
            if (
                loc2[i].tolist() != [last, end, end]
                or ids2[i, : last + 1].tolist() != head + tail
            ):
                raise ValueError("Isolated report, brief question or endpoint differs")
