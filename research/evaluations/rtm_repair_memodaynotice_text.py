"""Bilingual answers under both digit assignments, blind to report polarity."""

from rtm_repair_memodaybranch_text import _index, _piece, _symbol
from rtm_repair_memodaytransfer_text import general

__all__ = ["direct", "general", "prefix", "suffix"]


def prefix(tok, i, bit=None):
    i = _index(i, 64)
    opening, join, end = (
        (
            "보고 도구는 ",
            "와 ",
            "입니다. 매번 지정한 도구의 보고만 보고 답하세요.\n지정한 도구: ",
        )
        if i % 2
        else (
            "The tools are ",
            " and ",
            ". Answer each question using only the selected tool's report.\nSelected tool: ",
        )
    )
    ids = _piece(tok, opening, first=True)
    first = i // 2 % 2
    donors = [0, 0]
    for b, piece in [(first, join), (1 - first, end)]:
        donors[b] = len(ids)
        ids.append(_symbol(tok, "AB"[b]))
        ids.extend(_piece(tok, piece))
    dest = len(ids)
    ids.append(_symbol(tok, "?" if bit is None else "AB"[_index(bit, 2)]))
    return ids, tuple(donors), dest


def _options(tok, i, ids, question):
    yes, no = (
        (" = 예, ", " = 아니요. 숫자만 답하세요.\n답")
        if i % 2
        else (" = Yes, ", " = No. Reply with the number only.\nAnswer")
    )
    start = ids + _piece(tok, "\n" + question + "\n")
    mid = _piece(tok, yes)
    end = _piece(tok, no) + [_symbol(tok, ":")]
    digits = [_symbol(tok, x) for x in "12"]
    return [start + [digits[k]] + mid + [digits[1 - k]] + end for k in (0, 1)]


def direct(tok, i, question, report):
    prompt = (
        "다음 보고를 보고 질문에 답하세요.\n"
        if i % 2
        else "Answer the question using this report.\n"
    )
    return _options(tok, i, _piece(tok, prompt + report, first=True), question)


def suffix(tok, i, question, reports, display):
    first = _index(display, 2)
    ids = []
    for b in (first, 1 - first):
        ids.extend(_piece(tok, "\n"))
        ids.append(_symbol(tok, "AB"[b]))
        ids.extend(_piece(tok, ": " + reports[b]))
    return _options(tok, i, ids, question)
