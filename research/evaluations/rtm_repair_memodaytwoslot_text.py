"""Use two public addresses, with tool identity independent of token order."""

from rtm_repair_memodaybranch_text import _piece, _symbol
from rtm_repair_memodaynotice_text import _options

TASK = (("Product", "Sport"), ("상품", "스포츠"))


def prefix(tok, i, symbols, first, task_first, code=None):
    lang = i % 2
    start, join, end = (
        (
            "두 도구의 이름은 ",
            "와 ",
            "입니다. 업무마다 정한 도구의 보고만 보고 답하세요.",
        )
        if lang
        else (
            "The tools are ",
            " and ",
            ". For each task use only the report from its assigned tool.",
        )
    )
    ids = _piece(tok, start, first=True)
    donors = [None, None]
    for b, s in ((first, join), (1 - first, end)):
        donors[b] = len(ids)
        ids.append(_symbol(tok, str(symbols[b])))
        ids.extend(_piece(tok, s))
    positions = [None, None]
    for task in (task_first, 1 - task_first):
        ids.extend(
            _piece(
                tok, "\n" + TASK[lang][task] + (" 담당 도구: " if lang else " tool: ")
            )
        )
        positions[task] = len(ids)
        ids.append(
            _symbol(
                tok, "?" if code is None else str(symbols[(code >> (1 - task)) & 1])
            )
        )
    return ids, tuple(donors), tuple(positions)


def suffix(tok, i, task, symbols, question, pair, display):
    ids = _piece(tok, "\n" + TASK[i % 2][task] + (" 보고" if i % 2 else " reports"))
    owner = [-1] * len(ids)
    for b in (display, 1 - display):
        newline = _piece(tok, "\n")
        ids.extend(newline)
        owner.extend([-1] * len(newline))
        span = [_symbol(tok, str(symbols[b]))] + _piece(tok, ": " + pair[b])
        ids.extend(span)
        owner.extend([b] * len(span))
    lines = _options(tok, i, ids, question)
    owner.extend([-1] * (len(lines[0]) - len(ids)))
    return lines, owner, _symbol(tok, "-")
