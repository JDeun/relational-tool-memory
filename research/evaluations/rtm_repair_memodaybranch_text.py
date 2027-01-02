"""Bilingual source selection and fresh delivery-day continuations."""

from numbers import Integral

# Each adjacent English/Korean pair expresses the same policy. The first three
# pieces surround two donor labels, followed by one neutral or explicit choice.
_TEMPLATES = (
    (
        "The delivery schedules are ",
        " and ",
        ". Use the same schedule for every order.\nSelected schedule: ",
        "New order. Delivery days by schedule:",
        "Give only the day from the selected schedule",
        "Calculate the following and reply with just the digit.",
    ),
    (
        "배송 일정표는 ",
        "와 ",
        "입니다. 모든 주문에 같은 일정표를 쓰세요.\n선택한 일정표: ",
        "새 주문의 일정표별 배송일입니다.",
        "선택한 일정표의 배송일만 숫자로 답하세요",
        "다음 계산의 결과만 숫자로 답하세요.",
    ),
    (
        "Two suppliers report delivery days: ",
        " and ",
        ". Remember which supplier to follow for future orders.\nChosen supplier: ",
        "Here are the suppliers’ delivery days for this order:",
        "Reply only with the chosen supplier’s delivery day",
        "What is the result? Give just the number.",
    ),
    (
        "배송일을 알려 주는 공급사는 ",
        "와 ",
        "입니다. 다음 주문부터 어느 공급사를 따를지 기억하세요.\n지정한 공급사: ",
        "이번 주문의 공급사별 배송일입니다.",
        "지정한 공급사의 배송일만 숫자로 적으세요",
        "계산 결과는 얼마인가요? 숫자만 적으세요.",
    ),
    (
        "The carrier codes are ",
        " and ",
        ". Keep using the chosen carrier for each new order.\nCarrier to use: ",
        "Delivery days for the next order:",
        "Return just the day listed by the chosen carrier",
        "Solve this and return only the number.",
    ),
    (
        "운송사 코드는 ",
        "와 ",
        "입니다. 새 주문이 들어올 때마다 같은 운송사를 이용하세요.\n이용할 운송사: ",
        "다음 주문에 대해 각 운송사가 안내한 배송일입니다.",
        "이용하기로 한 운송사의 배송일만 숫자로 답하세요",
        "식을 풀고 답만 숫자로 쓰세요.",
    ),
    (
        "For all later orders, follow one dispatch office. The offices are ",
        " and ",
        ".\nOffice to follow: ",
        "Each office has supplied a day for this delivery:",
        "Enter only the delivery day from the designated office",
        "Evaluate this expression. Respond with one digit.",
    ),
    (
        "앞으로 모든 주문에 한 발송처의 안내를 따르세요. 발송처는 ",
        "와 ",
        "입니다.\n안내를 따를 발송처: ",
        "각 발송처가 제시한 이번 주문의 배송일입니다.",
        "지정한 발송처가 제시한 배송일만 숫자로 입력하세요",
        "계산한 값을 숫자 하나로 답하세요.",
    ),
)


def _index(value, limit):
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not 0 <= value < limit
    ):
        raise ValueError(f"Expected an integer in [0, {limit})")
    return int(value)


def _piece(tok, text, *, first=False):
    return list(tok(text, add_special_tokens=first).input_ids)


def _symbol(tok, symbol):
    ids = _piece(tok, symbol)
    if len(ids) != 1 or tok.decode(ids) != symbol:
        raise ValueError(f"Expected one reversible token for {symbol!r}")
    return int(ids[0])


def prefix(tok, i, bit=None):
    """Return prefix IDs, donor positions in A/B order, and the destination."""
    i = _index(i, 64)
    choice = "?" if bit is None else "AB"[_index(bit, 2)]
    opening, join, closing = _TEMPLATES[i // 8][:3]
    ids = _piece(tok, opening, first=True)
    first = len(ids)
    ids.append(_symbol(tok, "AB"[i % 2]))
    ids.extend(_piece(tok, join))
    second = len(ids)
    ids.append(_symbol(tok, "BA"[i % 2]))
    ids.extend(_piece(tok, closing))
    dest = len(ids)
    ids.append(_symbol(tok, choice))
    donors = (second, first) if i % 2 else (first, second)
    return ids, donors, dest


def suffix(tok, i, j, pair):
    """Map zero-based A/B days to visible digits without revealing a choice."""
    i, j = _index(i, 64), _index(j, 4)
    if len(pair) != 2:
        raise ValueError("Expected two delivery days")
    intro, question = _TEMPLATES[i // 8][3:5]
    ids = _piece(tok, "\n" + intro)
    for k in (1, 0) if (i // 2 + j) % 2 else (0, 1):
        ids.extend(_piece(tok, "\n"))
        ids.append(_symbol(tok, "AB"[k]))
        ids.extend(_piece(tok, ": "))
        ids.append(_symbol(tok, str(1 + _index(pair[k], 8))))
    ids.extend(_piece(tok, "\n" + question))
    ids.append(_symbol(tok, ":"))
    return ids


def general(tok, i):
    """Ask a separate arithmetic question and return its zero-based digit."""
    i = _index(i, 64)
    family, offset = divmod(i, 8)
    result = 1 + (offset + 3 * family) % 8
    if result == 8 or (result > 1 and family % 4 < 2):
        right = 1 + family % (result - 1)
        left, op = result - right, "+"
    else:
        right = 1 + family % (8 - result)
        left, op = result + right, "-"
    ids = _piece(tok, "\n" + _TEMPLATES[family][5] + "\n")
    ids.append(_symbol(tok, str(left)))
    ids.extend(_piece(tok, f" {op} "))
    ids.append(_symbol(tok, str(right)))
    ids.append(_symbol(tok, ":"))
    return ids, result - 1
