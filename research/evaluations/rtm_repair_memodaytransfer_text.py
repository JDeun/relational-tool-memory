"""Independent pickup-locker notices and reservation queries for source transfer."""

from rtm_repair_memodaybranch_text import _index, _piece, _symbol

_LABELS = ("XY", "KP", "MN", "VW")

# Each register is presented in English and Korean, eight policies per language.
_TEMPLATES = (
    (
        "The pickup desk has two registered lookup tools, ",
        " and ",
        ". Follow one tool for every reservation until the assignment changes.\nTool in use: ",
        "Each tool found a different vacant pickup locker for this reservation.",
        "Which locker does the designated tool report? Give only its number",
        "Compute the value below. Enter a single digit.",
    ),
    (
        "수령 창구에 등록된 조회 도구는 ",
        "와 ",
        "입니다. 지정이 바뀔 때까지 모든 예약에 같은 도구를 사용하세요.\n사용할 도구: ",
        "이번 예약에서 두 도구가 서로 다른 빈 수령 보관함을 찾았습니다.",
        "지정한 도구가 찾은 보관함 번호만 답하세요",
        "아래 식의 값을 한 자리 숫자로 입력하세요.",
    ),
    (
        "The reservation log lists two locker search tools: ",
        " and ",
        ". Unless the log is amended, rely on the tool marked here for all bookings.\nTool on record: ",
        "For this booking the tools suggest different available lockers for pickup.",
        "Report just the locker number suggested by the tool on record",
        "Work out the sum or difference. Supply the digit alone.",
    ),
    (
        "예약 대장에는 보관함 검색 도구 ",
        "와 ",
        "가 등록돼 있습니다. 대장이 수정되기 전까지 모든 예약에 아래 도구를 적용하세요.\n대장에 지정된 도구: ",
        "이번 예약의 물품 수령에 쓸 수 있는 보관함을 두 도구가 각각 다르게 추천했습니다.",
        "대장에 지정된 도구가 추천한 보관함 번호만 적으세요",
        "덧셈이나 뺄셈을 하고 결과만 입력하세요.",
    ),
    (
        "For locker pickup, the system records results from tools ",
        " and ",
        ". The tool named below decides every reservation until further notice.\nDeciding tool: ",
        "The latest reservation has two different open locker numbers on file.",
        "Enter the number from the deciding tool and nothing else",
        "Give the value of this expression as one digit.",
    ),
    (
        "보관함 수령 시스템은 도구 ",
        "과 ",
        "의 조회 결과를 기록합니다. 변경 공지가 있을 때까지 모든 예약에서 아래 도구의 결과를 따르세요.\n기준 도구: ",
        "새 예약에 대해 두 도구가 서로 다른 빈 보관함 번호를 기록했습니다.",
        "기준 도구가 기록한 번호만 입력하세요",
        "식의 값을 숫자 하나로 적으세요.",
    ),
    (
        "The tools registered to locate pickup lockers are ",
        " and ",
        ". Retain the following preference across reservations unless it is revised.\nPreferred tool: ",
        "The two lookups returned different free lockers for the next reservation.",
        "Respond with the preferred tool’s locker number alone",
        "Do this calculation. Provide only the final digit.",
    ),
    (
        "수령용 보관함을 찾는 도구로 ",
        "와 ",
        "가 등록돼 있습니다. 설정을 변경하기 전까지 매번 예약할 때 아래 도구를 우선하세요.\n우선할 도구: ",
        "다음 예약에서 이용 가능한 보관함 번호가 도구마다 다르게 나왔습니다.",
        "우선하기로 한 도구가 알려 준 보관함 번호만 답하세요",
        "아래 계산의 정답을 숫자 하나로 표시하세요.",
    ),
)


def prefix(tok, i, bit=None):
    """Return token IDs, donor positions in tool order and the final choice slot."""
    i = _index(i, 64)
    labels = _LABELS[i // 16]
    opening, join, closing = _TEMPLATES[i // 8][:3]
    ids = _piece(tok, opening, first=True)
    positions = [0, 0]
    for k, tail in ((i % 2, join), (1 - i % 2, closing)):
        positions[k] = len(ids)
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, tail))
    destination = len(ids)
    choice = "?" if bit is None else labels[_index(bit, 2)]
    ids.append(_symbol(tok, choice))
    return ids, tuple(positions), destination


def suffix(tok, i, j, pair):
    """Offer two locker numbers in display order independent of donor order."""
    i, j = _index(i, 64), _index(j, 4)
    if len(pair) != 2:
        raise ValueError("Expected two locker numbers")
    numbers = [1 + _index(value, 8) for value in pair]
    if numbers[0] == numbers[1]:
        raise ValueError("The tools must propose distinct lockers")
    labels = _LABELS[i // 16]
    intro, question = _TEMPLATES[i // 8][3:5]
    ids = _piece(tok, "\n" + intro)
    for k in (1, 0) if (i // 2 + j) % 2 else (0, 1):
        ids.extend(_piece(tok, "\n"))
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, ": "))
        ids.append(_symbol(tok, str(numbers[k])))
    ids.extend(_piece(tok, "\n" + question))
    ids.append(_symbol(tok, ":"))
    return ids


def general(tok, i):
    """Return a tool-independent arithmetic continuation and zero-based answer."""
    family, offset = divmod(_index(i, 64), 8)
    answer = 1 + (5 * offset + family) % 8
    if answer == 1 or (answer < 8 and (family + offset // 2) % 2):
        right = 1 + (family + offset) % (8 - answer)
        left, operation = answer + right, " - "
    else:
        right = 1 + (family + offset) % (answer - 1)
        left, operation = answer - right, " + "
    ids = _piece(tok, "\n" + _TEMPLATES[family][5] + "\n")
    ids.append(_symbol(tok, str(left)))
    ids.extend(_piece(tok, operation))
    ids.append(_symbol(tok, str(right)))
    ids.extend(_piece(tok, "\n결과" if family % 2 else "\nResult"))
    ids.append(_symbol(tok, ":"))
    return ids, answer - 1
