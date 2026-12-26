"""Station departure platform notices and independent arithmetic controls."""

from rtm_repair_memodaybranch_text import _index, _piece, _symbol
from rtm_repair_memodaytransfer_text import general

__all__ = ["general", "prefix", "suffix"]

_LABELS = ("JL", "PT", "UW", "BZ")
_TEMPLATES = (
    (
        "The station has two timetable apps named ",
        " and ",
        ". For every train, take the departure platform from the app chosen here.\nChosen app: ",
        "The apps show different departure platforms for the next train.",
        "Which platform does the chosen app show? Give just its number",
    ),
    (
        "이 역에서 쓰는 열차 시간표 앱은 두 가지입니다.\n앱 이름: ",
        ", ",
        "\n열차가 출발할 승강장은 매번 여기서 선택한 앱으로 확인하세요.\n선택한 앱: ",
        "다음 열차의 출발 승강장이 두 앱에 다르게 표시됩니다.",
        "선택한 앱에 나온 승강장 번호만 답하세요",
    ),
    (
        "Our departure board receives updates from feeds ",
        " and ",
        ". Keep the board on the same feed for all upcoming trains.\nActive feed: ",
        "For this departure the feeds list conflicting platform numbers.",
        "Enter the platform number that the board should display, with no other text",
    ),
    (
        "역 전광판에 열차 출발 정보를 보내는 채널은 두 개입니다.\n채널 목록: ",
        " / ",
        "\n앞으로 모든 열차에 같은 채널의 정보를 표시하세요.\n전광판에 연결할 채널: ",
        "이번 열차의 출발 승강장 번호가 채널마다 다릅니다.",
        "전광판에 표시할 승강장 번호만 입력하세요",
    ),
    (
        "Station dispatchers have prepared two routing plans (",
        ", ",
        "). One plan governs platform assignments for the rest of the shift.\nPlan in effect: ",
        "The plans send this outbound train to different platforms.",
        "According to the plan in effect, which platform will the train leave from? Number only",
    ),
    (
        "역 관제실에서 열차 운행 계획 두 건(",
        ", ",
        ")을 마련했습니다. 근무가 끝날 때까지 한 계획에 따라 출발 승강장을 배정하세요.\n적용할 계획: ",
        "두 운행 계획은 이번 열차에 서로 다른 출발 승강장을 배정했습니다.",
        "적용하기로 한 계획에는 몇 번 승강장으로 나와 있나요? 번호만 적으세요",
    ),
    (
        "Before announcing a departure, staff check two station bulletins, ",
        " and ",
        ". For every announcement, use the platform in the bulletin marked below.\nBulletin to read: ",
        "The bulletins disagree on where the next train will depart.",
        "Give only the platform number to announce for this train",
    ),
    (
        "열차 출발 안내 방송을 맡은 직원은 역내 공지 두 건을 확인합니다.\n공지 구분: ",
        ", ",
        "\n방송할 때마다 아래에 지정한 공지에 나온 승강장을 안내하세요.\n방송에 쓸 공지: ",
        "다음 열차가 출발할 승강장이 두 공지에 다르게 적혀 있습니다.",
        "이번 방송에서 안내할 승강장 번호만 쓰세요",
    ),
)


def prefix(tok, i, bit=None):
    """Return both source positions by identity, even with reversed display."""
    i = _index(i, 64)
    labels = _LABELS[i // 16]
    opening, join, closing = _TEMPLATES[i // 8][:3]
    ids = _piece(tok, opening, first=True)
    donors = [0, 0]
    for k, tail in ((i % 2, join), (1 - i % 2, closing)):
        donors[k] = len(ids)
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, tail))
    dest = len(ids)
    ids.append(_symbol(tok, "?" if bit is None else labels[_index(bit, 2)]))
    return ids, tuple(donors), dest


def suffix(tok, i, j, pair):
    """Show two distinct platform numbers in an order independent of the donors."""
    i, j = _index(i, 64), _index(j, 4)
    if len(pair) != 2:
        raise ValueError("Expected two platform numbers")
    numbers = [1 + _index(v, 8) for v in pair]
    if numbers[0] == numbers[1]:
        raise ValueError("The sources must disagree on the platform")
    labels = _LABELS[i // 16]
    lead, question = _TEMPLATES[i // 8][3:]
    ids = _piece(tok, "\n" + lead)
    for k in (1, 0) if (i // 2 + j) % 2 else (0, 1):
        ids.extend(_piece(tok, "\n"))
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, ": "))
        ids.append(_symbol(tok, str(numbers[k])))
    ids.extend(_piece(tok, "\n" + question))
    ids.append(_symbol(tok, ":"))
    return ids
