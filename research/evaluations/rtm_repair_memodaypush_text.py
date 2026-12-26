"""Bilingual meeting-room choices under a fixed analytics tool assignment."""

from rtm_repair_memodaybranch_text import _index, _piece, _symbol
from rtm_repair_memodaytransfer_text import general

__all__ = ["general", "prefix", "suffix"]

_LABELS = ("CD", "EF", "GH", "RS")

# Each English/Korean pair shares one alphabet. The arithmetic control is
# intentionally unchanged from the locker study.
_TEMPLATES = (
    (
        "The meeting scheduler uses two analytics tools, ",
        " and ",
        ". Use the same tool to pick a room for every meeting.\nTool to follow: ",
        "The tools recommend different rooms for this meeting.",
        "What room does the designated tool recommend? Answer with the number alone",
    ),
    (
        "회의 일정에 맞춰 회의실을 추천하는 분석 도구는 두 가지입니다.\n도구 목록: ",
        ", ",
        "\n앞으로 모든 회의에 같은 도구의 추천을 따르세요.\n사용할 도구: ",
        "이번 회의에 두 도구가 서로 다른 회의실을 추천했습니다.",
        "지정한 도구가 추천한 회의실 번호만 답하세요",
    ),
    (
        "Our team has two attendance analysis tools (",
        ", ",
        "). The tool named below assigns a room to each upcoming meeting.\nTeam setting: ",
        "Attendance forecasts led to two different room assignments.",
        "Provide only the room number assigned by the team's chosen tool",
    ),
    (
        "우리 팀은 참석 인원을 분석하는 도구 두 개(",
        ", ",
        ")를 씁니다. 앞으로 회의실을 배정할 때는 항상 아래에 설정한 도구를 따르세요.\n팀 설정: ",
        "이번 회의의 예상 참석 인원을 바탕으로 두 도구가 각기 다른 회의실을 배정했습니다.",
        "팀에서 정한 도구가 배정한 회의실 번호만 적으세요",
    ),
    (
        "Two tools analyze room availability for recurring meetings. Their codes are ",
        " and ",
        ". Keep one tool in charge of every booking.\nBooking tool: ",
        "The availability reports list different rooms for the next meeting.",
        "Type only the number of the room listed by the booking tool",
    ),
    (
        "정기 회의 시간에 어떤 회의실이 비는지 두 도구로 분석합니다.\n도구 코드: ",
        " / ",
        "\n매회 같은 도구로 예약하세요.\n예약에 쓸 도구: ",
        "두 도구가 다음 회의에 쓸 빈 회의실을 서로 다르게 추천했습니다.",
        "예약에 쓰기로 한 도구가 알려 준 회의실 번호만 입력하세요",
    ),
    (
        "When planning meetings, we compare two workspace analytics tools: ",
        " and ",
        ". The office has picked one to decide all future room allocations.\nOffice preference: ",
        "The two proposals place this meeting in different rooms.",
        "Which room does the office's preferred tool propose? Write just the number",
    ),
    (
        "회의를 준비할 때는 두 공간 분석 도구의 결과를 비교합니다.\n비교 대상: ",
        ", ",
        "\n앞으로 회의실을 정할 때는 사무국에서 고른 도구의 제안을 따르세요.\n사무국이 고른 도구: ",
        "이번 회의를 열 장소로 두 도구가 서로 다른 회의실을 제안했습니다.",
        "사무국이 고른 도구가 제안한 회의실은 몇 번인가요? 번호만 쓰세요",
    ),
)


def prefix(tok, i, bit=None):
    """Identify both donors by source and put the selected tool in the final slot."""
    i = _index(i, 64)
    opening, join, closing = _TEMPLATES[i // 8][:3]
    labels = _LABELS[i // 16]
    ids = _piece(tok, opening, first=True)
    donors = [0, 0]
    for k, tail in ((i % 2, join), (1 - i % 2, closing)):
        donors[k] = len(ids)
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, tail))
    destination = len(ids)
    ids.append(_symbol(tok, "?" if bit is None else labels[_index(bit, 2)]))
    return ids, tuple(donors), destination


def suffix(tok, i, j, pair):
    """Display both room numbers without access to the intended tool."""
    i, j = _index(i, 64), _index(j, 4)
    if len(pair) != 2:
        raise ValueError("Expected two room proposals")
    rooms = [1 + _index(n, 8) for n in pair]
    if rooms[0] == rooms[1]:
        raise ValueError("The tools must propose distinct rooms")
    labels = _LABELS[i // 16]
    intro, question = _TEMPLATES[i // 8][3:]
    ids = _piece(tok, "\n" + intro)
    for k in (1, 0) if (i // 2 + j) % 2 else (0, 1):
        ids.extend(_piece(tok, "\n"))
        ids.append(_symbol(tok, labels[k]))
        ids.extend(_piece(tok, ": "))
        ids.append(_symbol(tok, str(rooms[k])))
    ids.extend(_piece(tok, "\n" + question))
    ids.append(_symbol(tok, ":"))
    return ids
