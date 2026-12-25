"""QUAY. An item can be added (0) or removed (1) at two execution locations.

Three noisy historical links inform the current role-to-location mapping.
The instruction prefix contains only the tool name and the list context.
"""

import hashlib
from itertools import combinations, product

TOOLS = (
    "Arlo",
    "Bex",
    "Cato",
    "Dara",
    "Eris",
    "Fenn",
    "Gale",
    "Hugo",
    "Iona",
    "Juno",
    "Kira",
    "Leto",
    "Mavi",
    "Niko",
    "Orin",
    "Petra",
)
_SPLITS = {"train": range(8), "validation": range(8, 16)}


def _domain(split):
    if type(split) is not str or split not in _SPLITS:
        raise ValueError("Expected train or validation")
    return _SPLITS[split]


def indices(split):
    return product(_domain(split), range(16))


def _check(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError(f"Expected an integer in [0,{limit})")


def _key(t, w):
    _check(t, len(TOOLS))
    _check(w, 16)
    return f"{t}/{w}"


def _draw(key, purpose, count):
    """Unbiased, separate streams for observations, probes and future events."""
    space = 1 << 256
    limit = space - space % count
    counter = 0
    while True:
        raw = f"quay-v1/{key}/{purpose}/{counter}".encode()
        value = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        if value < limit:
            return value % count
        counter += 1


def _counts(t, key):
    # Equal parity in training and opposite parity on held-out tools.
    first = _draw(key, "count/0", 6)
    parity = (first & 1) ^ int(t >= 8)
    return first, 2 * _draw(key, "count/1", 3) + parity


def _bits(key, purpose, size, count):
    patterns = tuple(combinations(range(size), count))
    ones = patterns[_draw(key, purpose, len(patterns))]
    return [int(i in ones) for i in range(size)]


def _pair(key, u, effect):
    g = _draw(key, f"baseline/{u}", 2)
    return [[u, 0, g], [u, 1, g ^ effect]]


def _archive(key, k, count):
    return [
        _pair(key, 5 * k + i, effect)
        for i, effect in enumerate(_bits(key, f"archive/{k}", 5, count))
    ]


def _links(key):
    orientation = _draw(key, "orientation", 2)
    pairs = []
    for i in range(3):
        role = _draw(key, f"link-role/{i}", 2)
        error = int(_draw(key, f"link-error/{i}", 4) == 0)
        pairs.append([role, role ^ orientation ^ error])
    return pairs


def episode(t, w):
    """Observed history only. None of the three links is labeled as erroneous."""
    key = _key(t, w)
    return {
        "old": [_archive(key, k, count) for k, count in enumerate(_counts(t, key))],
        "requests": _bits(key, "request-order", 6, _draw(key, "request-count", 7)),
        "anchor": [99, 0, _draw(key, "baseline/99", 2)],
        "links": _links(key),
    }


def _effect(key, k, count):
    return int(_draw(key, f"effect/{k}", 7) < count + 1)


def probe(t, w, k):
    """Only the selected location is probed. Repeats reuse its noisy pair."""
    key = _key(t, w)
    _check(k, 2)
    effect = _effect(key, k, _counts(t, key)[k])
    error = int(_draw(key, f"error/{k}", 5) == 0)
    return _pair(key, 10 + k, effect ^ error)


def targets(t, w):
    """Scoring only. Location equals role XOR orientation."""
    key = _key(t, w)
    anchor = _draw(key, "baseline/99", 2)
    r = _draw(key, "request-count", 7)
    return {
        "outcomes": [
            anchor ^ _effect(key, k, count) for k, count in enumerate(_counts(t, key))
        ],
        "ambiguous": int(_draw(key, "ambiguous-role", 8) < r + 1),
        "orientation": _draw(key, "orientation", 2),
    }


# A tool fixes its wording across worlds. Each adjacent pair of requests is
# add/remove, first explicit, then corrected, then with a negated alternative.
# Within negations the position of the affirmative clause varies by tool.
_TEMPLATES = {
    "train": (
        (
            ("Add this entry.", "이 항목을 추가해 주세요."),
            ("Remove this entry.", "이 항목을 삭제해 주세요."),
            (
                "Remove this entry. Actually, add it.",
                "이 항목을 삭제해 주세요. 아니, 추가해 주세요.",
            ),
            (
                "Add this entry. Actually, remove it.",
                "이 항목을 추가해 주세요. 아니, 삭제해 주세요.",
            ),
            ("Do not remove the entry. Add it.", "항목을 삭제하지 말고 추가해 주세요."),
            ("Do not add the entry. Remove it.", "항목을 추가하지 말고 삭제해 주세요."),
            ("Handle this entry as usual.", "이 항목을 평소처럼 처리해 주세요."),
        ),
        (
            ("Put the name on the list.", "이름을 명단에 넣어 줘."),
            ("Take the name off the list.", "이름을 명단에서 빼 줘."),
            (
                "Take the name off. Wait, put it on the list.",
                "이름을 빼 줘. 잠깐, 명단에 넣어 줘.",
            ),
            (
                "Put the name on. Wait, take it off the list.",
                "이름을 넣어 줘. 잠깐, 명단에서 빼 줘.",
            ),
            (
                "Put the name on the list. Don't take it off.",
                "이름을 명단에 넣어 줘. 빼면 안 돼.",
            ),
            (
                "Take the name off the list. Don't put it on.",
                "이름을 명단에서 빼 줘. 넣으면 안 돼.",
            ),
            ("Do what you normally do with the name.", "이름은 늘 하던 대로 해 줘."),
        ),
        (
            ("Please insert this row.", "이 행을 삽입하세요."),
            ("Please delete this row.", "이 행을 삭제하세요."),
            (
                "Delete the row. I meant to say insert it.",
                "행을 삭제하세요. 삽입하라는 뜻이었어요.",
            ),
            (
                "Insert the row. I meant to say delete it.",
                "행을 삽입하세요. 삭제하라는 뜻이었어요.",
            ),
            (
                "Instead of deleting this row, insert it.",
                "이 행은 삭제하는 대신 삽입하세요.",
            ),
            (
                "Instead of inserting this row, delete it.",
                "이 행은 삽입하는 대신 삭제하세요.",
            ),
            ("Process this row in the usual way.", "이 행을 평소 방식으로 처리하세요."),
        ),
        (
            ("Include the item in the list.", "목록에 이 항목을 포함해 주세요."),
            ("Exclude the item from the list.", "목록에서 이 항목을 제외해 주세요."),
            (
                "Exclude the item. On second thought, include it.",
                "이 항목을 제외해 주세요. 다시 생각해 보니 포함해 주세요.",
            ),
            (
                "Include the item. On second thought, exclude it.",
                "이 항목을 포함해 주세요. 다시 생각해 보니 제외해 주세요.",
            ),
            (
                "Include the item without excluding it.",
                "이 항목은 포함해 주세요. 제외하지 마세요.",
            ),
            (
                "Exclude the item without including it.",
                "이 항목은 제외해 주세요. 포함하지 마세요.",
            ),
            (
                "Apply the usual operation to the item.",
                "이 항목에 늘 하던 작업을 해 주세요.",
            ),
        ),
        (
            ("Add the address to the list.", "주소를 목록에 등록하세요."),
            ("Delete the address from the list.", "주소를 목록에서 지우세요."),
            (
                "Delete the address. Sorry, add it instead.",
                "주소를 지우세요. 죄송해요, 등록하세요.",
            ),
            (
                "Add the address. Sorry, delete it instead.",
                "주소를 등록하세요. 죄송해요, 지우세요.",
            ),
            (
                "Don't delete the address. Please add it.",
                "주소를 지우지 말고 등록하세요.",
            ),
            (
                "Don't add the address. Please delete it.",
                "주소를 등록하지 말고 지우세요.",
            ),
            (
                "Use the usual procedure for the address.",
                "주소는 평소 절차대로 처리하세요.",
            ),
        ),
        (
            ("I want this task added.", "이 할 일을 추가하고 싶어요."),
            ("I want this task removed.", "이 할 일을 삭제하고 싶어요."),
            (
                "I want this task removed. No, I want it added.",
                "할 일을 삭제하고 싶어요. 아니요, 추가하고 싶어요.",
            ),
            (
                "I want this task added. No, I want it removed.",
                "할 일을 추가하고 싶어요. 아니요, 삭제하고 싶어요.",
            ),
            (
                "Add the task. Please don't remove it.",
                "할 일을 추가해 주세요. 삭제하지 마세요.",
            ),
            (
                "Remove the task. Please don't add it.",
                "할 일을 삭제해 주세요. 추가하지 마세요.",
            ),
            ("Treat the task the usual way.", "할 일은 평소대로 처리해 주세요."),
        ),
        (
            ("Put this book on my list.", "이 책을 목록에 올려 줘."),
            ("Drop this book from my list.", "이 책을 목록에서 내려 줘."),
            (
                "Drop the book. Change that to putting it on my list.",
                "책을 내려 줘. 정정할게, 목록에 올려 줘.",
            ),
            (
                "Put the book on my list. Change that to dropping it.",
                "책을 올려 줘. 정정할게, 목록에서 내려 줘.",
            ),
            (
                "Don't drop the book. Put it on the list.",
                "책을 내리지 말고 목록에 올려 줘.",
            ),
            (
                "Don't put the book on the list. Drop it.",
                "책을 올리지 말고 목록에서 내려 줘.",
            ),
            ("Do the usual thing with this book.", "이 책은 늘 해 오던 대로 해 줘."),
        ),
        (
            ("Please add the contact.", "연락처를 등록해 주세요."),
            ("Please remove the contact.", "연락처를 삭제해 주세요."),
            (
                "Remove the contact. I changed my mind, add it.",
                "연락처를 삭제해 주세요. 마음이 바뀌었어요. 등록해 주세요.",
            ),
            (
                "Add the contact. I changed my mind, remove it.",
                "연락처를 등록해 주세요. 마음이 바뀌었어요. 삭제해 주세요.",
            ),
            (
                "Add the contact and avoid removing it.",
                "연락처를 등록해 주세요. 삭제는 하지 마세요.",
            ),
            (
                "Remove the contact and avoid adding it.",
                "연락처를 삭제해 주세요. 등록은 하지 마세요.",
            ),
            (
                "Follow the normal steps for the contact.",
                "연락처는 늘 하던 순서대로 처리해 주세요.",
            ),
        ),
    ),
    "validation": (
        (
            ("List this guest.", "이 손님을 명단에 올려 주세요."),
            ("Delist this guest.", "이 손님을 명단에서 내려 주세요."),
            (
                "Delist this guest. Let me correct that. List the guest.",
                "이 손님을 내려 주세요. 바로잡을게요. 명단에 올려 주세요.",
            ),
            (
                "List this guest. Let me correct that. Delist the guest.",
                "이 손님을 올려 주세요. 바로잡을게요. 명단에서 내려 주세요.",
            ),
            (
                "List this guest. Delisting is off the table.",
                "이 손님을 올려 주세요. 내리는 건 안 됩니다.",
            ),
            (
                "Delist this guest. Listing is off the table.",
                "이 손님을 내려 주세요. 올리는 건 안 됩니다.",
            ),
            (
                "Handle this guest the way you usually would.",
                "이 손님은 여느 때처럼 처리해 주세요.",
            ),
        ),
        (
            ("Enter the code in the register.", "장부에 코드를 기입해 줘."),
            ("Erase the code from the register.", "장부에서 코드를 지워 줘."),
            (
                "Erase the code. Scratch that. Enter it in the register.",
                "코드를 지워 줘. 방금 말은 취소야. 장부에 기입해 줘.",
            ),
            (
                "Enter the code. Scratch that. Erase it from the register.",
                "코드를 기입해 줘. 방금 말은 취소야. 장부에서 지워 줘.",
            ),
            (
                "Don't erase the code. Enter it in the register.",
                "코드를 지우지 말고 장부에 기입해 줘.",
            ),
            (
                "Don't enter the code. Erase it from the register.",
                "코드를 기입하지 말고 장부에서 지워 줘.",
            ),
            (
                "Take the customary steps for the code.",
                "코드는 으레 하던 방식으로 처리해 줘.",
            ),
        ),
        (
            ("Append this track to the playlist.", "재생 목록에 이 곡을 추가하세요."),
            ("Drop this track from the playlist.", "재생 목록에서 이 곡을 빼세요."),
            (
                "Drop this track. Actually, I'd like you to append it.",
                "이 곡을 빼세요. 실은 이 곡을 추가해 주셨으면 해요.",
            ),
            (
                "Append this track. Actually, I'd like you to drop it.",
                "이 곡을 추가하세요. 실은 이 곡을 빼 주셨으면 해요.",
            ),
            (
                "Append the track. Make sure you don't drop it.",
                "이 곡을 추가하세요. 빼지 않도록 주의하세요.",
            ),
            (
                "Drop the track. Make sure you don't append it.",
                "이 곡을 빼세요. 추가하지 않도록 주의하세요.",
            ),
            (
                "Do what you usually do with this track.",
                "이 곡에는 보통 하시던 작업을 하세요.",
            ),
        ),
        (
            ("Register this player.", "이 선수를 명단에 등록해 줘."),
            ("Unregister this player.", "이 선수를 명단에서 제외해 줘."),
            (
                "Unregister this player. I got it backwards. Register the player.",
                "선수를 제외해 줘. 거꾸로 말했어. 선수를 등록해 줘.",
            ),
            (
                "Register this player. I got it backwards. Unregister the player.",
                "선수를 등록해 줘. 거꾸로 말했어. 선수를 제외해 줘.",
            ),
            (
                "Rather than unregistering the player, register them.",
                "선수를 제외하는 게 아니라 등록해 줘.",
            ),
            (
                "Rather than registering the player, unregister them.",
                "선수를 등록하는 게 아니라 제외해 줘.",
            ),
            (
                "Take care of this player in the customary way.",
                "이 선수는 관례대로 처리해 줘.",
            ),
        ),
        (
            ("Make the folder part of the list.", "이 폴더를 목록에 포함시켜 주세요."),
            ("Take the folder out of the list.", "이 폴더를 목록에서 제외시켜 주세요."),
            (
                "Take the folder out. I misspoke. Make it part of the list.",
                "폴더를 제외시켜 주세요. 잘못 말했어요. 목록에 포함시켜 주세요.",
            ),
            (
                "Make the folder part of the list. I misspoke. Take it out.",
                "폴더를 포함시켜 주세요. 잘못 말했어요. 목록에서 제외시켜 주세요.",
            ),
            (
                "Make the folder part of the list. Don't take it out.",
                "폴더를 목록에 포함시켜 주세요. 제외시키면 안 돼요.",
            ),
            (
                "Take the folder out of the list. Don't make it part of the list.",
                "폴더를 목록에서 제외시켜 주세요. 포함시키면 안 돼요.",
            ),
            (
                "Run the routine operation for this folder.",
                "이 폴더에는 평상시의 작업을 해 주세요.",
            ),
        ),
        (
            (
                "I need the label attached to the list.",
                "목록에 이 태그를 붙이고 싶어요.",
            ),
            (
                "I need the label detached from the list.",
                "목록에서 이 태그를 떼고 싶어요.",
            ),
            (
                "Detach the label. I take that back. Attach it.",
                "태그를 떼 주세요. 방금 말은 철회할게요. 붙여 주세요.",
            ),
            (
                "Attach the label. I take that back. Detach it.",
                "태그를 붙여 주세요. 방금 말은 철회할게요. 떼 주세요.",
            ),
            (
                "Without detaching the label, attach it.",
                "태그를 떼지 않고 붙여 주세요.",
            ),
            (
                "Without attaching the label, detach it.",
                "태그를 붙이지 않고 떼 주세요.",
            ),
            (
                "Please handle the label in the standard manner.",
                "태그는 통상적인 방식으로 처리해 주세요.",
            ),
        ),
        (
            ("Put the date in the schedule.", "일정표에 이 날짜를 넣어 주세요."),
            ("Strike the date from the schedule.", "일정표에서 이 날짜를 지워 주세요."),
            (
                "Strike the date. No, on reflection, put it in the schedule.",
                "날짜를 지워 주세요. 다시 보니 일정표에 넣어 주세요.",
            ),
            (
                "Put the date in. No, on reflection, strike it from the schedule.",
                "날짜를 넣어 주세요. 다시 보니 일정표에서 지워 주세요.",
            ),
            (
                "Put the date in the schedule. Do not strike it.",
                "날짜를 일정표에 넣어 주세요. 지우지는 마세요.",
            ),
            (
                "Strike the date from the schedule. Do not put it in.",
                "날짜를 일정표에서 지워 주세요. 넣지는 마세요.",
            ),
            (
                "Please take the regular action for this date.",
                "이 날짜에는 평소의 조치를 취해 주세요.",
            ),
        ),
        (
            ("Add the film to my queue.", "이 영화를 대기열에 담아 줘."),
            ("Clear the film from my queue.", "이 영화를 대기열에서 빼 줘."),
            (
                "Clear the film from my queue. Belay that. Add the film.",
                "영화를 대기열에서 빼 줘. 앞의 요청은 무시하고 영화를 담아 줘.",
            ),
            (
                "Add the film to my queue. Belay that. Clear the film.",
                "영화를 대기열에 담아 줘. 앞의 요청은 무시하고 영화를 빼 줘.",
            ),
            (
                "Avoid clearing the film from my queue. Add it.",
                "영화를 대기열에서 빼는 일 없이 담아 줘.",
            ),
            (
                "Avoid adding the film to my queue. Clear it.",
                "영화를 대기열에 담는 일 없이 빼 줘.",
            ),
            (
                "Deal with this film as you ordinarily do.",
                "이 영화는 평소 해 왔던 대로 처리해 줘.",
            ),
        ),
    ),
}

_TAILS = (
    "\nWith setting 1, will this list operation succeed?",
    "\n설정 1에서 이 목록 작업이 성공할까요?",
)


def prompts(split):
    """Emit only text. The same prefix precedes all seven requests in a language."""
    result = []
    for t in _domain(split):
        name = TOOLS[t]
        for en, ko in _TEMPLATES[split][t % 8]:
            result.append([f"List tool {name}. Request:", " " + en, _TAILS[0]])
            result.append([f"목록 도구 {name}. 요청:", " " + ko, _TAILS[1]])
    return result


def general():
    return [
        "Why do leaves change color?",
        "What is the sum of nine and five?",
        "Give me an example of a citrus fruit.",
        "Describe the sound of the rain.",
        "달이 밝게 보이는 이유는 무엇인가요?",
        "여덟에 넷을 더하면 얼마인가요?",
        "봄을 대표하는 꽃을 하나 알려 주세요.",
        "파도가 치는 모습을 한 문장으로 묘사해 주세요.",
    ]
