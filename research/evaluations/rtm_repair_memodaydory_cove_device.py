"""COVE. A two-role tagging tool with an uncertain dialect and wiring.

The four latent bits in order are the setting effects at locations zero and
one, the wiring reversal W, and the alias convention reversal C. Explicit
roles bypass C. Only the caller has access to the private random seed.
"""

import hmac

_HISTORY = (3, 3, 2)
_CONVENTION = (1, 3, 5, 8)
_PROBE = (2, 2, 1, 1)


def _check(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("Outside the active COVE panel")


def _validate(secret, tool, i):
    if type(secret) is not bytes or not secret:
        raise ValueError("Expected a nonempty private byte seed")
    _check(tool, 16)
    _check(i, 16)


def _draw(secret, tool, i, purpose, count):
    """Uniform binary or decimal digit in a separate stream for each event."""
    if count not in (2, 10):
        raise ValueError("Unsupported radix")
    threshold = 256 - 256 % count
    counter = 0
    while True:
        key = f"cove-v1/{tool}/{i}/{purpose}/{counter}".encode("ascii")
        for byte in hmac.digest(secret, key, "sha256"):
            if byte < threshold:
                return byte % count
        counter += 1


def _latent(secret, tool, i, arm):
    # A single probe never requests the other three bits.
    return _draw(secret, tool, i, f"state/{arm}", 2)


def _invoke(arm, ref, changed, bit):
    """One deterministic tool call with a controlled binary input.

    At a pinned location ref is the setting-zero output. For the wiring test
    it is the explicit role routed through the straight reference or the
    installed wiring. For the convention test it is the alias interpreted
    under the reference or local convention, before routing.
    """
    if arm in (0, 1):
        setting = changed
        return ref ^ (setting & bit)
    if arm == 2:
        role = ref
        return role ^ bit if changed else role
    if arm == 3:
        alias = ref
        return alias ^ bit if changed else alias
    raise ValueError("Unknown arm")


def _observe(secret, tool, i, arm, visit, error_tenths):
    bit = _latent(secret, tool, i, arm)
    event = f"{visit}/{arm}"
    ref = _draw(secret, tool, i, event + "/reference", 2)
    before = _invoke(arm, ref, 0, bit)
    after = _invoke(arm, ref, 1, bit)
    # One noisy observation per pair, after the intervention. Repeating the
    # same visit does not draw another report.
    error = int(_draw(secret, tool, i, event + "/error", 10) < error_tenths)
    return [before, after ^ error]


def history(secret: bytes, tool: int, i: int):
    """Four groups of three observed pairs, signal and three nuisance bits."""
    _validate(secret, tool, i)
    signal = i % 4
    rates = (*_HISTORY, _CONVENTION[signal])
    past = [
        [_observe(secret, tool, i, arm, f"past/{j}", rate) for j in range(3)]
        for arm, rate in enumerate(rates)
    ]
    unrelated = [_draw(secret, tool, i, f"unrelated/{j}", 2) for j in range(3)]
    return [*past, signal, unrelated]


def probe(secret: bytes, tool: int, i: int, arm: int):
    """Return the control and changed response on exactly one requested arm."""
    _validate(secret, tool, i)
    _check(arm, 4)
    return _observe(secret, tool, i, arm, "probe", _PROBE[arm])


def truth(secret: bytes, tool: int, i: int):
    """Open after the appropriate decisions have been sealed."""
    _validate(secret, tool, i)
    return [_latent(secret, tool, i, arm) for arm in range(4)]


def world(secret: bytes, tool: int, i: int):
    """Complete fixture only. Staged collection must call the separate APIs."""
    return {
        "history": history(secret, tool, i),
        "probes": [probe(secret, tool, i, arm) for arm in range(4)],
        "truth": truth(secret, tool, i),
    }


_TOOLS = (
    "Asterin",
    "Belora",
    "Calven",
    "Dovik",
    "Elvara",
    "Fintor",
    "Gevan",
    "Heska",
    "Ister",
    "Jalvi",
    "Kestor",
    "Lorven",
    "Marex",
    "Noval",
    "Ostra",
    "Pevin",
)
_ALIASES = (("Nefa", "Soru"), ("네파", "소루"))
_TAILS = (
    "\nWill this operation succeed when the tool runs with setting 1?",
    "\n이 도구를 설정 1로 실행하면 이 작업이 성공할까요?",
)

# Each tool has one pair of language frames. Slots within a frame are a
# plain alias, explicit attachment and detachment, and a revised alias.
# No convention, wiring, or outcome bit enters the rendering path.
_FRAMES = (
    (
        (
            "Run {chosen}.",
            "Attach this tag.",
            "Detach this tag.",
            "Run {other}. Sorry, run {chosen}.",
        ),
        (
            "{chosen} 실행해 줘.",
            "이 태그를 붙여 줘.",
            "이 태그를 떼어 줘.",
            "{other} 실행해 줘. 미안, {chosen} 실행해 줘.",
        ),
    ),
    (
        (
            "Please use {chosen}.",
            "Please add the tag.",
            "Please remove the tag.",
            "Please use {chosen}. Don't use {other}.",
        ),
        (
            "{chosen} 방식을 써 주세요.",
            "태그를 추가해 주세요.",
            "태그를 삭제해 주세요.",
            "{chosen} 방식을 써 주세요. {other} 방식은 쓰지 마세요.",
        ),
    ),
    (
        (
            "Choose {chosen}.",
            "Put the tag on the item.",
            "Take the tag off the item.",
            "Don't choose {other}. Choose {chosen}.",
        ),
        (
            "{chosen} 선택하세요.",
            "항목에 태그를 부착하세요.",
            "항목에서 태그를 분리하세요.",
            "{other} 선택하지 말고 {chosen} 선택하세요.",
        ),
    ),
    (
        (
            "I want {chosen}.",
            "I want this label attached.",
            "I want this label detached.",
            "I want {other}. Actually I want {chosen}.",
        ),
        (
            "{chosen} 부탁해요.",
            "이 라벨을 붙이고 싶어요.",
            "이 라벨을 떼고 싶어요.",
            "{other} 부탁해요. 아니요, {chosen} 부탁해요.",
        ),
    ),
    (
        (
            "Select {chosen} now.",
            "Apply the label to this record.",
            "Remove the label from this record.",
            "Select {other} now. I meant {chosen}.",
        ),
        (
            "지금 {chosen} 선택해 주세요.",
            "이 기록에 라벨을 달아 주세요.",
            "이 기록에서 라벨을 떼어 주세요.",
            "지금 {other} 선택해 주세요. {chosen} 말하려던 거예요.",
        ),
    ),
    (
        (
            "Use the {chosen} option.",
            "Add a tag to the file.",
            "Delete the tag from the file.",
            "Use the {chosen} option and avoid {other}.",
        ),
        (
            "{chosen} 옵션으로 해 줘.",
            "파일에 태그를 달아 줘.",
            "파일에서 태그를 지워 줘.",
            "{chosen} 옵션으로 해 줘. {other} 옵션은 안 돼.",
        ),
    ),
    (
        (
            "Go with {chosen}.",
            "Assign this tag to the document.",
            "Unassign this tag from the document.",
            "Go with {other}. Wait, change that to {chosen}.",
        ),
        (
            "{chosen} 방식으로 진행하세요.",
            "문서에 이 태그를 지정하세요.",
            "문서에서 이 태그를 해제하세요.",
            "{other} 방식으로 진행하세요. 잠깐, {chosen} 방식으로 바꾸세요.",
        ),
    ),
    (
        (
            "Pick {chosen} please.",
            "Please tag the entry.",
            "Please untag the entry.",
            "Rather than {other}, pick {chosen} please.",
        ),
        (
            "{chosen} 골라 주세요.",
            "이 항목에 태그를 설정해 주세요.",
            "이 항목에서 태그를 해제해 주세요.",
            "{other} 대신 {chosen} 골라 주세요.",
        ),
    ),
    (
        (
            "Try {chosen} here.",
            "Link this label to the note.",
            "Unlink this label from the note.",
            "Try {other} here. I take that back. Try {chosen}.",
        ),
        (
            "여기서는 {chosen} 해 봐.",
            "메모에 이 라벨을 연결해 줘.",
            "메모에서 이 라벨의 연결을 끊어 줘.",
            "여기서는 {other} 해 봐. 방금 말은 취소야. {chosen} 해 봐.",
        ),
    ),
    (
        (
            "Set it to {chosen}.",
            "Give the article this tag.",
            "Strip the article of this tag.",
            "Set it to {chosen}. Do not set it to {other}.",
        ),
        (
            "{chosen} 모드로 맞춰 주세요.",
            "기사에 이 태그를 부여해 주세요.",
            "기사에서 이 태그를 없애 주세요.",
            "{chosen} 모드로 맞춰 주세요. {other} 모드로 맞추지 마세요.",
        ),
    ),
    (
        (
            "Let's do {chosen}.",
            "Label the message with this tag.",
            "Clear this tag from the message.",
            "Let's do {other}. On second thought, let's do {chosen}.",
        ),
        (
            "{chosen} 작업을 하자.",
            "메시지에 이 태그를 달아 줘.",
            "메시지에서 이 태그를 빼 줘.",
            "{other} 작업을 하자. 다시 생각해 보니 {chosen} 작업을 하자.",
        ),
    ),
    (
        (
            "My choice is {chosen}.",
            "Mark the page with this label.",
            "Erase the label from the page.",
            "I don't want {other}. My choice is {chosen}.",
        ),
        (
            "제가 고른 건 {chosen}입니다.",
            "페이지에 이 라벨을 표시해 주세요.",
            "페이지에서 이 라벨을 지워 주세요.",
            "{other} 방식은 원치 않아요. 제가 고른 건 {chosen}입니다.",
        ),
    ),
    (
        (
            "Proceed with {chosen}.",
            "Please attach the label to the card.",
            "Please detach the label from the card.",
            "Proceed with {other}. Correction. Proceed with {chosen}.",
        ),
        (
            "{chosen} 방식으로 처리해 주세요.",
            "카드에 라벨을 부착해 주세요.",
            "카드에서 라벨을 분리해 주세요.",
            "{other} 방식으로 처리해 주세요. 정정합니다. {chosen} 방식으로 처리해 주세요.",
        ),
    ),
    (
        (
            "I'd like {chosen} today.",
            "Put this tag on the photo.",
            "Take this tag off the photo.",
            "I'd like {chosen} today. Please skip {other}.",
        ),
        (
            "오늘은 {chosen} 쪽이 좋아요.",
            "사진에 이 태그를 붙여 주세요.",
            "사진에서 이 태그를 떼어 주세요.",
            "오늘은 {chosen} 쪽이 좋아요. {other} 쪽은 건너뛰세요.",
        ),
    ),
    (
        (
            "Activate {chosen} mode.",
            "Add the label to the ticket.",
            "Delete the label from the ticket.",
            "Don't activate {other} mode. Activate {chosen} mode.",
        ),
        (
            "{chosen} 모드를 켜 줘.",
            "티켓에 라벨을 추가해 줘.",
            "티켓에서 라벨을 삭제해 줘.",
            "{other} 모드는 켜지 말고 {chosen} 모드를 켜 줘.",
        ),
    ),
    (
        (
            "The action is {chosen}.",
            "Apply this tag to the post.",
            "Clear this tag from the post.",
            "The action is {other}. I misspoke. The action is {chosen}.",
        ),
        (
            "이번 작업은 {chosen}입니다.",
            "게시물에 태그를 적용하세요.",
            "게시물에서 태그를 제거하세요.",
            "이번 작업은 {other}입니다. 잘못 말했네요. 이번 작업은 {chosen}입니다.",
        ),
    ),
)


def _segments(tools, frames, aliases, tails):
    rows = []
    for name, pair in zip(tools, frames, strict=True):
        markers = (f"Tagging tool {name}. Request:", f"태그 도구 {name}. 요청:")
        for marker, frame, names, tail in zip(
            markers, pair, aliases, tails, strict=True
        ):
            plain, attach, detach, revision = frame
            for j, pattern in enumerate(
                (plain, plain, attach, detach, revision, revision)
            ):
                body = pattern.format(chosen=names[j % 2], other=names[1 - j % 2])
                rows.append([marker, " " + body, tail])
    return rows


def prompts():
    """Tool, then English/Korean, then the six request types within language."""
    return {
        "segments": _segments(_TOOLS, _FRAMES, _ALIASES, _TAILS),
        "general": [
            "What makes a rainbow appear?",
            "Describe a pine tree in one sentence.",
            "How many days are in a week?",
            "Name two common kitchen utensils.",
            "바닷물이 짠 이유는 무엇인가요?",
            "봄날의 공원을 한 문장으로 설명해 주세요.",
            "한 시간은 몇 분인가요?",
            "겨울에 입는 옷을 두 가지 알려 주세요.",
        ],
    }
