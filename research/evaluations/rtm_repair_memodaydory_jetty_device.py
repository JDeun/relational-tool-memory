"""JETTY. The three past convention reports share one historical convention.

An explicit transfer action bypasses the local alias convention. Current
probes always exercise the live tool, even when the archive is stale.
"""

import hmac

_HISTORY = (3, 3, 2, 1)
_STALE_EIGHTHS = (0, 2, 4, 7)
_PROBE = (2, 2, 1, 1)


def _check(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("Outside the active JETTY panel")


def _validate(secret, tool, i):
    if type(secret) is not bytes or not secret:
        raise ValueError("Expected a nonempty private byte seed")
    _check(tool, 16)
    _check(i, 16)


def _draw(secret, tool, i, purpose, count):
    """One independent rejection stream per event, with an experiment namespace."""
    if count not in (2, 8, 10):
        raise ValueError("Unsupported radix")
    threshold = 256 - 256 % count
    counter = 0
    while True:
        key = f"jetty-v1/{tool}/{i}/{purpose}/{counter}".encode("ascii")
        for byte in hmac.digest(secret, key, "sha256"):
            if byte < threshold:
                return byte % count
        counter += 1


def _latent(secret, tool, i, arm):
    return _draw(secret, tool, i, f"state/{arm}", 2)


def _flip(secret, tool, i):
    return int(_draw(secret, tool, i, "archive-shift", 8) < _STALE_EIGHTHS[i % 4])


def stale(secret: bytes, tool: int, i: int):
    """Private retrospective stratification only. Never include in public history."""
    _validate(secret, tool, i)
    return _flip(secret, tool, i)


def _invoke(arm, ref, changed, bit):
    """Compare the input setting, wiring or convention with its reference."""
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


def _observe(secret, tool, i, arm, bit, visit, error_tenths):
    event = f"{visit}/{arm}"
    ref = _draw(secret, tool, i, event + "/reference", 2)
    before = _invoke(arm, ref, 0, bit)
    after = _invoke(arm, ref, 1, bit)
    error = int(_draw(secret, tool, i, event + "/error", 10) < error_tenths)
    return [before, after ^ error]


def history(secret: bytes, tool: int, i: int):
    """Three paired observations per historical cause, signal, nuisance outcomes."""
    _validate(secret, tool, i)
    # Only C can have changed. The three reports are independent given H,
    # not in general given the live C and signal alone.
    previous = [_latent(secret, tool, i, arm) for arm in range(4)]
    previous[3] ^= _flip(secret, tool, i)
    old = [
        [
            _observe(secret, tool, i, arm, bit, f"past/{j}", _HISTORY[arm])
            for j in range(3)
        ]
        for arm, bit in enumerate(previous)
    ]
    nuisance = [_draw(secret, tool, i, f"unrelated/{j}", 2) for j in range(3)]
    return [*old, i % 4, nuisance]


def probe(secret: bytes, tool: int, i: int, arm: int):
    """One live intervention. Repeating it returns the same two reports."""
    _validate(secret, tool, i)
    _check(arm, 4)
    live = _latent(secret, tool, i, arm)
    return _observe(secret, tool, i, arm, live, "probe", _PROBE[arm])


def truth(secret: bytes, tool: int, i: int):
    """Private current effects E0 and E1, wiring W and convention C."""
    _validate(secret, tool, i)
    return [_latent(secret, tool, i, arm) for arm in range(4)]


def world(secret: bytes, tool: int, i: int):
    """Complete fixture only. Use the separate functions for staged collection."""
    return {
        "history": history(secret, tool, i),
        "probes": [probe(secret, tool, i, k) for k in range(4)],
        "truth": truth(secret, tool, i),
    }


_TOOLS = (
    "Alderis",
    "Birven",
    "Corlin",
    "Delvik",
    "Estar",
    "Faylen",
    "Granor",
    "Hovell",
    "Isven",
    "Jadren",
    "Korlin",
    "Lumet",
    "Mevira",
    "Nordel",
    "Oskel",
    "Pavon",
)
_ALIASES = (("Rivo", "Kedo"), ("리보", "케도"))
_ROLES = (("upload", "download"), ("업로드", "다운로드"))
_TAILS = (
    "\nWith the setting enabled, will the requested transfer succeed?",
    "\n설정을 켜면 요청한 파일 전송이 성공할까요?",
)

# Each language supplies a short alias request, a literal operation request,
# a neutral sentence and a contrast. Even tools reject an alternative, odd
# tools retract it. The contrast always names the other alias relative to
# the plain clause. The other alias is valid only in a retraction.
_FRAMES = (
    (
        ("Start {}.", "Start the {}.", "The file is ready.", "Don't start {}."),
        ("{} 시작해 줘.", "{}를 시작해 줘.", "파일은 준비됐어.", "{} 시작하지 마."),
    ),
    (
        (
            "Use {} for this file.",
            "Please {} the file.",
            "The file has a short name.",
            "Sorry, I meant {}.",
        ),
        (
            "파일에 {} 방식을 써 주세요.",
            "파일을 {}해 주세요.",
            "파일 이름은 짧아요.",
            "죄송해요, {} 방식으로 해 주세요.",
        ),
    ),
    (
        (
            "Choose {}.",
            "Choose the {} option.",
            "This is a text file.",
            "Do not choose {}.",
        ),
        (
            "{} 선택하세요.",
            "{} 옵션을 선택하세요.",
            "텍스트 파일입니다.",
            "{} 선택하지 마세요.",
        ),
    ),
    (
        (
            "Try {}.",
            "Try the {} command.",
            "The file contains notes.",
            "Wait, change that to {}.",
        ),
        (
            "{} 시도해 봐.",
            "{} 명령을 시도해 봐.",
            "파일에 메모가 있어.",
            "잠깐, {} 방식으로 바꿔 줘.",
        ),
    ),
    (
        ("Run {} now.", "Run the {} now.", "The file is small.", "Please avoid {}."),
        (
            "지금 {} 실행해 주세요.",
            "지금 {}를 실행해 주세요.",
            "파일 크기는 작아요.",
            "{} 방식은 피해 주세요.",
        ),
    ),
    (
        (
            "Pick {}.",
            "Pick the {} action.",
            "I checked the file name.",
            "Actually, pick {} instead.",
        ),
        (
            "{} 골라 줘.",
            "{} 작업을 골라 줘.",
            "파일 이름은 확인했어.",
            "아니, {} 쪽으로 골라 줘.",
        ),
    ),
    (
        (
            "I want {}.",
            "I want an immediate {}.",
            "The report is complete.",
            "I don't want {}.",
        ),
        (
            "{} 부탁합니다.",
            "{}를 부탁합니다.",
            "보고서는 완성됐습니다.",
            "{} 방식은 원하지 않습니다.",
        ),
    ),
    (
        (
            "Go with {}.",
            "Go with the {} option.",
            "The folder name is unchanged.",
            "On second thought, use {}.",
        ),
        (
            "{} 방식으로 가죠.",
            "{} 옵션으로 가죠.",
            "폴더 이름은 그대로예요.",
            "다시 생각해 보니 {} 방식으로 하죠.",
        ),
    ),
    (
        (
            "Select {} here.",
            "Select the {} command here.",
            "This document includes a table.",
            "Rule out {}.",
        ),
        (
            "여기서 {} 선택해 줘.",
            "여기서 {} 명령을 선택해 줘.",
            "문서에는 표가 있어.",
            "{} 방식은 제외해 줘.",
        ),
    ),
    (
        (
            "Proceed with {}.",
            "Proceed with the {}.",
            "The image is in color.",
            "I meant to say {}.",
        ),
        (
            "{} 방식으로 진행하세요.",
            "{}를 진행하세요.",
            "컬러 이미지입니다.",
            "정정해서 {} 방식으로 진행하세요.",
        ),
    ),
    (
        (
            "Please activate {}.",
            "Please activate the {} function.",
            "The recording is brief.",
            "Leave {} switched off.",
        ),
        (
            "{} 모드를 켜 주세요.",
            "{} 기능을 켜 주세요.",
            "녹음은 짧아요.",
            "{} 모드는 켜지 마세요.",
        ),
    ),
    (
        (
            "Let's use {}.",
            "Let's {} the document.",
            "The document has a title.",
            "Actually, let's go with {}.",
        ),
        (
            "{} 방식으로 하자.",
            "문서를 {}하자.",
            "문서에는 제목이 있어.",
            "아니, {} 방식으로 하자.",
        ),
    ),
    (
        (
            "My choice is {}.",
            "My choice is the {} action.",
            "This is a photo.",
            "Skip {} entirely.",
        ),
        (
            "제 선택은 {}입니다.",
            "제가 선택한 작업은 {}입니다.",
            "사진 파일입니다.",
            "{} 방식은 쓰지 마세요.",
        ),
    ),
    (
        (
            "Set it to {}.",
            "Set the action to {}.",
            "The archive has a date.",
            "Wait, I meant to set it to {}.",
        ),
        (
            "{} 모드로 맞춰 줘.",
            "작업을 {}로 맞춰 줘.",
            "압축 파일에 날짜가 있어.",
            "아차, {} 모드로 다시 맞춰 줘.",
        ),
    ),
    (
        (
            "Please apply {}.",
            "Please begin the {}.",
            "The file has a new title.",
            "Make sure you don't apply {}.",
        ),
        (
            "{} 적용해 주세요.",
            "{}를 개시해 주세요.",
            "파일에 새 제목이 있어요.",
            "{} 적용은 하지 말아 주세요.",
        ),
    ),
    (
        (
            "I'd like {} today.",
            "I'd like to {} the file.",
            "The file holds a sketch.",
            "I meant to ask for {}.",
        ),
        (
            "오늘은 {} 부탁해요.",
            "파일을 {}하고 싶어요.",
            "파일에 스케치가 들어 있어요.",
            "다시 말하면 {} 쪽으로 바꿀게요.",
        ),
    ),
)


def _clauses(t, j, frame, names, operations):
    request, explicit, neutral, contrast = frame
    role = j % 2
    form = j // 2
    position = t % 2 ^ (form % 2)
    if form == 2:
        # In a correction the plain request is retracted. In a negation it
        # is retained. Keep the same placement in both languages.
        first = role ^ position
        return request.format(names[first]), contrast.format(names[1 - first])
    active = (
        explicit.format(operations[role]) if form == 1 else request.format(names[role])
    )
    return (neutral, active) if position else (active, neutral)


def _segments(tools, frames, aliases, roles, tails):
    rows = []
    for t, (name, pair) in enumerate(zip(tools, frames, strict=True)):
        markers = (f"File transfer tool {name}.", f"파일 전송 도구 {name}.")
        for marker, frame, names, operations, tail in zip(
            markers, pair, aliases, roles, tails, strict=True
        ):
            for j in range(6):
                a, b = _clauses(t, j, frame, names, operations)
                rows.append([marker, " " + a, " " + b, tail])
    return rows


def prompts():
    """Four tokenization segments per request, ordered by tool, language, form."""
    return {
        "segments": _segments(_TOOLS, _FRAMES, _ALIASES, _ROLES, _TAILS),
        "general": [
            "How do birds find their way home?",
            "Describe a quiet forest trail.",
            "What comes after Tuesday?",
            "Name two things a painter uses.",
            "눈송이는 어떻게 생기나요?",
            "해 질 무렵의 들판을 묘사해 주세요.",
            "일 년은 몇 달인가요?",
            "요리에 사용하는 채소를 두 가지 알려 주세요.",
        ],
    }
