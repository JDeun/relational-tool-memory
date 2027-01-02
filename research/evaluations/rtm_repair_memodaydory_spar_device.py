"""SPAR. Bilingual transfer requests with a fallible source-sharing notice.

Only the last axis, language, duplicates a situation. Text rendering never
asks the device for the previous wiring or for the notice error.
"""

import hmac
from dataclasses import dataclass
from itertools import product

_TOOLS = (
    "Ambria",
    "Beltin",
    "Cedros",
    "Dubrin",
    "Eltis",
    "Fylor",
    "Garnet",
    "Havri",
    "Iverna",
    "Jastin",
    "Kewan",
    "Lunora",
    "Mindra",
    "Nuvex",
    "Oberin",
    "Peluna",
)
_FACTORS = tuple(product((0, 1), repeat=4))
_TERMS = (
    (("upload", "download"), ("Rivo", "Kedo")),
    (("업로드", "다운로드"), ("리보", "케도")),
)


def _validate(secret):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("SPAR requires a private 32-byte seed")


def _tools(train):
    if type(train) is not bool:
        raise ValueError("Expected a boolean split")
    return range(8) if train else range(8, 16)


def _draw(secret, t, purpose, count):
    """An independent rejection stream for each tool, purpose and draw."""
    if type(count) is not int or not 1 <= count <= 256:
        raise ValueError("Unsupported draw size")
    stop = 256 - 256 % count
    counter = 0
    while True:
        key = f"spar-v1/{t}/{purpose}/{counter}".encode("ascii")
        for byte in hmac.digest(secret, key, "sha256"):
            if byte < stop:
                return byte % count
        counter += 1


def _permutation(secret, t):
    items = list(product((0, 1), repeat=2)) * 4
    for i in range(len(items) - 1, 0, -1):
        j = _draw(secret, t, f"permute/{i}", i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def _rows(secret, tools):
    for t in tools:
        for (correction, active, alias, change), (direction, nuisance) in zip(
            _FACTORS, _permutation(secret, t), strict=True
        ):
            for ko in (0, 1):
                yield t, [active, alias, direction, change, nuisance, correction, ko]


def roles(secret: bytes, train: bool):
    """Private supervision for the requested split."""
    _validate(secret)
    return [row for _, row in _rows(secret, _tools(train))]


@dataclass(frozen=True)
class _Source:
    """Binary response at B, including its input-independent baseline."""

    shared: int
    baseline: int

    def __post_init__(self):
        _bits(self.shared, self.baseline)

    def __call__(self, a, b):
        _bits(a, b)
        return self.baseline ^ (a if self.shared else b)


def _bits(*xs):
    if any(type(x) is not int or x not in (0, 1) for x in xs):
        raise ValueError("Expected binary inputs")


def _observe(source):
    return [source(0, 0), source(1, 0), source(0, 1)]


def _transition(secret, t, i, change):
    prefix = f"situation/{i}"
    old = _draw(secret, t, prefix + "/shared", 2)
    error = int(_draw(secret, t, prefix + "/notice-error", 20) == 0)
    live = old ^ change ^ error
    return [
        _observe(_Source(shared, _draw(secret, t, prefix + "/" + when, 2)))
        for shared, when in ((old, "previous-baseline"), (live, "current-baseline"))
    ]


def calls(secret: bytes, train: bool):
    """Call once per situation. Translations use copies of the same observation."""
    _validate(secret)
    result = []
    for t in _tools(train):
        for i, (_, _, _, change) in enumerate(_FACTORS):
            pair = _transition(secret, t, i, change)
            result.extend([[row.copy() for row in pair] for _ in (0, 1)])
    return result


# Frames have a source-sharing notice, an unrelated display notice and two
# pairs of clauses. Within each pair the live request precedes the rejected
# option in the template only. Rendering orders them independently.
_FRAMES = (
    (
        (
            (
                "The source-sharing rule is unchanged.",
                "The source-sharing rule has changed.",
            ),
            ("The icon color is unchanged.", "The icon color has changed."),
            (
                ("Please use {}.", "Don't use {}."),
                ("My revised request is {}.", "I originally asked for {}."),
            ),
        ),
        (
            ("출처 공유 규칙은 그대로예요.", "출처 공유 규칙이 바뀌었어요."),
            ("아이콘 색상은 그대로예요.", "아이콘 색상이 바뀌었어요."),
            (
                ("{} 방식으로 해 주세요.", "{} 방식은 쓰지 마세요."),
                ("요청을 {}로 정정합니다.", "처음 요청했던 건 {}예요."),
            ),
        ),
    ),
    (
        (
            (
                "Source sharing works as before.",
                "Source sharing now works differently.",
            ),
            ("The menu style is the same.", "The menu style is different."),
            (
                ("Choose the {} option.", "Avoid the {} option."),
                ("I meant to choose {}.", "My original choice was {}."),
            ),
        ),
        (
            ("출처 공유 방식은 예전과 같아.", "출처 공유 방식은 예전과 달라."),
            ("메뉴 스타일은 전과 같아.", "메뉴 스타일은 전과 달라."),
            (
                ("{} 옵션을 골라 줘.", "{} 옵션은 피해야 해."),
                ("내가 다시 고른 건 {}야.", "원래 고른 건 {}였어."),
            ),
        ),
    ),
    (
        (
            (
                "The setting for sharing sources stayed the same.",
                "The setting for sharing sources changed.",
            ),
            ("The button shape stayed the same.", "The button shape changed."),
            (
                ("Run the {} command.", "Do not run the {} command."),
                ("The corrected command is {}.", "The old command was {}."),
            ),
        ),
        (
            ("출처 공유 설정을 유지했습니다.", "출처 공유 설정을 변경했습니다."),
            ("버튼 모양을 유지했습니다.", "버튼 모양을 변경했습니다."),
            (
                ("{} 명령을 실행하세요.", "{} 명령은 실행하지 마세요."),
                ("수정한 명령은 {}입니다.", "수정 전 명령은 {}였습니다."),
            ),
        ),
    ),
    (
        (
            (
                "We kept the arrangement for sharing sources.",
                "We changed the arrangement for sharing sources.",
            ),
            ("We kept the text color.", "We changed the text color."),
            (
                ("I want {}.", "I don't want {}."),
                ("My new choice is {}.", "I used to want {}."),
            ),
        ),
        (
            ("출처 공유 방식을 그대로 뒀어요.", "출처 공유 방식을 바꿨어요."),
            ("글자 색상을 그대로 뒀어요.", "글자 색상을 바꿨어요."),
            (
                ("{} 작업을 원해요.", "{} 작업은 원치 않아요."),
                ("지금 원하는 건 {}예요.", "이전 요청은 {}였어요."),
            ),
        ),
    ),
    (
        (
            (
                "There is no change to how sources are shared.",
                "There is a change to how sources are shared.",
            ),
            (
                "There is no change to the window theme.",
                "There is a change to the window theme.",
            ),
            (
                ("Go ahead with {}.", "Please skip {}."),
                ("I've switched my request to {}.", "I had asked for {}."),
            ),
        ),
        (
            (
                "출처 공유 방법에는 변화가 없습니다.",
                "출처 공유 방법에 변화가 있습니다.",
            ),
            ("창 테마에는 변화가 없습니다.", "창 테마에 변화가 있습니다."),
            (
                ("{} 작업을 진행하세요.", "{} 작업은 건너뛰세요."),
                ("제 요청을 {}로 바꿨습니다.", "종전 요청은 {}였습니다."),
            ),
        ),
    ),
    (
        (
            (
                "The policy on sharing sources remains in place.",
                "The policy on sharing sources has been revised.",
            ),
            (
                "The toolbar layout remains in place.",
                "The toolbar layout has been revised.",
            ),
            (
                ("Select {} for me.", "Make sure you don't select {}."),
                ("My updated selection is {}.", "The selection I withdrew was {}."),
            ),
        ),
        (
            ("출처 공유 정책은 이전과 동일해요.", "출처 공유 정책을 개정했어요."),
            ("도구 모음 배치는 이전과 동일해요.", "도구 모음 배치를 변경했어요."),
            (
                ("{} 선택 부탁해요.", "{} 선택은 하지 말아 주세요."),
                ("새로 선택한 작업은 {}예요.", "철회한 선택은 {}였어요."),
            ),
        ),
    ),
    (
        (
            (
                "The source-sharing configuration matches the previous one.",
                "The source-sharing configuration differs from the previous one.",
            ),
            (
                "The display font matches the previous one.",
                "The display font differs from the previous one.",
            ),
            (
                ("Proceed with {}.", "Rule out {}."),
                ("My final decision is {}.", "I take back my request for {}."),
            ),
        ),
        (
            ("출처 공유 구성은 기존과 같아요.", "출처 공유 구성은 기존과 달라요."),
            ("화면 글꼴은 기존과 같아요.", "화면 글꼴은 기존과 달라요."),
            (
                ("{} 방식으로 진행해 주세요.", "{} 방식은 제외해 주세요."),
                ("최종 결정은 {}예요.", "{} 요청은 취소할게요."),
            ),
        ),
    ),
    (
        (
            (
                "How sources are shared has stayed the same.",
                "How sources are shared has changed.",
            ),
            (
                "The background color has stayed the same.",
                "The background color has changed.",
            ),
            (
                ("Pick {} this time.", "Leave {} out this time."),
                ("I now wish to use {}.", "My earlier preference was {}."),
            ),
        ),
        (
            ("출처를 공유하는 방식은 변함없어.", "출처를 공유하는 방식이 달라졌어."),
            ("배경색은 변함없어.", "배경색이 달라졌어."),
            (
                ("이번에는 {}로 해 줘.", "이번에는 {}는 빼 줘."),
                ("이제는 {}로 하고 싶어.", "전에는 {}를 원했어."),
            ),
        ),
    ),
)


def _render(tool, frame, terms, row):
    active, alias, direction, change, nuisance, correction, ko = row
    _bits(*row)
    marker = (f"Transfer tool {tool}.", f"전송 도구 {tool}.")[ko]
    shared, display, forms = frame
    notice = " " + shared[change] + " " + display[nuisance]
    positive, other = forms[correction]
    clauses = [
        " " + positive.format(terms[alias][direction]),
        " " + other.format(terms[alias][1 - direction]),
    ]
    return [marker, notice, clauses[active], clauses[1 - active]]


def prompts(secret: bytes):
    """Train tools then held-out tools, language varying fastest."""
    _validate(secret)
    segments = []
    for t, row in _rows(secret, range(16)):
        ko = row[-1]
        index = (t // 8) * 4 + (t % 4)
        segments.append(_render(_TOOLS[t], _FRAMES[index][ko], _TERMS[ko], row))
    return {
        "segments": segments,
        "general": [
            "How do honeybees communicate?",
            "Describe the smell of fresh bread.",
            "Which season follows summer?",
            "Give two examples of musical instruments.",
            "비가 내리는 이유를 간단히 설명해 주세요.",
            "맑은 호수의 풍경을 묘사해 주세요.",
            "하루는 몇 시간인가요?",
            "둥근 과일 두 가지를 알려 주세요.",
        ],
    }
