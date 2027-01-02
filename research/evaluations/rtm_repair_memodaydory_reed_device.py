"""REED. Separate a source-sharing notice from a parallel display notice.

Only (tool, sharing change) indexes a physical transition. The eight renderings
of that transition vary display change, sentence order and language.
"""

import hmac
from itertools import product

_TOOLS = ("Orvyn", "Nimora", "Talven", "Sorell", "Veldin", "Cazira", "Ulfren", "Pryssa")
_FACTORS = tuple(product((0, 1), repeat=4))

# Each pair of subjects takes exactly the same two predicates within a language.
# The first four tools are for training. The remaining four are held out.
_FRAMES = (
    (
        (
            "source sharing",
            "screen brightness",
            "The update left {} alone.",
            "The update altered {}.",
        ),
        (
            "출처 공유 설정",
            "화면 밝기 설정",
            "업데이트 때 {}을 건드리지 않았어요.",
            "업데이트 때 {}을 손봤어요.",
        ),
    ),
    (
        (
            "source-sharing mode",
            "display mode",
            "We retained the old {}.",
            "We introduced a new {}.",
        ),
        (
            "출처 공유 방식",
            "화면 표시 방식",
            "종전 {}을 계속 씁니다.",
            "새로운 {}을 도입했습니다.",
        ),
    ),
    (
        (
            "source-sharing behavior",
            "screen layout",
            "Today's {} is identical to yesterday's.",
            "Today's {} is different from yesterday's.",
        ),
        (
            "출처 공유 구조",
            "화면 배치",
            "오늘의 {}는 어제와 똑같아요.",
            "오늘의 {}는 어제와 달라졌어요.",
        ),
    ),
    (
        (
            "source-sharing setting",
            "screen contrast setting",
            "Nobody adjusted the {}.",
            "Someone adjusted the {}.",
        ),
        (
            "출처 공유 설정",
            "화면 대비 설정",
            "아무도 {}을 조정하지 않았습니다.",
            "누군가 {}을 조정했습니다.",
        ),
    ),
    (
        (
            "source-sharing scheme",
            "screen color scheme",
            "The migration preserved the {}.",
            "The migration replaced the {}.",
        ),
        (
            "출처 공유 체계",
            "화면 배색 체계",
            "이전 작업 중에 기존 {}를 살렸습니다.",
            "이전 작업 중에 기존 {}를 교체했습니다.",
        ),
    ),
    (
        (
            "source sharing",
            "screen scaling",
            "We made no edits to {}.",
            "We made edits to {}.",
        ),
        (
            "출처 공유 기능",
            "화면 확대 기능",
            "{}은 수정한 적이 없어요.",
            "{}은 수정한 적이 있어요.",
        ),
    ),
    (
        (
            "source-sharing setup",
            "screen setup",
            "The original {} is still in use.",
            "A different {} is now in use.",
        ),
        (
            "출처 공유 구성",
            "화면 구성",
            "여전히 원래 {}을 사용 중입니다.",
            "이제 다른 {}을 사용 중입니다.",
        ),
    ),
    (
        (
            "source-sharing rules",
            "display preferences",
            "The patch had no effect on the {}.",
            "The patch modified the {}.",
        ),
        (
            "출처 공유 규칙",
            "화면 표시 옵션",
            "패치를 적용해도 {}은 그대로였어요.",
            "패치를 적용하니 {}이 바뀌었어요.",
        ),
    ),
)


def _validate(secret):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("REED requires a private 32-byte seed")


def _tools(train):
    if type(train) is not bool:
        raise ValueError("Expected a boolean split")
    return range(4) if train else range(4, 8)


def _render(name, frame, factors):
    change, nuisance, position, ko = factors
    marker = (f"Tool {name}.", f"도구 {name}.")[ko]
    source, display, *predicates = frame
    clauses = [
        " " + predicates[change].format(source),
        " " + predicates[nuisance].format(display),
    ]
    return [marker, clauses[position], clauses[1 - position]]


def prompts(secret: bytes):
    """The public factorial design does not depend on the hidden baselines."""
    _validate(secret)
    return [
        _render(name, pair[row[-1]], row)
        for name, pair in zip(_TOOLS, _FRAMES, strict=True)
        for row in _FACTORS
    ]


def roles(secret: bytes, train: bool):
    _validate(secret)
    return [list(row) for _ in _tools(train) for row in _FACTORS]


def _observe(shared, baseline):
    """Measure B with neither input changed, then A alone, then B alone."""

    def source(a, b):
        return baseline ^ (a if shared else b)

    return [source(0, 0), source(1, 0), source(0, 1)]


def _transition(secret, tool, change):
    label = f"reed-v1/{tool}/{change}".encode("ascii")
    digest = hmac.digest(secret, label, "sha256")
    old, before, after = (byte & 1 for byte in digest[:3])
    return [_observe(old, before), _observe(old ^ change, after)]


def calls(secret: bytes, train: bool):
    _validate(secret)
    result = []
    for tool in _tools(train):
        for change in (0, 1):
            previous, current = _transition(secret, tool, change)
            for _ in product((0, 1), repeat=3):
                result.append([previous.copy(), current.copy()])
    return result
