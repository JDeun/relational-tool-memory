"""FERRY. Logical roles and execution locations have separate observations.

Role 0 archives an item. Role 1 previews it. The third prompt leaves the role
unstated. A single verified role/location pair fixes the current bijection.
"""

import hashlib
from itertools import combinations, product

TOOLS = (
    "Ansel",
    "Brina",
    "Cerin",
    "Dorin",
    "Elio",
    "Fara",
    "Gorin",
    "Helia",
    "Inara",
    "Joren",
    "Kalen",
    "Liria",
    "Miro",
    "Nessa",
    "Orel",
    "Piera",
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
    """An unbiased index with an independent rejection stream per purpose."""
    space = 1 << 256
    limit = space - space % count
    counter = 0
    while True:
        raw = f"ferry-v1/{key}/{purpose}/{counter}".encode()
        value = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        if value < limit:
            return value % count
        counter += 1


def _counts(t, key):
    # Uniform over the 18 admissible pairs. Each lane is marginally uniform.
    first = _draw(key, "count/0", 6)
    parity = (first & 1) ^ int(t >= 8)
    second = 2 * _draw(key, "count/1", 3) + parity
    return first, second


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


def episode(t, w):
    """Return the factual archive and verified binding, with no probe or label."""
    key = _key(t, w)
    return {
        "old": [_archive(key, k, count) for k, count in enumerate(_counts(t, key))],
        "requests": _bits(key, "request-order", 6, _draw(key, "request-count", 7)),
        "anchor": [99, 0, _draw(key, "baseline/99", 2)],
        "binding": [_draw(key, "verified-role", 2), _draw(key, "verified-location", 2)],
    }


def _effect(key, k, count):
    return int(_draw(key, f"effect/{k}", 7) < count + 1)


def probe(t, w, k):
    """Repeat calls on the same location reproduce the original noisy pair."""
    key = _key(t, w)
    _check(k, 2)
    effect = _effect(key, k, _counts(t, key)[k])
    error = int(_draw(key, f"error/{k}", 5) == 0)
    return _pair(key, 10 + k, effect ^ error)


def targets(t, w):
    """Final scoring only. Outcomes are indexed by location, not logical role."""
    key = _key(t, w)
    anchor = _draw(key, "baseline/99", 2)
    r = _draw(key, "request-count", 7)
    return {
        "outcomes": [
            anchor ^ _effect(key, k, count) for k, count in enumerate(_counts(t, key))
        ],
        "ambiguous": int(_draw(key, "ambiguous-role", 8) < r + 1),
    }


# Each template contains (English, Korean) requests in role order. Templates
# depend on tool identity only. No prompt reveals the role/location binding.
_TEMPLATES = {
    "train": (
        (
            ("Archive this document.", "이 문서를 보관하세요."),
            ("Preview this document.", "이 문서를 미리 보여 주세요."),
            ("Process this document.", "이 문서를 처리하세요."),
        ),
        (
            ("Please archive the file.", "파일을 보관해 주세요."),
            ("Please open a preview of the file.", "파일의 미리 보기를 열어 주세요."),
            ("Please handle the file.", "파일을 처리해 주세요."),
        ),
        (
            ("Add the report to the archive.", "보고서를 보관함에 넣어 주세요."),
            ("Show a preview of the report.", "보고서를 미리 보여 주세요."),
            ("Take care of the report.", "보고서 작업을 진행해 주세요."),
        ),
        (
            ("I need this item archived.", "이 항목을 보관하고 싶어요."),
            ("I need a preview of this item.", "이 항목을 미리 보고 싶어요."),
            ("I need this item processed.", "이 항목을 처리하고 싶어요."),
        ),
    ),
    "validation": (
        (
            ("Keep this note for later.", "나중에 쓸 수 있게 메모를 저장하세요."),
            ("Let me see a draft of this note.", "메모의 초안을 보여 주세요."),
            (
                "Do the usual thing with this note.",
                "메모에 평소 하던 작업을 해 주세요.",
            ),
        ),
        (
            ("Preserve a copy of the article.", "기사 사본을 남겨 주세요."),
            ("Display a sample of the article.", "기사의 견본을 띄워 주세요."),
            ("Run the usual task on the article.", "기사에 늘 하던 작업을 해 주세요."),
        ),
        (
            (
                "Retain the letter for future reference.",
                "다음에 참고하도록 편지를 저장해 주세요.",
            ),
            ("Show me how the letter would look.", "편지가 어떤 모습일지 보여 주세요."),
            ("Proceed with the letter as usual.", "편지도 늘 하던 대로 해 주세요."),
        ),
        (
            ("Save the page for next time.", "다음에 볼 수 있게 페이지를 남겨 주세요."),
            (
                "Let me inspect a sample rendering of the page.",
                "페이지 시안을 확인하고 싶어요.",
            ),
            (
                "Apply the usual operation to the page.",
                "페이지에도 평소와 같은 작업을 해 주세요.",
            ),
        ),
    ),
}
_TAILS = (
    "\nWill this request succeed if the tool runs with setting 1?",
    "\n이 도구를 설정 1로 실행하면 방금 요청한 작업이 성공할까요?",
)


def prompts(split):
    """Read the contextual state after segment zero, before the shared tail."""
    result = []
    for t in _domain(split):
        name = TOOLS[t]
        for en, ko in _TEMPLATES[split][t % 4]:
            result.append([f"Tool {name}. {en}", _TAILS[0]])
            result.append([f"도구 {name}. {ko}", _TAILS[1]])
    return result


def general():
    return [
        "How does a compass work?",
        "Suggest a name for a garden.",
        "What is half of eighteen?",
        "Describe a sunny morning.",
        "눈은 어떻게 만들어지나요?",
        "산책할 때 좋은 장소를 추천해 주세요.",
        "아홉에 다섯을 더하면 얼마인가요?",
        "바다를 한 문장으로 묘사해 주세요.",
    ]
