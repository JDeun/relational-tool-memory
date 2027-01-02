"""Fresh bilingual ticket bodies crossed with priority and mention order."""

import numpy as np
import rtm_repair_focus_data as base
import rtm_repair_priority_data as prior_data

# Each clause can be inserted into every frame of its language.
EN = (
    (
        "whether the shortest path calculation accounts for each edge's weight",
        "whether a node's degree counts only edges pointing into it",
    ),
    (
        "whether the renderer accepts HTML tags typed into the source",
        "whether a single newline in a paragraph forces a visible line break",
    ),
    (
        "whether a choice still matches when the capitalization changes",
        "whether an integer beyond either limit is set to the nearer limit",
    ),
    (
        "whether the field appears in the printed representation of a record",
        "whether the field counts when two records are tested for equality",
    ),
    (
        "whether the highlighted listing includes a number beside each line",
        "whether the formatter puts styles on the tags instead of using classes",
    ),
    (
        "whether a product of factors is multiplied out into polynomial terms",
        "whether the result gives the fully computed derivative",
    ),
)
KO = (
    (
        "최단 경로의 길이를 구할 때 각 연결의 비용을 가중치로 쓰는지",
        "한 지점의 차수를 셀 때 그 지점으로 향하는 연결만 포함하는지",
    ),
    (
        "원문에 직접 작성한 웹 태그를 허용하는지",
        "문단 안에 개행 문자를 하나 넣어도 화면에서 줄이 나뉘는지",
    ),
    (
        "선택할 이름의 대문자와 소문자를 바꿔 써도 같은 항목으로 인식하는지",
        "정수가 허용 범위를 벗어나면 가까운 쪽 경계값으로 맞추는지",
    ),
    (
        "객체를 문자열로 표현할 때 해당 필드의 값이 드러나는지",
        "두 객체가 일치하는지 판단할 때 해당 필드의 값까지 비교하는지",
    ),
    (
        "강조 처리한 코드의 각 줄 옆에 번호가 붙는지",
        "서식을 클래스 대신 개별 태그에 직접 지정하는지",
    ),
    (
        "인수들의 곱을 다항식의 각 항으로 풀어 쓰는지",
        "미분을 요청하면 도함수를 계산한 상태로 돌려주는지",
    ),
)
FEATURES = (EN, KO)
FRAMES = (
    (
        "For the handover, check {a} {early} and {b} {late}.",
        "The handover plan calls for checking {a} {early} and checking {b} {late}.",
        "Please verify {a} {link} you investigate {b}.",
        "Could you find out {a} {link} you look into {b}?",
    ),
    (
        "인수인계 일정을 잡았습니다. {a}는 {early}, {b}는 {late} 살펴봐 주세요.",
        "인수인계 때 {a}는 {early} 확인하고 {b}는 {late} 확인할 예정입니다.",
        "이번 검토에서 {a} 알아보{link} {b} 검사해 주세요.",
        "{a} 시험해 보{link} {b} 점검해 주시겠어요?",
    ),
)
_CUES = (
    ("before lunch", "after lunch", "before", "after"),
    ("점심 식사 전에", "점심 식사 후에", "고 나서", "기 전에"),
)
# A frame occurs once per family, three times per priority and three times per
# mention order in each language. The extra two assignments differ by language.
_OFFSETS = ((0, 1, 2, 3, 0, 3), (0, 1, 2, 3, 1, 2))


def render(family, language, first, priority):
    """Return a single ticket. English and Korean are indexed 0 and 1."""
    if family not in range(6) or any(
        k not in (0, 1) for k in (language, first, priority)
    ):
        raise ValueError("Unknown family, language, mention order or priority")
    frame = (2 * first + priority) ^ _OFFSETS[language][family]
    terms = FEATURES[language][family]
    cues = _CUES[language]
    later = first ^ priority
    return FRAMES[language][frame].format(
        a=terms[first],
        b=terms[1 - first],
        early=cues[later],
        late=cues[1 - later],
        link=cues[2 + later],
    )


# R6587 convention. Pair j chooses the language by j % 2, and the feature
# mentioned first by j // 2. Within each pair the priority is feature 0 then 1.
PAIRS = tuple(
    tuple(tuple(render(f, j % 2, j // 2, k) for k in range(2)) for j in range(4))
    for f in range(6)
)


def prepare(seed):
    """Build a seeded R6587-style prompt table without labels or prior archives."""
    notes = sorted(
        (f, text) for f, row in enumerate(PAIRS) for pair in row for text in pair
    )
    if len({text.casefold() for _, text in notes}) != 48:
        raise ValueError("Duplicate ticket")
    np.random.default_rng(seed).shuffle(notes)
    raw = np.array([base.notice.prompts(f, text, base.tools) for f, text in notes])
    current = prior_data.replace(raw, base.dev.ASK, prior_data.EARLY)
    return {
        "current": current,
        "defer": prior_data.replace(current, prior_data.EARLY, prior_data.LATE),
        "family": np.array([f for f, _ in notes]),
    }
