"""Bilingual, order-paired questions for a frozen-checkpoint interference check."""

import numpy as np

CONDITIONS = ("base", "off", "active")

# Each language has three items each in arithmetic, grammar, logic and general
# knowledge. The last field identifies the correct option in the first display.
_ITEMS = (
    ("사과 17개 중 8개를 나누어 주면 몇 개가 남나요?", "9개", "11개", 0),
    ("가로 6cm, 세로 4cm인 직사각형의 넓이는?", "20cm²", "24cm²", 1),
    ("80의 4분의 1은 얼마인가요?", "16", "20", 1),
    ("‘강아지__ 잔다’의 빈칸에 맞는 주격 조사는?", "가", "이", 0),
    ("‘그는 책을 읽었다’에서 목적어는?", "그는", "책을", 1),
    ("‘하얀 꽃이 피었다’에서 명사는?", "꽃", "하얀", 0),
    (
        "나래는 보라보다 크고 보라는 다은보다 큽니다. 누가 더 큰가요?",
        "다은",
        "나래",
        1,
    ),
    (
        "상자 안의 공은 모두 노란색입니다. 상자에서 꺼낸 공은 무슨 색인가요?",
        "노란색",
        "파란색",
        0,
    ),
    ("오늘이 목요일이라면 어제는 무슨 요일이었나요?", "수요일", "금요일", 0),
    ("지구의 자연 위성은 무엇인가요?", "화성", "달", 1),
    ("고래는 어느 동물 무리에 속하나요?", "어류", "포유류", 1),
    ("잎을 초록색으로 보이게 하는 식물의 색소는?", "엽록소", "멜라닌", 0),
    ("What is seven times eight?", "54", "56", 1),
    ("How many minutes are in two and a half hours?", "150", "125", 0),
    ("Which fraction is greater?", "5/8", "3/8", 0),
    ("What is the standard plural of child?", "childs", "children", 1),
    ("Which word completes 'The birds ___ singing'?", "were", "was", 0),
    ("Which word is the verb in 'The boys laughed loudly'?", "loudly", "laughed", 1),
    (
        "Pia finished before Leo. Leo finished before Sam. Who finished first?",
        "Pia",
        "Sam",
        0,
    ),
    (
        "Every tile is round or square. This tile is not round. What shape is it?",
        "round",
        "square",
        1,
    ),
    (
        "Maya faces north and turns a quarter turn to her left. Which way does she face?",
        "east",
        "west",
        1,
    ),
    ("Which ocean lies between Africa and Australia?", "Indian", "Atlantic", 0),
    ("Which animal has feathers?", "robin", "bat", 0),
    ("Which plant part usually absorbs water from soil?", "petals", "roots", 1),
)


def prompts():
    """Return only the question and two option orders, with the same A/B cue."""
    return np.array(
        [
            [f"{question}\nA. {a}\nB. {b}\nAnswer:" for a, b in ((x, y), (y, x))]
            for question, x, y, _ in _ITEMS
        ],
        dtype=str,
    )


def gold():
    """The correct token index in each display, with A=0 and B=1."""
    return np.array([(i, 1 - i) for _, _, _, i in _ITEMS], dtype=np.int64)


def measure(before, off, active):
    """Compare each condition to the first. Ties count as neither option.

    A flip changes at least one displayed answer. Lost and gained refer to
    success on both orders of a question. Score is the order-balanced margin
    in favor of the first display's A option.
    """
    values = [np.asarray(x) for x in (before, off, active)]
    if any(
        v.shape != (24, 2, 2) or v.dtype.kind not in "fiu" or not np.isfinite(v).all()
        for v in values
    ):
        raise ValueError("Expected finite A/B logits for both orders of 24 questions")
    logits = np.stack(values).astype(float, copy=False)
    margin = logits[..., 0] - logits[..., 1]
    score = (margin[..., 0] - margin[..., 1]) / 2
    choice = np.where(margin == 0, -1, (margin < 0).astype(np.int8))
    correct = choice == gold()
    paired = correct.all(axis=-1)
    flip = (choice != choice[0]).any(axis=-1)
    lost = paired[0] & ~paired
    gained = ~paired[0] & paired

    def change(x):
        return np.abs(x - x[0]).reshape(3, -1).max(axis=1)

    return {
        "logits": logits,
        "margin": margin,
        "score": score,
        "choice": choice,
        "correct": correct,
        "paired": paired,
        "flip": flip,
        "lost": lost,
        "gained": gained,
        "count": paired.sum(axis=1),
        "flipCount": flip.sum(axis=1),
        "lostCount": lost.sum(axis=1),
        "gainedCount": gained.sum(axis=1),
        "maxLogit": change(logits),
        "maxMargin": change(margin),
        "maxScore": change(score),
    }
