"""R7324. Seeded offline operations with matched output formats and directions."""

import operator
import re
from collections import Counter
from itertools import pairwise
from random import Random
from unicodedata import normalize

import numpy as np

NAMES = (
    (
        "List one-based positions where the binary signal changes to 1, using two digits",
        "List one-based positions where the binary signal changes to 0, using two digits",
    ),
    (
        "Charge per started 100 g of actual weight (grams, three lengths in cm, cents per unit)",
        "Charge per started 100 g of volume weight at 5 cm³/g (grams, three lengths in cm, cents per unit)",
    ),
    (
        "Find the triangle centroid, rounding each coordinate to nearest integer, halves up",
        "Find the center of the axis-aligned bounding box, rounding each coordinate to nearest integer, halves up",
    ),
    (
        "Compute total flying time in minutes (depart, land, depart, land in UTC on one date)",
        "Compute connection wait in minutes (depart, land, depart, land in UTC on one date)",
    ),
    ("List row sums from top to bottom", "List column sums from left to right"),
    (
        "Price a withdrawal oldest stock first (units|quantity@cents lots oldest to newest)",
        "Price a withdrawal newest stock first (units|quantity@cents lots oldest to newest)",
    ),
    (
        "Extract initial consonants from Hangul syllables as compatibility jamo, omitting spaces",
        "Extract final consonants from Hangul syllables as compatibility jamo, omitting spaces",
    ),
    (
        "Find the destination ranked first by the most voters (ranked ballots separated by vertical bars)",
        "Find the destination ranked last by the most voters (ranked ballots separated by vertical bars)",
    ),
)

_INITIAL = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_FINAL = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


class _Ambiguous(ValueError):
    """A candidate for which the operation is undefined."""


def _center(text, side):
    points = [tuple(map(int, item.split(","))) for item in text.split()]
    if len(points) != 3 or any(len(p) != 2 for p in points):
        raise ValueError("Expected three x,y points")
    (a, b), (c, d), (e, f) = points
    if (c - a) * (f - b) == (d - b) * (e - a):
        raise _Ambiguous("Degenerate triangle")
    result = []
    for axis in zip(*points, strict=True):
        total, n = (min(axis) + max(axis), 2) if side else (sum(axis), 3)
        result.append(str((2 * total + n) // (2 * n)))
    return ",".join(result)


def _withdraw(text, side):
    units, lots = text.split("|")
    need = int(units)
    stock = [tuple(map(int, lot.split("@"))) for lot in lots.split()]
    if need <= 0 or any(len(pair) != 2 or min(pair) <= 0 for pair in stock):
        raise ValueError("Expected positive quantities and prices")
    cost = 0
    for qty, price in reversed(stock) if side else stock:
        used = min(qty, need)
        cost += used * price
        need -= used
    if need:
        raise ValueError("Not enough stock")
    return f"{cost} cents"


def _vote(text, side):
    ballots = [row.split() for row in text.split("|")]
    choices = set(ballots[0])
    if len(choices) < 2 or any(
        len(row) != len(choices) or set(row) != choices for row in ballots
    ):
        raise ValueError("Expected each destination once per ballot")
    counts = Counter(row[-1 if side else 0] for row in ballots)
    winner, count = counts.most_common(1)[0]
    if list(counts.values()).count(count) != 1:
        raise _Ambiguous("Tied vote")
    return winner


def execute(g: int, side: int, x: str) -> str:
    """Run the operation for arbitrary inputs, independently of panel sampling."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    if (
        not isinstance(x, str)
        or not x
        or x.strip() != x
        or not x.isprintable()
        or chr(96) in x
        or " -> " in x
    ):
        raise ValueError("Invalid input literal")
    x = str(x)
    if g == 0:
        if len(x) > 99 or set(x) - set("01"):
            raise ValueError("Expected at most 99 binary samples")
        edges = [
            f"{i:02d}"
            for i, (a, b) in enumerate(pairwise(x), 2)
            if a != b and int(a) == side
        ]
        if not edges:
            raise ValueError("No such transition")
        return " ".join(edges)
    if g == 1:
        mass, w, h, d, rate = map(int, x.split())
        if min(mass, w, h, d, rate) <= 0:
            raise ValueError("Expected positive weight, lengths and rate")
        units = (w * h * d + 499) // 500 if side else (mass + 99) // 100
        return f"{units * rate} cents"
    if g == 2:
        return _center(x, side)
    if g == 3:
        times = []
        for value in x.split():
            if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
                raise ValueError("Expected 24-hour HH:MM")
            times.append(60 * int(value[:2]) + int(value[3:]))
        if len(times) != 4 or any(a >= b for a, b in pairwise(times)):
            raise ValueError("Expected four increasing times")
        takeoff, arrival, next_flight, landing = times
        wait = next_flight - arrival
        return f"{wait if side else landing - takeoff - wait} min"
    if g == 4:
        rows = [list(map(int, row.split())) for row in x.split("|")]
        if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Expected a rectangular table")
        groups = zip(*rows, strict=True) if side else rows
        return " ".join(str(sum(values)) for values in groups)
    if g == 5:
        return _withdraw(x, side)
    if g == 6:
        codes = [ord(s) - ord("가") for s in x if s != " "]
        if not all(0 <= c < 11172 and c % 28 for c in codes):
            raise ValueError("Expected Hangul syllables with final consonants")
        return "".join(_FINAL[c % 28] if side else _INITIAL[c // 588] for c in codes)
    return _vote(x, side)


SEED = 7324
_WORDS = (
    "강산 감정 결심 공연 공책 관광 금속 공장 남산 단풍 달빛 동물 등산 명절 문장 "
    "발전 방식 방송 별빛 본문 산책 설명 성적 신발 실험 음악 음절 정답 질문 창문 한글 학생 행복"
)
_CITIES = (
    "서울 부산 대구 인천 광주 대전 울산 세종 수원 용인 고양 성남 화성 안양 부천 평택 "
    "안산 파주 김포 의왕 구리 하남 광명 이천 군포 양주 오산 포천 여주 안성 시흥 과천 "
    "원주 춘천 강릉 동해 속초 삼척 태백 청주 충주 제천 천안 아산 공주 보령 서산 논산 "
    "계룡 당진 전주 익산 군산 정읍 남원 김제 목포 여수 순천 광양 나주 안동 포항 경주 "
    "구미 김천 문경 영주 영천 상주 경산 창원 김해 양산 거제 진주 밀양 통영 사천 제주"
)


def _candidate(g, rng):
    draw = rng.randint
    if g == 0:
        lengths = [draw(1, 6) for _ in range(9)]
        bit = draw(0, 1)
        return "".join(str((bit + j) % 2) * n for j, n in enumerate(lengths))
    if g == 1:
        return f"{draw(1000, 15000)} {draw(15, 45)} {draw(15, 45)} {draw(15, 45)} {draw(15, 45)}"
    if g == 2:
        return " ".join(f"{draw(100, 900)},{draw(100, 900)}" for _ in range(3))
    if g == 3:
        times = [draw(0, 300)]
        for low, high in ((45, 240), (90, 480), (45, 240)):
            times.append(times[-1] + draw(low, high))
        return " ".join(f"{t // 60:02d}:{t % 60:02d}" for t in times)
    if g == 4:
        return "|".join(" ".join(str(draw(35, 99)) for _ in range(3)) for _ in range(3))
    if g == 5:
        lots = " ".join(f"{draw(10, 29)}@{draw(100, 500)}" for _ in range(4))
        return f"{draw(30, 39)}|{lots}"
    if g == 6:
        return " ".join(rng.sample(_WORDS.split(), 3))
    cities = rng.sample(_CITIES.split(), 3)
    return "|".join(" ".join(rng.sample(cities, 3)) for _ in range(5))


def bank() -> np.ndarray:
    """Draw four history and sixteen request inputs before the separate role shuffle."""
    rng = Random(SEED)
    seen = set()
    rows = []
    for g in range(len(NAMES)):
        # One of each direction within each language's two history inputs.
        directions = (
            rng.sample([0, 1], 2) + rng.sample([0, 1], 2) + rng.sample([0, 1] * 8, 16)
        )
        row = []
        for ascending in directions:
            for _ in range(1000):
                x = _candidate(g, rng)
                try:
                    a, b = execute(g, 0, x), execute(g, 1, x)
                except _Ambiguous:
                    # Skip tied ballots and degenerate triangles.
                    continue
                if (a < b) != ascending or len(a) != len(b):
                    continue
                if sum(map(str.isdigit, a)) != sum(map(str.isdigit, b)):
                    continue
                keys = {
                    "".join(normalize("NFC", s).casefold().split()) for s in (x, a, b)
                }
                if len(keys) == 3 and keys.isdisjoint(seen):
                    seen.update(keys)
                    row.append(x)
                    break
            else:
                raise RuntimeError("Failed to construct balanced panel")
        rows.append(row)
    return np.asarray(rows, dtype=str)
