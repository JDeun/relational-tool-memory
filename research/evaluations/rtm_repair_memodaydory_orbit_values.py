"""Fixed candidate pools for offline setting interventions."""

import operator
from datetime import date
from fractions import Fraction

import numpy as np

_SUCCESS = ("Will the call succeed?", "호출에 성공할까?")
SPECS = (
    {
        "name": "fractions.Fraction(input).limit_denominator(cap)",
        "settings": ("cap=5", "cap=16"),
        "inputs": ("7/20", "19/60", "9/25", "5/16", "11/30", "1/0"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with a fraction strictly greater than 1/3?",
                "호출에 성공하고 결과가 1/3보다 클까?",
            ),
        ),
    },
    {
        "name": "datetime.date.fromisoformat(input).replace(year=year)",
        "settings": ("year=2023", "year=2024"),
        "inputs": (
            "2020-02-29",
            "2017-07-01",
            "2022-12-31",
            "2016-02-29",
            "2021-03-15",
            "2019-01-06",
        ),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with a Saturday or Sunday date?",
                "호출에 성공하고 결과 날짜가 토요일이나 일요일일까?",
            ),
        ),
    },
    {
        "name": "numpy.arange(int(input)).reshape(rows, -1)",
        "settings": ("rows=3", "rows=2"),
        "inputs": ("4", "6", "9", "11", "12", "16"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with at least four columns?",
                "호출에 성공하고 결과 배열의 열이 4개 이상일까?",
            ),
        ),
    },
    {
        "name": "operator.getitem(input, index)",
        "settings": ("index=-4", "index=2"),
        "inputs": ("R7", "DB8", "v3.1", "A9X27", "ab12CD", "log-2026"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed and return a digit?",
                "호출에 성공하고 숫자 한 글자를 반환할까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    if index not in range(4) or sample not in range(6) or setting not in (0, 1):
        raise ValueError("Unknown tool, sample or setting")
    raw = SPECS[index]["inputs"][sample]
    if index == 0:
        try:
            result = Fraction(raw).limit_denominator((5, 16)[setting])
        except (ValueError, ZeroDivisionError) as exc:
            return type(exc).__name__, False, False
        return str(result), True, result > Fraction(1, 3)
    if index == 1:
        try:
            day = date.fromisoformat(raw).replace(year=(2023, 2024)[setting])
        except ValueError as exc:
            return type(exc).__name__, False, False
        return day.isoformat(), True, day.weekday() >= 5
    if index == 2:
        try:
            array = np.arange(int(raw)).reshape((3, 2)[setting], -1)
        except ValueError as exc:
            return type(exc).__name__, False, False
        return f"shape={array.shape}", True, bool(array.shape[1] >= 4)
    try:
        item = operator.getitem(raw, (-4, 2)[setting])
    except IndexError as exc:
        return type(exc).__name__, False, False
    return repr(item), True, item.isdigit()
