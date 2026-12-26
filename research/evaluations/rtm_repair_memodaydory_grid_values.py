"""Offline grids with input index 4*a + 2*b + c and two settings each."""

import math
from statistics import median_high, median_low

import numpy as np

_BITS = tuple((n >> 2, (n >> 1) & 1, n & 1) for n in range(8))
_SEARCH = tuple(((4, 7, (3, 8)[a], (5, 9)[b]), (4, 7)[c]) for a, b, c in _BITS)
_CLOSE = tuple(
    ((1, 4)[a], (1, 4)[a] + (-1, 1)[c] * (0.0625, 0.25)[b]) for a, b, c in _BITS
)
_DIVIDE = tuple(((7, 14)[a] * (1, -1)[c], (0, 3)[b]) for a, b, c in _BITS)
_MEDIAN = tuple(((2, 6)[a], (3, 7)[b], (4, 8)[c], 5) for a, b, c in _BITS)

SPECS = (
    {
        "name": "numpy.searchsorted(sorted(data), key, side=side)",
        "settings": ("side='left'", "side='right'"),
        "factors": ("data[2]: 0=3, 1=8", "data[3]: 0=5, 1=9", "key: 0=4, 1=7"),
        "inputs": tuple(f"data={data}, key={key}" for data, key in _SEARCH),
        "question": (
            "Is the zero-based insertion index at least 2?",
            "0부터 세는 삽입 위치의 인덱스가 2 이상일까?",
        ),
    },
    {
        "name": "math.isclose(x, y, rel_tol=tol, abs_tol=0)",
        "settings": ("tol=0.06", "tol=0.07"),
        "factors": (
            "x: 0=1, 1=4",
            "abs(y-x): 0=0.0625, 1=0.25",
            "y: 0=below x, 1=above x",
        ),
        "inputs": tuple(f"x={x}, y={y}" for x, y in _CLOSE),
        "question": (
            "Does isclose return True?",
            "isclose가 True를 반환할까?",
        ),
    },
    {
        "name": "divmod(n, d + offset)",
        "settings": ("offset=0", "offset=5"),
        "factors": ("abs(n): 0=7, 1=14", "d: 0=0, 1=3", "n: 0=positive, 1=negative"),
        "inputs": tuple(f"n={n}, d={d}" for n, d in _DIVIDE),
        "question": (
            "Does the call return a remainder of at least 2?",
            "호출 결과에서 나머지가 2 이상일까?",
        ),
    },
    {
        "name": "statistics.median_low or statistics.median_high",
        "settings": ("median_low(data)", "median_high(data)"),
        "factors": ("data[0]: 0=2, 1=6", "data[1]: 0=3, 1=7", "data[2]: 0=4, 1=8"),
        "inputs": tuple(f"data={data}" for data in _MEDIAN),
        "question": (
            "Is the returned value at least 5?",
            "반환값이 5 이상일까?",
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool]:
    if index not in range(4) or sample not in range(8) or setting not in (0, 1):
        raise ValueError("Unknown operation, sample or setting")
    if index == 0:
        data, key = _SEARCH[sample]
        pos = np.searchsorted(sorted(data), key, side=("left", "right")[setting])
        return str(int(pos)), bool(pos >= 2)
    if index == 1:
        x, y = _CLOSE[sample]
        close = math.isclose(x, y, rel_tol=(0.06, 0.07)[setting], abs_tol=0)
        return repr(close), close
    if index == 2:
        n, d = _DIVIDE[sample]
        try:
            result = divmod(n, d + (0, 5)[setting])
        except ZeroDivisionError as exc:
            return type(exc).__name__, False
        return repr(result), result[1] >= 2
    value = (median_low, median_high)[setting](_MEDIAN[sample])
    return repr(value), value >= 5
