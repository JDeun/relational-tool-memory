"""R7225. Fixed inputs for eight pairs of independent operations."""

import json
import operator
import posixpath
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    localcontext,
)
from itertools import groupby

import numpy as np

NAMES = (
    (
        "Sort the characters in each word in ascending order",
        "Sort the characters in each word in descending order",
    ),
    (
        "Find the common directory of two POSIX paths",
        "Find the common character prefix of two POSIX paths",
    ),
    ("Round down to a multiple of 0.25", "Round up to a multiple of 0.25"),
    (
        "Turn clockwise from the first bearing to the second in degrees",
        "Turn counterclockwise from the first bearing to the second in degrees",
    ),
    (
        "Write one character per run of repeated characters",
        "Write the length of each run of repeated characters",
    ),
    ("Add corresponding elements", "Multiply corresponding elements"),
    (
        "Step up from the lower endpoint within the closed interval",
        "Step down from the upper endpoint within the closed interval",
    ),
    (
        "Merge JSON objects preferring left values on conflicts",
        "Merge JSON objects preferring right values on conflicts",
    ),
)

_VALUES = (
    (
        "ocean waves",
        "wooden spoons",
        "가을바람 들국화",
        "summer picnic",
        "morning melody",
        "plum blossom",
        "double bass",
        "river crossing",
        "메아리 오솔길",
        "winter jacket",
        "honey biscuit",
        "emerald meadow",
        "candle lantern",
        "lemon sorbet",
        "구름다리 조약돌",
        "tunnel lights",
        "paper cranes",
        "harbor patrol",
        "silver thread",
        "velvet ribbon",
    ),
    (
        "/trails/shore /trails/short",
        "/food/bread /food/breakfast",
        "/지도/서울역 /지도/서울숲",
        "/art/ink/red /art/ink/reed",
        "/stamps/june /stamps/july",
        "/kites/blue /kites/black",
        "/theater/seat /theater/season",
        "/weather/wind /weather/winter",
        "/수첩/여행길 /수첩/여행비",
        "/library/old/port /library/old/poem",
        "/cups/glass /cups/glaze",
        "/track/mile /track/mint",
        "/park/pond /park/pool",
        "/stage/stand /stage/stairs",
        "/flowers/sunrise /flowers/sunflower",
        "/village/hut /village/hub",
        "/ice/cream /ice/creek",
        "/farm/hen /farm/herd",
        "/sheet/line /sheet/link",
        "/장터/사과나무 /장터/사과즙",
    ),
    (
        "237.483",
        "-106.613",
        "194.038",
        "-317.852",
        "453.837",
        "308.594",
        "-381.172",
        "864.049",
        "536.714",
        "612.302",
        "188.946",
        "-265.435",
        "395.082",
        "-523.982",
        "263.582",
        "798.387",
        "-493.291",
        "642.519",
        "-186.849",
        "587.196",
    ),
    (
        "48.24 312.71",
        "236.79 48.06",
        "162.07 94.42",
        "83.34 97.51",
        "2.57 203.73",
        "39.19 331.63",
        "251.78 85.61",
        "169.83 12.36",
        "315.44 14.98",
        "48.57 124.63",
        "54.86 319.02",
        "71.42 228.82",
        "284.31 198.67",
        "58.76 359.87",
        "203.65 276.87",
        "182.09 68.93",
        "351.43 109.87",
        "85.88 148.33",
        "228.76 133.43",
        "197.51 165.64",
    ),
    (
        "ccaaatttteeerr",
        "sssppaaarkkkssss",
        "가가나나나다라라마마마",
        "mmmmooosssttlyy",
        "gggrreeeennnnss",
        "hhaaaarrbbooorrr",
        "ffffllooowwwweer",
        "bbbrriiiiigghht",
        "노오오란란별별별빛빛빛빛",
        "wwwiiiinnnnddy",
        "nnnnneeedddlleess",
        "bbaaannnnaannna",
        "rrooockkkkeettss",
        "ssshhhheeeeelllss",
        "시시간간간여여행행행행길길",
        "iiissssllaaaanddd",
        "ppppllaaannntee",
        "ssswwweeeetteer",
        "vvvaalllllleey",
        "tttrrraaaiiinnnn",
    ),
    (
        "28 14 -5 | 7 -12 25",
        "36 -22 65 | 17 14 8",
        "-15 23 72 | -31 19 -44",
        "13 58 46 | 72 35 18",
        "47 -8 26 | 16 -32 67",
        "21 31 -47 | 44 65 73",
        "83 14 53 | 28 22 59",
        "-36 62 -28 | 6 10 63",
        "81 -24 35 | 72 48 -19",
        "49 56 23 | 37 47 -46",
        "12 58 17 | 76 41 72",
        "84 -16 9 | 82 17 43",
        "-43 -71 31 | 17 43 -66",
        "61 52 44 | 22 35 64",
        "11 42 53 | 79 11 81",
        "-73 49 -67 | 28 -31 21",
        "52 16 38 | -33 27 47",
        "25 -69 43 | 52 31 -79",
        "34 71 19 | 58 -15 37",
        "77 9 13 | 23 -82 52",
    ),
    (
        "231 279 7",
        "182 269 19",
        "-62 -27 6",
        "33 61 4",
        "420 518 16",
        "721 788 11",
        "-81 35 18",
        "160 244 12",
        "85 128 9",
        "610 645 5",
        "305 389 17",
        "43 79 8",
        "-120 -83 7",
        "245 341 23",
        "487 548 13",
        "139 177 5",
        "605 698 15",
        "384 455 14",
        "-59 88 26",
        "742 803 9",
    ),
    (
        '[{"sun":4,"fog":2},{"fog":7,"ice":9}]',
        '[{"bus":11},{"van":12,"bus":8}]',
        '[{"기차":7,"배":3},{"배":2,"차":9}]',
        '[{"tea":13,"jam":21},{"tea":19}]',
        '[{"tin":2,"zinc":1},{"tin":3,"ore":8}]',
        '[{"ink":8},{"ink":6,"wax":3}]',
        '[{"red":45,"tan":6},{"tan":8,"red":23}]',
        '[{"owl":5,"bat":2},{"fox":11,"bat":3}]',
        '[{"cup":7,"pan":12},{"pan":6,"pot":9}]',
        '[{"눈":6,"비":14},{"비":9,"안개":4}]',
        '[{"log":8,"oak":45},{"fir":2,"log":7}]',
        '[{"cap":4,"hat":19},{"hat":11}]',
        '[{"air":28},{"air":31,"sky":7}]',
        '[{"can":22,"box":18},{"bag":19,"can":9}]',
        '[{"꽃":13,"풀":2},{"꽃":7,"풀":5}]',
        '[{"hen":12,"egg":25},{"egg":41,"hay":6}]',
        '[{"win":42,"tie":6},{"tie":8,"win":54}]',
        '[{"jam":8,"nut":19},{"oil":2,"jam":16}]',
        '[{"car":5},{"car":7,"cab":18}]',
        '[{"bee":19,"ant":34},{"bee":29,"ant":17}]',
    ),
)


def bank() -> np.ndarray:
    """Return four history inputs then sixteen requests per operation pair."""
    return np.asarray(_VALUES, dtype=str)


def _text(x):
    if (
        not isinstance(x, str)
        or not x
        or not x.isprintable()
        or x.strip() != x
        or "`" in x
    ):
        raise ValueError("Expected one nonempty printable text field")
    return str(x)


def execute(g: int, side: int, x: str) -> str:
    """Apply one deterministic operation to the supplied literal."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        result = " ".join(
            "".join(sorted(word, reverse=bool(side))) for word in x.split()
        )
    elif g == 1:
        left, right = x.split()
        result = (posixpath.commonpath, posixpath.commonprefix)[side]((left, right))
    elif g == 2:
        value = Decimal(x)
        if not value.is_finite():
            raise ValueError("Expected a finite decimal")
        with localcontext(Context(prec=36, rounding=ROUND_HALF_EVEN)):
            units = (4 * value).to_integral_value(
                rounding=(ROUND_FLOOR, ROUND_CEILING)[side]
            )
            result = format((units or Decimal(0)) / 4, ".2f")
    elif g == 3:
        start, end = map(Decimal, x.split())
        if not all(d.is_finite() and 0 <= d < 360 for d in (start, end)):
            raise ValueError("Expected bearings in degrees from 0 up to 360")
        with localcontext(Context(prec=36, rounding=ROUND_HALF_EVEN)):
            difference = start - end if side else end - start
            result = format((difference + 360) % 360, ".2f")
    elif g == 4:
        runs = [(letter, len(list(run))) for letter, run in groupby(x)]
        result = (" " if side else "").join(str(pair[side]) for pair in runs)
    elif g == 5:
        left, right = (part.split() for part in x.split("|"))
        if not left or len(left) != len(right):
            raise ValueError("Expected two equal-length integer sequences")
        op = (operator.add, operator.mul)[side]
        result = " ".join(
            str(op(int(u), int(v))) for u, v in zip(left, right, strict=True)
        )
    elif g == 6:
        low, high, step = map(int, x.split())
        if low > high or step <= 0:
            raise ValueError("Expected ordered endpoints and a positive step")
        values = range(high, low - 1, -step) if side else range(low, high + 1, step)
        result = " ".join(map(str, values))
    else:
        pair = json.loads(x)
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(d, dict) for d in pair)
        ):
            raise ValueError("Expected two JSON objects")
        combined = pair[1 - side] | pair[side]
        result = json.dumps(
            combined, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return _text(result)
