"""R7186. Eight deterministic operations with two alternatives per input."""

import json
import operator
import struct
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from difflib import SequenceMatcher
from fractions import Fraction

import numpy as np

NAMES = (
    (
        "Reverse the letters within each three-letter block",
        "Reverse the order of three-letter blocks",
    ),
    (
        "Read the main diagonal from the top left",
        "Read the opposite diagonal from the top right",
    ),
    (
        "Return the number closest to zero",
        "Return the number farthest from zero",
    ),
    ("Add the two fractions", "Subtract the second fraction from the first"),
    (
        "Convert Celsius to Fahrenheit with two decimal places",
        "Convert Fahrenheit to Celsius with two decimal places",
    ),
    (
        "List the first elements of the JSON pairs in order",
        "List the second elements of the JSON pairs in order",
    ),
    (
        "List words removed from the original phrase",
        "List words added to the revised phrase",
    ),
    (
        "Read two signed 16-bit integers in big-endian order",
        "Read two signed 16-bit integers in little-endian order",
    ),
)

_VALUES = (
    (
        "bluefinch",
        "redplanet",
        "은하수도서관",
        "pocket",
        "marble",
        "longshore",
        "강아지놀이터",
        "pineapple",
        "velvet",
        "greenwood",
        "moonlight",
        "frozen",
        "keyboards",
        "copper",
        "별자리관측소",
        "windmills",
        "submarine",
        "topazring",
        "breeze",
        "waterfall",
    ),
    (
        "gull/star/coal/oven",
        "foam/reed/clip/ward",
        "모래시계/파도소리/지평선길/여름바다",
        "q7jp/9tzw/2b36/ak48",
        "moss/lark/pine/roam",
        "song/glow/silk/bird",
        "rains/clear/beach/shell/chalk",
        "town/city/berg/dune",
        "east/axis/west/pole",
        "풀잎향기/해질무렵/가을산책/새벽하늘",
        "five/nine/zero/seal",
        "kite/bees/snow/leaf",
        "broom/clean/olive/dusty/scoop",
        "rice/salt/ruby/pear",
        "9apr/15jr/62sk/47mb",
        "harp/tone/tuba/alto",
        "서쪽하늘/밤의기차/나무그늘/바람소리",
        "whale/ocean/tiger/ember/river",
        "root/dock/path/stem",
        "swan/duck/lion/hare",
    ),
    (
        "-13.062 21.934 8.287 -10.561",
        "6.741 -9.493 3.912 -2.463",
        "4.275 -1.352 15.894 24.367",
        "-8.014 -11.627 -6.319 7.103",
        "35.091 -20.778 11.093 19.235",
        "8.321 -4.562 9.873 7.285",
        "-40.196 33.514 21.867 -29.368",
        "3.031 6.182 -8.476 5.257",
        "-2.153 4.862 -6.407 5.142",
        "12.489 -5.117 9.365 6.783",
        "18.437 21.782 -19.962 15.398",
        "-9.527 7.431 -14.906 3.654",
        "16.713 -28.621 -11.248 22.063",
        "9.952 6.072 13.843 -18.925",
        "-30.182 -11.808 43.794 26.116",
        "14.972 -18.425 8.946 10.027",
        "1.504 7.961 -4.586 -3.716",
        "-11.035 20.516 -19.709 17.162",
        "-17.651 26.074 9.618 -13.042",
        "9.215 -17.034 -2.671 11.497",
    ),
    (
        "14/17 5/13",
        "7/11 -4/19",
        "6/23 7/29",
        "22/31 8/17",
        "-7/13 4/23",
        "19/21 3/11",
        "11/19 -8/37",
        "16/27 5/31",
        "23/37 9/13",
        "15/28 6/17",
        "22/29 -3/23",
        "-12/17 8/19",
        "5/16 10/31",
        "37/43 19/25",
        "17/33 4/29",
        "11/23 7/32",
        "-8/11 -3/41",
        "39/47 17/26",
        "21/34 13/27",
        "25/39 -8/31",
    ),
    (
        "41.762",
        "113.079",
        "-26.841",
        "77.633",
        "58.475",
        "-54.693",
        "104.863",
        "162.924",
        "25.467",
        "-8.638",
        "149.412",
        "35.972",
        "-11.728",
        "127.364",
        "96.251",
        "50.823",
        "214.654",
        "-72.584",
        "68.937",
        "187.163",
    ),
    (
        '[["reef","fog"],["fish","mist"],["pool","dew"]]',
        '[["lark","finch"],["fern","moss"]]',
        '[["봄빛","은빛"],["가을","하늘"],["들판","호수"]]',
        '[["wet","dry"],["soft","hard"],["low","high"]]',
        '[["pear","walnut"],["nut","plum"],["fig","pine"]]',
        '[["brass","iron"],["flute","horn"]]',
        '[["눈꽃","우산"],["장갑","장화"]]',
        '[["jet","van"],["hub","park"],["road","trail"]]',
        '[["deck","yard"],["roof","porch"]]',
        '[["rain","dust"],["sleet","sand"],["ash","salt"]]',
        '[["tulip","fern"],["rose","ivy"]]',
        '[["tin","clay"],["ore","tile"],["glass","sand"]]',
        '[["노을","아침"],["나무","기차"],["역","창문"]]',
        '[["dawn","noon"],["light","shade"]]',
        '[["hare","wolf"],["mouse","cat"],["kite","hawk"]]',
        '[["book","desk"],["pen","paper"]]',
        '[["pear","grape"],["plum","apple"]]',
        '[["ice","lake"],["rock","hill"],["fern","dale"]]',
        '[["owl","crow"],["birch","oak"]]',
        '[["north","east"],["grove","square"]]',
    ),
    (
        "soft rain at noon | quiet wind at dusk",
        "green hills by water | steep cliffs by sunset",
        "푸른 숲을 걷다 | 붉은 길을 걷다",
        "the ivory door opens | the wooden gate opens",
        "tea near the front desk | milk near the back porch",
        "ride a slow train | board a fast ferry",
        "read old paper notes | read two silver maps",
        "yellow moon in spring | white sun in summer",
        "다섯 개의 작은 돌 | 두 개의 커다란 꽃",
        "birds on cold stone | mice on warm sand",
        "bright cups for tea | copper pans for rice",
        "come early this Monday | return late this Friday",
        "오늘 강가에서 놀자 | 내일 들판에서 놀자",
        "red kite flies west | green plane flies east",
        "we sent blue flowers | we found tiny shells",
        "keep the round box | bring the empty jar",
        "round table and chairs | wide bench and stools",
        "half a loaf of bread | share a bowl of soup",
        "walk past the old oak | rest under the tall fir",
        "new stars above hills | clear sky above fields",
    ),
    (
        "0A B3 5D E1",
        "F4 2A C8 9B",
        "8E 01 A4 17",
        "45 7C 33 6D",
        "B1 31 1A 09",
        "7F 62 8D EF",
        "5B D8 6C 13",
        "10 36 7A 47",
        "31 4F 45 EE",
        "9A FC 75 25",
        "FE DA D3 3C",
        "52 9E B6 8A",
        "BC 26 FF 87",
        "A5 4A 81 1C",
        "23 7B E1 A4",
        "69 0F D2 72",
        "35 C2 8A EB",
        "97 37 19 C0",
        "86 74 BC 13",
        "27 BA E5 10",
    ),
)


def bank() -> np.ndarray:
    """Return four historical and sixteen follow-up inputs per operation pair."""
    return np.asarray(_VALUES, dtype=str)


def _text(value):
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or value.strip() != value
        or "`" in value
    ):
        raise ValueError("Expected one nonempty printable text field")
    return str(value)


def execute(g: int, side: int, x: str) -> str:
    """Compute a response using only the supplied literal and operation."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        if len(x) % 3:
            raise ValueError("Expected complete three-letter blocks")
        blocks = [x[i : i + 3] for i in range(0, len(x), 3)]
        result = "".join(reversed(blocks) if side else (word[::-1] for word in blocks))
    elif g == 1:
        rows = x.split("/")
        if any(len(row) != len(rows) for row in rows):
            raise ValueError("Expected a square character grid")
        result = "".join(row[-i - 1 if side else i] for i, row in enumerate(rows))
    elif g == 2:
        values = [Decimal(n) for n in x.split()]
        if len(values) < 2 or not all(n.is_finite() for n in values):
            raise ValueError("Expected finite decimal values")
        result = str((min, max)[side](values, key=Decimal.copy_abs))
    elif g == 3:
        a, b = map(Fraction, x.split())
        result = str(a - b if side else a + b)
    elif g == 4:
        t = Decimal(x)
        if not t.is_finite():
            raise ValueError("Expected a finite temperature")
        with localcontext(Context(prec=36, rounding=ROUND_HALF_EVEN)):
            converted = (t - 32) * 5 / 9 if side else t * 9 / 5 + 32
            result = format(converted, ".2f")
    elif g == 5:
        pairs = json.loads(x)
        if not isinstance(pairs, list) or not all(
            isinstance(row, list)
            and len(row) == 2
            and all(isinstance(a, str) for a in row)
            for row in pairs
        ):
            raise ValueError("Expected JSON pairs of strings")
        result = " ".join(row[side] for row in pairs)
    elif g == 6:
        before, after = (part.split() for part in x.split("|"))
        changes = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        result = " ".join(
            word
            for tag, i, j, a, b in changes
            if tag != "equal"
            for word in (after[a:b] if side else before[i:j])
        )
    else:
        payload = bytes.fromhex(x)
        if len(payload) != 4:
            raise ValueError("Expected four bytes")
        numbers = struct.unpack(("<hh" if side else ">hh"), payload)
        result = " ".join(map(str, numbers))
    return _text(result)
