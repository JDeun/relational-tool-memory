"""R7168. Eight deterministic operation pairs on unassigned literal inputs."""

import json
import operator
import re
from datetime import date, timedelta
from urllib.parse import parse_qs

import numpy as np

NAMES = (
    (
        "Swap adjacent pairs of letters starting at the left end",
        "Swap adjacent pairs of letters starting at the right end",
    ),
    (
        "List JSON keys in increasing order of their values",
        "List JSON keys in decreasing order of their values",
    ),
    (
        "Find the Friday strictly before the date",
        "Find the Friday strictly after the date",
    ),
    ("Decode the first via query value", "Decode the last via query value"),
    (
        "Find the Manhattan distance between two points",
        "Find the Chebyshev distance between two points",
    ),
    (
        "Sum the numbers with weights 1, 2, ... from the left",
        "Sum the numbers with weights 1, 2, ... from the right",
    ),
    (
        "Reverse only the vowels (a, e, i, o, u) in place",
        "Reverse only the consonants in place",
    ),
    (
        "List the words inside parentheses in original order",
        "List the words outside parentheses in original order",
    ),
)

_VALUES = (
    (
        "catalog",
        "pencils",
        "강변산책로",
        "violetsky",
        "tulip",
        "gateway",
        "riverbank",
        "다람쥐공원",
        "ash",
        "cardboard",
        "lobster",
        "notebooks",
        "winterfog",
        "새벽기차역",
        "grove",
        "timetable",
        "saffron",
        "petal",
        "passenger",
        "물결무늬천",
    ),
    (
        '{"owl":17,"lynx":4,"ant":22}',
        '{"lime":8,"fig":12,"kiwi":3,"plum":9}',
        '{"동":21,"서":-3,"남":16,"북":2}',
        '{"iron":14,"tin":6,"zinc":33}',
        '{"oak":73,"birch":31,"elm":48,"ash":10}',
        '{"reef":4,"sand":9,"tide":-2}',
        '{"bass":50,"drum":31,"flute":44}',
        '{"icy":13,"cool":27,"mild":6,"hot":21}',
        '{"서울":2,"대전":9,"순천":4}',
        '{"iris":-1,"rose":-4,"lily":5}',
        '{"arch":70,"tile":18,"beam":64,"rail":26}',
        '{"dot":7,"dash":12,"line":2}',
        '{"ink":46,"chalk":15,"dye":23,"oil":37}',
        '{"pie":55,"bun":71,"loaf":19}',
        '{"silk":8,"linen":-6,"wool":1}',
        '{"도":9,"레":2,"미":4,"솔":7}',
        '{"echo":0,"hum":5,"buzz":-10}',
        '{"jet":11,"ship":7,"van":30,"bike":3}',
        '{"bow":15,"stern":55,"mast":35}',
        '{"ruby":23,"jade":6,"opal":18,"onyx":40}',
    ),
    (
        "1991-01-02",
        "2034-02-10",
        "1976-02-29",
        "2012-09-17",
        "1984-11-23",
        "2048-12-31",
        "2016-03-01",
        "1965-07-14",
        "2039-03-27",
        "1997-08-19",
        "1953-05-29",
        "2029-10-16",
        "2073-05-12",
        "1987-12-26",
        "2005-06-03",
        "2050-07-10",
        "1968-04-04",
        "2018-09-30",
        "2009-01-01",
        "2044-08-31",
    ),
    (
        "via=Lake+Wren&via=Reed%20Hill",
        "k=3&via=Port%2BWest&via=Oak+Ferry",
        "via=여울+정원&line=5&via=구름+문",
        "via=East%2FNorth&via=Centre&via=Pier+Six",
        "line=red&via=Old+Mint&via=Fox%26Hare",
        "via=Rue+Verte&stop=2&via=Pont+Neuf",
        "via=Cliff%20Bay&via=Caf%C3%A9+Azul",
        "via=Hill%23Nine&via=Sun+Dock&k=7",
        "via=Sugar+Maple&via=Rye%2BMill&via=Ink+Well",
        "zone=W&via=Wood%2FStone&via=Elk+Way",
        "via=유리+온실&via=노을+마당",
        "via=Orchard+Gate&line=7&via=Vine%20Park",
        "via=Brass%26Bell&via=Kite+Peak",
        "via=Lime+Pond&via=Ford&via=Star%20Bluff",
        "line=3&via=Stone+House&via=Dry%2FCreek",
        "via=Silver+Marsh&via=Bee+Bridge&mode=tram",
        "via=Buena+Vista&flag=x&via=Agua+Clara",
        "via=Oak%2BSwan&via=낮은+담",
        "via=Opal+Mews&via=Red%20Lantern",
        "via=Tulip%20Yard&via=Frost&via=Tea+Fields",
    ),
    (
        "-7418,1504;9653,-3705",
        "2157,-9874;-6303,4685",
        "-3581,-6195;4538,2270",
        "9406,1383;586,-9731",
        "4829,6285;-5348,1766",
        "-3016,7809;6527,-8162",
        "7154,-8151;-5533,-1128",
        "1995,9642;-2681,-4739",
        "-2268,6437;4150,-2459",
        "5311,-2706;-8148,2090",
        "843,633;-9327,-1716",
        "-9274,-8395;7027,1148",
        "-7018,2259;4852,9218",
        "7014,1036;-3695,-4793",
        "5173,8910;-6639,-6124",
        "-1024,7669;4455,-9768",
        "2133,-1850;-8651,5548",
        "8341,4337;-7975,8966",
        "-1548,-6732;-7541,8243",
        "5386,-9462;1115,6329",
    ),
    (
        "241 956 378 658",
        "819 526 -174 943 613",
        "1297 702 457",
        "-637 590 182 783 404 964",
        "383 431 590 844 902",
        "790 -245 653 699",
        "124 997 504 327 810 638",
        "778 1456 990",
        "308 -351 904 502 491",
        "969 368 801 311",
        "691 944 -259 760 417 201",
        "1188 541 924 315",
        "896 289 422 978 -134",
        "407 689 512 951 738",
        "1608 1379 233",
        "844 659 -281 715 392 667",
        "721 370 678 -133",
        "713 430 1198 890",
        "160 311 298 816 921 653",
        "677 -107 369 704 863",
    ),
    (
        "telescope",
        "magnolia",
        "parachute",
        "dominoes",
        "marigold",
        "computer",
        "flamingo",
        "mountain",
        "lantern",
        "pavement",
        "triangle",
        "duplicate",
        "woodland",
        "dinosaur",
        "periscope",
        "harmonica",
        "october",
        "mushroom",
        "bluebird",
        "coriander",
    ),
    (
        "bright (quiet) stone (shore)",
        "(walnut) cedar (sparrow) meadow",
        "작은 (푸른) 창문 (호수) 너머",
        "(maple) (sprout) gentle hills",
        "silver grass (paper) (kite)",
        "(linen) soft (canvas) resting (fold)",
        "pine (berry) moon (shade) lamp",
        "(이른) 따뜻한 (아침) 바람",
        "rapid (cloud) (valley) current",
        "(quiet) roads gather (snow)",
        "velvet (dream) theatre (bridge)",
        "(island) (coffee) deep blue (sky)",
        "천천히 (별빛) 오래 (파도) 걷기",
        "(stone) climbing ivy (wall)",
        "dusty (sunset) green (glass)",
        "open (garden) (bells) book",
        "(canyon) amber (rose) letters",
        "rain (shell) sound (clay) (cup)",
        "(linen) golden (leaf) harvest (river)",
        "summer (little) market (mirror)",
    ),
)


def bank() -> np.ndarray:
    """Four historical inputs and sixteen unassigned follow-ups per operation pair."""
    return np.asarray(_VALUES, dtype=str)


def _text(x):
    if (
        not isinstance(x, str)
        or not x
        or not x.isprintable()
        or x != x.strip()
        or "`" in x
    ):
        raise ValueError("Expected a nonempty printable text field")
    return str(x)


def execute(g: int, side: int, x: str) -> str:
    """Evaluate one operation directly from a literal without external state."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        if len(x) < 3 or len(x) % 2 != 1:
            raise ValueError("Expected an odd number of characters")
        chars = list(x)
        for i in range(side, len(x) - 1, 2):
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        result = "".join(chars)
    elif g == 1:
        values = json.loads(x)
        if (
            not isinstance(values, dict)
            or len(values) < 2
            or not all(type(n) is int for n in values.values())
            or len(set(values.values())) != len(values)
        ):
            raise ValueError("Expected distinct integer values in a JSON object")
        result = " ".join(sorted(values, key=values.__getitem__, reverse=bool(side)))
    elif g == 2:
        day = date.fromisoformat(x)
        step = 1 if side else -1
        days = (step * (4 - day.weekday())) % 7 or 7
        result = (day + timedelta(days=step * days)).isoformat()
    elif g == 3:
        route = parse_qs(
            x, keep_blank_values=True, strict_parsing=True, errors="strict"
        ).get("via", [])
        if len(route) < 2 or not all(route):
            raise ValueError("Expected at least two nonempty via values")
        result = route[-1 if side else 0]
    elif g == 4:
        first, last = x.split(";")
        a, b = map(int, first.split(","))
        c, d = map(int, last.split(","))
        result = str((sum, max)[side]((abs(a - c), abs(b - d))))
    elif g == 5:
        sequence = list(map(int, x.split()))
        if len(sequence) < 2:
            raise ValueError("Expected a sequence of integers")
        if side:
            sequence.reverse()
        result = str(sum(i * n for i, n in enumerate(sequence, 1)))
    elif g == 6:
        if not x.isascii() or not x.isalpha():
            raise ValueError("Expected an English word")
        selected = [i for i, c in enumerate(x.lower()) if (c in "aeiou") != side]
        chars = list(x)
        for i, j in zip(selected, reversed(selected), strict=True):
            chars[i] = x[j]
        result = "".join(chars)
    else:
        words = []
        for token in x.split():
            match = re.fullmatch(r"\((\w+)\)|(\w+)", token)
            if not match:
                raise ValueError("Expected single words with optional parentheses")
            if word := match.group(1 + side):
                words.append(word)
        result = " ".join(words)
    return _text(result)
