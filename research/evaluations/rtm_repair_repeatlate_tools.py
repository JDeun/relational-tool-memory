"""R7201. New paired operations for an independent transfer panel."""

import operator
import statistics
from collections import Counter
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from itertools import pairwise
from string import ascii_lowercase
from xml.etree import ElementTree

import numpy as np

NAMES = (
    (
        "Keep each character at its first occurrence",
        "Keep each character at its last occurrence",
    ),
    (
        "Sort all matched letters of the two words, counting repeats",
        "Sort all unmatched letters of the two words, counting repeats",
    ),
    ("Read the XML label attribute", "Read the XML element text"),
    (
        "Compute the dot product of the two vectors",
        "Compute the signed determinant of the two vectors",
    ),
    (
        "Compute the population variance to four decimal places",
        "Compute the mean of the squares to four decimal places",
    ),
    (
        "Show the ISO week date as year-week-weekday",
        "Show the ordinal date as year-day of year",
    ),
    (
        "List telephone keypad digits for the letters",
        "List one-based alphabet positions for the letters",
    ),
    (
        "Take the smaller reading in each consecutive pair",
        "Take the larger reading in each consecutive pair",
    ),
)

_VALUES = (
    (
        "tangerine",
        "buttercup",
        "개나리개울가",
        "pistachio",
        "amphitheater",
        "bluebells",
        "abracadabra",
        "tortoiseshell",
        "다람쥐와다람새",
        "windshield",
        "bookkeeper",
        "toothbrush",
        "sunglasses",
        "mississippi",
        "한강과북한강",
        "caterpillar",
        "rollercoaster",
        "paperclip",
        "blackberry",
        "crossroads",
    ),
    (
        "sandalwood woodland",
        "cabinet banquet",
        "harvest weather",
        "rosemary memory",
        "seashore horseshoe",
        "expression impression",
        "cassette staircase",
        "broccoli cobalt",
        "cartwheel waterfall",
        "lantern eternal",
        "carousel sculpture",
        "almanac calendar",
        "aquarium marigold",
        "thimble timber",
        "hedgehog highland",
        "tropical vertical",
        "magnetic mechanic",
        "painting printing",
        "skylight twilight",
        "thunder hunter",
    ),
    (
        '<item label="pine cone">amber leaf</item>',
        '<bay label="low tide">rising moon</bay>',
        '<memo label="달맞이길">산책로</memo>',
        '<city label="Lima">Cusco</city>',
        '<part label="B-34">F-78</part>',
        '<title label="Blue &amp; White">Sea &amp; Sky</title>',
        '<room label="west tower">east annex</room>',
        '<note label="장미꽃">백합꽃</note>',
        '<course label="Geometry">Algebra</course>',
        '<pair label="tea cup">soup bowl</pair>',
        '<town label="Avignon">Annecy</town>',
        '<tile label="rose gold">silver gray</tile>',
        '<train label="K-771">W-992</train>',
        '<farm label="대나무숲">버드나무</farm>',
        '<unit label="litre">gallon</unit>',
        '<book label="Hills &amp; Valleys">Rivers &amp; Lakes</book>',
        '<seat label="17B">28F</seat>',
        '<fruit label="kiwi fruit">star fruit</fruit>',
        '<tool label="hand drill">screw press</tool>',
        '<cafe label="주말브런치">평일점심</cafe>',
    ),
    (
        "313 219 | 508 -912",
        "779 -403 | 681 551",
        "-274 682 | 815 147",
        "938 282 | -347 635",
        "174 -252 | 831 -466",
        "495 884 | 231 516",
        "-526 -359 | 668 807",
        "-707 639 | -451 782",
        "641 184 | 228 -945",
        "730 -153 | 943 221",
        "293 582 | -753 559",
        "369 752 | 192 816",
        "-638 458 | 681 -937",
        "564 -846 | -377 -681",
        "172 913 | 612 527",
        "-437 349 | 831 657",
        "936 536 | 726 -185",
        "-336 -592 | -716 573",
        "237 825 | 264 723",
        "518 -776 | 407 -621",
    ),
    (
        "6.1 5.8 3.4 8.6",
        "8.4 -4.2 1.5 6.6",
        "42.3 51.2 38.9 19.4",
        "-3.7 -1.4 0.7 2.3",
        "13.1 2.8 7.6 5.2",
        "10.2 17.6 12.7 15.4",
        "92.3 75.6 83.4 74.8",
        "4.4 7.2 8.6 9.2",
        "-7.3 2.1 8.7 -5.2",
        "23.4 15.8 21.5 19.2",
        "12.3 14.7 6.8 11.1",
        "-8.3 -15.6 -10.7 -2.1",
        "65.4 35.7 51.3 46.6",
        "44.9 54.3 62.8 57.2",
        "22.5 18.9 34.7 12.4",
        "1.6 -2.5 11.4 5.7",
        "37.9 55.8 14.4 29.2",
        "17.1 -1.4 11.3 3.4",
        "69.3 82.5 91.8 72.6",
        "-15.3 19.2 11.8 -4.8",
    ),
    (
        "1996-02-29",
        "2003-05-18",
        "2010-01-01",
        "2033-07-22",
        "1984-12-31",
        "2007-09-21",
        "2036-03-14",
        "1977-04-25",
        "2013-11-17",
        "2045-10-02",
        "1998-08-11",
        "2000-01-02",
        "2021-06-29",
        "2038-01-16",
        "1988-09-23",
        "1991-04-12",
        "2040-12-31",
        "2017-03-02",
        "2051-07-09",
        "1981-05-27",
    ),
    (
        "orchid",
        "valley",
        "apricot",
        "garlic",
        "teapot",
        "canyon",
        "velour",
        "jigsaw",
        "puzzle",
        "kettle",
        "muffin",
        "timberline",
        "plover",
        "jetty",
        "zephyr",
        "quartz",
        "sprout",
        "noodle",
        "market",
        "violet",
    ),
    (
        "83 27 72 44 63",
        "64 31 26 75 89",
        "-65 24 17 52 -43",
        "71 28 34 91 12",
        "93 78 22 41 30",
        "65 57 71 74 82",
        "-54 -32 64 74 25",
        "25 42 47 18 73",
        "31 29 87 76 49",
        "16 46 59 25 82",
        "83 -76 11 65 -31",
        "45 61 95 74 27",
        "57 38 72 14 53",
        "84 37 65 59 61",
        "73 95 19 28 42",
        "-35 -42 -68 -54 -25",
        "34 56 82 94 19",
        "91 38 67 48 23",
        "66 75 43 54 98",
        "46 93 87 37 61",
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
    """Evaluate either operation directly on the supplied input."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        result = (
            "".join(dict.fromkeys(x[::-1]))[::-1] if side else "".join(dict.fromkeys(x))
        )
    elif g == 1:
        left, right = map(Counter, x.split())
        letters = (left - right) + (right - left) if side else left & right
        result = "".join(sorted(letters.elements()))
    elif g == 2:
        try:
            node = ElementTree.fromstring(x)
        except ElementTree.ParseError as exc:
            raise ValueError("Invalid XML element") from exc
        if len(node) or not node.text or not node.get("label"):
            raise ValueError("Expected a labeled XML element with plain text")
        result = node.text if side else node.attrib["label"]
    elif g == 3:
        left, right = x.split("|")
        a, b = map(int, left.split())
        c, d = map(int, right.split())
        result = str(a * d - b * c if side else a * c + b * d)
    elif g == 4:
        values = [Decimal(n) for n in x.split()]
        if not values or not all(n.is_finite() for n in values):
            raise ValueError("Expected finite measurements")
        with localcontext(Context(prec=36, rounding=ROUND_HALF_EVEN)):
            value = (
                statistics.mean(n * n for n in values)
                if side
                else statistics.pvariance(values)
            )
            result = format(value, ".4f")
    elif g == 5:
        day = date.fromisoformat(x)
        if side:
            ordinal = (day - date(day.year, 1, 1)).days + 1
            result = f"{day.year:04d}-{ordinal:03d}"
        else:
            year, week, weekday = day.isocalendar()
            result = f"{year:04d}-{week:02d}-{weekday}"
    elif g == 6:
        if not x.isascii() or not x.isalpha():
            raise ValueError("Expected ASCII letters")
        digits = "22233344455566677778889999"
        positions = [ascii_lowercase.index(c) for c in x.lower()]
        result = " ".join(str(i + 1) if side else digits[i] for i in positions)
    else:
        readings = list(map(int, x.split()))
        if len(readings) < 2:
            raise ValueError("Expected consecutive readings")
        result = " ".join(str((min, max)[side](pair)) for pair in pairwise(readings))
    return _text(result)
