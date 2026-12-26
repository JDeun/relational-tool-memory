"""R7270. Fresh offline operation pairs and requests for both display orders."""

import calendar
import csv
import json
import operator
import re
from datetime import date
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from itertools import accumulate, chain, pairwise
from unicodedata import combining, normalize

import numpy as np

NAMES = (
    ("Read the first field in a CSV row", "Read the last field in a CSV row"),
    ("List cumulative sums", "List changes from the previous value, starting at zero"),
    (
        "Find the first Monday-to-Friday date of the month",
        "Find the last Monday-to-Friday date of the month",
    ),
    (
        "Write the integer in octal with a 0o prefix",
        "Write the integer in hexadecimal with a 0x prefix",
    ),
    ("Flatten the matrix by rows", "Flatten the matrix by columns"),
    (
        "Remove combining accents after Unicode decomposition",
        "Delete non-ASCII characters from the original text",
    ),
    (
        "Convert bytes to decimal GB to four decimal places",
        "Convert bytes to binary GiB to four decimal places",
    ),
    ("Sort filenames lexicographically", "Sort filenames by their embedded numbers"),
)

_VALUES = (
    (
        '"Elm, Sky",34,Northport',
        'Lakeside,guest,"Ridge, Fern"',
        '"한강, 다리",7,잠실나루',
        'Bellflower,45,"Bay ""A"""',
        '"Tango, Lima",vip,Kingston',
        'Gatehouse,9,"Joy, Pearl"',
        'Treetop,"box,3",Midtown',
        '"Pine ""Hill""",31,Goldmine',
        '창덕궁,예매,"혜화, 광장"',
        'Cliffside,56,"Tea, Mint"',
        '"Tess, Mae",82,Bridgetown',
        '"Room ""C""",93,Dockyard',
        'Hawthorne,"lime,red",Fairbank',
        '기차여행,도착,"여수, 바다"',
        '"Citrus, Lane",23,Watermill',
        'Capeview,65,"Pool ""B"""',
        '"Hana, Sol",14,Portland',
        'Mapleton,"day,trip",Rosehill',
        '"Sage, Cliff",27,Fieldstone',
        'Oakville,32,"Ko, Ryan"',
    ),
    (
        "17 23 14 39",
        "61 22 40 70 65",
        "-12 57 -21 16",
        "40 85 72 10 11 48",
        "29 66 3 18",
        "13 -22 36 12 44",
        "27 9 18 55 -19 28",
        "-8 41 66 8",
        "97 8 29 11 36",
        "28 48 60 72",
        "57 44 36 29 17",
        "9 -6 15 23 45",
        "65 13 -7 42",
        "-14 15 66 -55 58",
        "18 13 11 13 18",
        "77 81 13 31 49 27",
        "8 34 7 88",
        "33 59 -19 24 52",
        "68 35 27 -62",
        "24 2 62 34 47",
    ),
    (
        "2026-03",
        "2020-02",
        "2031-05",
        "2017-09",
        "2043-06",
        "1998-02",
        "2034-08",
        "2014-03",
        "2021-04",
        "2019-01",
        "2037-02",
        "2032-11",
        "2000-02",
        "2035-07",
        "2024-10",
        "1999-09",
        "2045-06",
        "2016-02",
        "2013-10",
        "2048-01",
    ),
    (
        "534719",
        "98124",
        "721689",
        "366051",
        "490287",
        "281063",
        "719122",
        "109357",
        "456733",
        "651227",
        "832774",
        "54513",
        "93761",
        "137941",
        "74607",
        "143853",
        "422361",
        "654039",
        "822671",
        "202692",
    ),
    (
        "[[3,7,6],[2,8,5]]",
        "[[15,2],[9,4],[8,3]]",
        "[[18,6],[12,7]]",
        "[[4,9,3],[1,6,5],[8,7,2]]",
        "[[8,-6,3],[5,1,7]]",
        "[[24,7],[5,3],[13,8]]",
        "[[11,18],[22,7]]",
        "[[2,4,6,8],[1,3,5,7]]",
        "[[3,0],[7,-2],[9,1]]",
        "[[9,5,6],[4,2,3],[1,8,7]]",
        "[[21,9],[3,11]]",
        "[[-7,8,9],[1,4,2]]",
        "[[6,7],[9,2],[15,1]]",
        "[[8,6],[1,7],[2,5],[9,3]]",
        "[[9,5,2],[7,-3,6]]",
        "[[5,12],[4,27]]",
        "[[2,6,8],[4,0,3],[9,1,7]]",
        "[[11,15],[19,21],[22,29]]",
        "[[31,33,37],[8,7,5]]",
        "[[45,12],[8,13]]",
    ),
    (
        "München",
        "crème-brûlée",
        "açaí-bowl",
        "français",
        "répertoire",
        "jalapeño",
        "décorations",
        "crêperie",
        "piñata",
        "maracujá",
        "smörgås",
        "caféine",
        "téléphone",
        "Hôtel-Étoile",
        "exposición",
        "Köln-West",
        "São-Paulo",
        "Zürich",
        "Bogotá",
        "übermorgen",
    ),
    (
        "7358142201",
        "192384510",
        "12382000394",
        "581600090",
        "7486530190",
        "2690028517",
        "10245813",
        "34000205048",
        "565485911",
        "4589003419",
        "12943846738",
        "19800101234",
        "44880279",
        "5200067200",
        "20531017324",
        "47624820911",
        "113849687",
        "1782349133",
        "30989881",
        "9831024505",
    ),
    (
        "frame9.jpg frame104.jpg frame2.jpg",
        "ch22.txt ch3.txt ch12.txt ch6.txt",
        "도면12.pdf 도면4.pdf 도면10.pdf",
        "mix3.wav mix2.wav mix10.wav",
        "img5.png img2.png img11.png img7.png",
        "vol2.csv vol13.csv vol1.csv",
        "일지8.txt 일지17.txt 일지5.txt",
        "card21.png card7.png card12.png",
        "rev101.md rev5.md rev1.md rev11.md",
        "song7.wav song10.wav song2.wav",
        "log21.txt log1.txt log8.txt",
        "part17.zip part2.zip part12.zip",
        "지도6.svg 지도19.svg 지도2.svg",
        "run3.csv run9.csv run11.csv run2.csv",
        "tab16.pdf tab4.pdf tab10.pdf",
        "책18.epub 책7.epub 책12.epub",
        "shot8.jpg shot20.jpg shot3.jpg",
        "scan11.tif scan2.tif scan1.tif",
        "clip5.ogg clip3.ogg clip12.ogg",
        "row5.tsv row9.tsv row3.tsv row18.tsv",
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
    """Apply the requested operation to the input itself."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        try:
            row = next(csv.reader([x], strict=True))
        except csv.Error as exc:
            raise ValueError("Invalid CSV record") from exc
        if len(row) < 2:
            raise ValueError("Expected at least two CSV fields")
        result = row[-1 if side else 0]
    elif g == 1:
        numbers = list(map(int, x.split()))
        values = (
            (b - a for a, b in pairwise([0, *numbers])) if side else accumulate(numbers)
        )
        result = " ".join(map(str, values))
    elif g == 2:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", x):
            raise ValueError("Expected YYYY-MM")
        year, month = map(int, x.split("-"))
        _, end = calendar.monthrange(year, month)
        days = range(end, 0, -1) if side else range(1, end + 1)
        result = next(
            date(year, month, d).isoformat()
            for d in days
            if date(year, month, d).weekday() < 5
        )
    elif g == 3:
        result = (oct, hex)[side](int(x))
    elif g == 4:
        rows = json.loads(x)
        if (
            not isinstance(rows, list)
            or not rows
            or not all(
                isinstance(r, list) and r and all(type(i) is int for i in r)
                for r in rows
            )
            or len({len(r) for r in rows}) != 1
        ):
            raise ValueError("Expected a rectangular matrix of integers")
        lines = zip(*rows, strict=True) if side else rows
        result = " ".join(map(str, chain.from_iterable(lines)))
    elif g == 5:
        if side:
            result = x.encode("ascii", errors="ignore").decode("ascii")
        else:
            result = "".join(c for c in normalize("NFD", x) if not combining(c))
    elif g == 6:
        amount = int(x)
        if amount < 0:
            raise ValueError("Expected nonnegative byte count")
        with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)):
            result = format(Decimal(amount) / (1024 if side else 1000) ** 3, ".4f")
    else:
        names = x.split()

        def number(name):
            (match,) = re.findall("[0-9]+", name)
            return int(match)

        result = " ".join(sorted(names, key=number if side else None))
    return _text(result)
