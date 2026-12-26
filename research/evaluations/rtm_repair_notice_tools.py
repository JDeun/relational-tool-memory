"""Six in-memory tool families with two independently observable settings each."""

import configparser
import csv
import decimal
import json
import re
import sqlite3
from contextlib import closing
from urllib.parse import parse_qsl, unquote, unquote_plus

FAMILIES = ("CSV", "ConfigParser", "Regex", "Decimal", "URL", "SQLite")
DESCRIPTIONS = (
    (
        "Interpret quotes around comma separated fields",
        "Ignore spaces immediately after comma separators",
    ),
    (
        "Preserve capitalization in configuration keys",
        "Expand references to other configuration values",
    ),
    ("Allow a dot to match newlines", "Ignore capitalization when matching words"),
    (
        "Round halfway values away from zero",
        "Retain more significant digits during division",
    ),
    ("Keep query parameters with empty values", "Decode plus signs as spaces"),
    (
        "Match letter patterns regardless of case",
        "Place missing values last in sorted results",
    ),
)

# Rows are independent settings. Columns are past, probe and target.
_INPUTS = (
    (
        ('pear,"red,green",box', 'train,"north,south",rail', 'desk,"ink,paper",tray'),
        ("mint, tea, cup", "silk, blue, scarf", "lemon, butter, cake"),
    ),
    (
        (
            "[item]\nShelfCode=west",
            "[item]\nParcelSize=large",
            "[item]\nShipDate=Monday",
        ),
        (
            "[item]\nkind=apple\nlabel=%(kind)s pie",
            "[item]\nkind=linen\nlabel=%(kind)s shirt",
            "[item]\nkind=river\nlabel=%(kind)s bank",
        ),
    ),
    (
        ("a\nb axb", "ayb a\nb", "azb a\nb a-b"),
        ("Pine pine", "pine PINE", "PiNe pine pINE"),
    ),
    (
        ("2.45", "-7.25", "14.85"),
        ("22", "13", "31"),
    ),
    (
        ("book=atlas&author=", "color=&size=large", "from=port&via=&to=park"),
        ("peach+tea", "blue+sky%21", "maple+and+oak"),
    ),
    (
        ("Apple", "APRICOT", "Almond"),
        ("17", "29", "43"),
    ),
)


def _operate(family, axis, mode, text):
    if family == 0:
        if axis == 0:
            return next(
                csv.reader(
                    [text], quoting=csv.QUOTE_MINIMAL if mode else csv.QUOTE_NONE
                )
            )
        return next(csv.reader([text], skipinitialspace=bool(mode)))

    if family == 1:
        parser = configparser.ConfigParser(
            interpolation=configparser.BasicInterpolation()
            if mode and axis == 1
            else None
        )
        if axis == 0 and mode:
            parser.optionxform = str
        parser.read_string(text)
        return list(parser["item"]) if axis == 0 else parser.get("item", "label")

    if family == 2:
        pattern, flag = (("a.b", re.DOTALL), ("pine", re.IGNORECASE))[axis]
        return re.findall(pattern, text, flags=flag if mode else 0)

    if family == 3:
        value = decimal.Decimal(text)
        if axis == 0:
            rounding = decimal.ROUND_HALF_UP if mode else decimal.ROUND_HALF_EVEN
            return str(
                decimal.Context(prec=12, rounding=rounding).quantize(
                    value, decimal.Decimal("0.1")
                )
            )
        return str(
            decimal.Context(prec=8 if mode else 4).divide(value, decimal.Decimal(7))
        )

    if family == 4:
        if axis == 0:
            return parse_qsl(text, keep_blank_values=bool(mode))
        return unquote_plus(text) if mode else unquote(text)

    with closing(sqlite3.connect(":memory:")) as db:
        if axis == 0:
            sql = "WITH items(v) AS (VALUES (?), ('ash')) SELECT v FROM items WHERE "
            sql += "v LIKE 'a%'" if mode else "v GLOB 'a*'"
            return [v for (v,) in db.execute(sql + " ORDER BY v", (text,))]
        sql = (
            "WITH items(v) AS (VALUES (?), (NULL), (5)) SELECT v FROM items ORDER BY v "
        )
        sql += "NULLS LAST" if mode else "NULLS FIRST"
        return [v for (v,) in db.execute(sql, (int(text),))]


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return one stage input and only the serialized native operation result."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))
