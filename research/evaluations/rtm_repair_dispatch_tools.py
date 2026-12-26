"""Twelve in-memory standard library probes, each with three distinct inputs."""

import calendar
import configparser
import csv
import decimal
import difflib
import html
import io
import json
import operator
import pprint
import re
import textwrap
import urllib.parse
import zipfile

import numpy as np

NAMES = (
    "json.dumps",
    "csv.writer",
    "textwrap.fill",
    "html.escape",
    "re.sub",
    "urllib.parse.urlencode",
    "pprint.pformat",
    "configparser.ConfigParser",
    "difflib.unified_diff",
    "calendar.TextCalendar",
    "decimal.Decimal.quantize",
    "zipfile.ZipFile",
)
DESCRIPTIONS = (
    "json.dumps sorts object keys",
    "csv.writer quotes every field",
    "textwrap.fill splits words longer than the line width",
    "html.escape escapes quotation marks",
    "re.sub ignores letter case when matching",
    "urllib.parse.urlencode repeats a key for each item in a list",
    "pprint.pformat sorts dictionary keys",
    "configparser.ConfigParser lowercases option names",
    "difflib.unified_diff includes up to three unchanged lines on each side",
    "calendar.TextCalendar starts the week on Monday",
    "decimal.Decimal.quantize rounds to the nearest value with ties away from zero",
    "zipfile.ZipFile compresses entries with DEFLATE",
)

_INPUTS = (
    ('{"z":5,"a":1}', '{"west":2,"east":7}', '{"plum":3,"kiwi":4}'),
    ('["red","tea"]', '["green","apple"]', '["blue","lake"]'),
    ("sunflower", "lighthouse", "waterfall"),
    ('"pear" & apple', "'maple' < oak", '"snow" > rain'),
    ("Blue boat", "deep BLUE", "blUE sky"),
    ('{"id":[1,2]}', '{"size":[3,5]}', '{"tag":["ink","pen"]}'),
    ('{"weight":4,"height":3}', '{"width":6,"depth":2}', '{"year":9,"day":8}'),
    ("[site]\nHostName=oak", "[site]\nMaxWait=8", "[site]\nLogDir=logs"),
    ("north\noak\nsouth\n", "east\ncedar\nwest\n", "up\nbirch\ndown\n"),
    ("2024-01", "2025-02", "2026-04"),
    ("1.25", "-2.35", "4.75"),
    ("mint mint mint", "orchid orchid orchid", "rose rose rose"),
)


def _zip_report(text, enabled):
    method = zipfile.ZIP_DEFLATED if enabled else zipfile.ZIP_STORED
    entry = zipfile.ZipInfo("sample.txt", date_time=(2000, 1, 1, 0, 0, 0))
    payload = text.encode("utf-8")
    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(entry, payload, compress_type=method)
        with zipfile.ZipFile(stream) as archive:
            stored = archive.getinfo(entry.filename)
            if archive.read(stored) != payload:
                raise ValueError("Archive content changed")
            return json.dumps({"method": stored.compress_type, "crc": stored.CRC})


def _run(tool, enabled, text):
    if tool == 0:
        return json.dumps(json.loads(text), sort_keys=enabled)
    if tool == 1:
        with io.StringIO(newline="") as stream:
            mode = csv.QUOTE_ALL if enabled else csv.QUOTE_MINIMAL
            csv.writer(stream, quoting=mode).writerow(json.loads(text))
            return stream.getvalue()
    if tool == 2:
        return textwrap.fill(text, width=5, break_long_words=enabled)
    if tool == 3:
        return html.escape(text, quote=enabled)
    if tool == 4:
        return re.sub(r"\bblue\b", "gold", text, flags=re.IGNORECASE if enabled else 0)
    if tool == 5:
        return urllib.parse.urlencode(json.loads(text), doseq=enabled)
    if tool == 6:
        return pprint.pformat(json.loads(text), sort_dicts=enabled)
    if tool == 7:
        parser = configparser.ConfigParser()
        parser.optionxform = str.lower if enabled else str
        parser.read_string(text)
        return json.dumps(dict(parser.items("site")))
    if tool == 8:
        before = text.splitlines(keepends=True)
        after = before.copy()
        after[1] = before[1].upper()
        return "".join(difflib.unified_diff(before, after, n=3 if enabled else 0))
    if tool == 9:
        year, month = map(int, text.split("-"))
        weeks = calendar.TextCalendar(calendar.MONDAY if enabled else calendar.SUNDAY)
        return json.dumps(weeks.monthdayscalendar(year, month))
    if tool == 10:
        rounding = decimal.ROUND_HALF_UP if enabled else decimal.ROUND_DOWN
        return str(
            decimal.Decimal(text).quantize(
                decimal.Decimal("0.1"),
                rounding=rounding,
                context=decimal.Context(prec=16),
            )
        )
    return _zip_report(text, enabled)


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Return the input and observed result for one binary setting."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(12) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Collect requests by tool and stage and both responses in disabled-first order."""
    inputs, outputs = [], []
    for tool, stage in np.ndindex(12, 3):
        x, off = call(tool, 0, stage)
        y, on = call(tool, 1, stage)
        if x != y or off == on:
            raise ValueError("Both settings must be distinguishable on the same input")
        inputs.append(x)
        outputs.append((off, on))
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated probe input")
    return np.asarray(inputs).reshape(12, 3), np.asarray(outputs).reshape(12, 3, 2)
