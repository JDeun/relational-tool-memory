"""Paired in-memory operations for the six offset tool families."""

import difflib
import gzip
import json
import os.path
import statistics
from datetime import date, datetime
from fractions import Fraction
from io import BytesIO
from pathlib import PurePosixPath

FAMILIES = ("pathlib", "datetime", "statistics", "fractions", "gzip", "difflib")
DESCRIPTIONS = (
    (
        "Remove all suffixes from the filename",
        "Compare common paths by complete directory names",
    ),
    (
        "Display milliseconds in ISO timestamps",
        "Report week numbers using the ISO calendar",
    ),
    (
        "Calculate the sample standard deviation",
        "Choose the higher of two middle values",
    ),
    (
        "Limit the denominator of the fraction",
        "Display the exact ratio instead of a decimal",
    ),
    (
        "Include the original filename in the compressed header",
        "Read the entire decompressed text",
    ),
    (
        "Ignore letter case when comparing sequences",
        "Keep line endings on difference headers",
    ),
)

# Each operation has separate historical, inspection and final inputs.
_INPUTS = (
    (
        ("notes.en.txt", "archive.tar.gz", "invoice.draft.pdf"),
        (
            "fruit/apple fruit/apricot",
            "tools/brush tools/broom",
            "city/east city/eagle",
        ),
    ),
    (
        (
            "2024-06-07T10:23:17.315+00:00",
            "2025-02-15T08:44:22.071+00:00",
            "2023-11-14T21:00:06.920+00:00",
        ),
        ("2021-01-01", "2024-01-08", "2019-01-15"),
    ),
    (
        ("[3,5,9]", "[2,4,11]", "[14,17,22]"),
        ("[4,1,6,9]", "[13,8,3,11]", "[20,17,25,22]"),
    ),
    (
        ("17/11", "25/13", "38/17"),
        ("1/3", "5/7", "7/9"),
    ),
    (
        ("winter.txt", "harbor.csv", "report.log"),
        ("ash\noak\n", "amber\nblue\n", "morning\nevening\n"),
    ),
    (
        ("Pear pear", "BLUE Blue", "Wood wOOD"),
        ("spring summer", "south north", "dawn dusk"),
    ),
)


def _operate(family, axis, mode, text):
    if family == 0:
        if axis == 0:
            path = PurePosixPath(text)
            if mode:
                return path.name.removesuffix("".join(path.suffixes))
            return path.stem
        paths = text.split()
        return os.path.commonpath(paths) if mode else os.path.commonprefix(paths)

    if family == 1:
        if axis == 0:
            stamp = datetime.fromisoformat(text)
            return stamp.isoformat(timespec="milliseconds" if mode else "seconds")
        return date.fromisoformat(text).strftime("%V" if mode else "%U")

    if family == 2:
        values = json.loads(text)
        if axis == 0:
            return statistics.stdev(values) if mode else statistics.pstdev(values)
        return statistics.median_high(values) if mode else statistics.median_low(values)

    if family == 3:
        value = Fraction(text)
        if axis == 0:
            return str(value.limit_denominator(5) if mode else value)
        return str(value) if mode else str(float(value))

    if family == 4:
        if axis == 0:
            # Inspect only the FNAME flag, independent of the compressor's payload.
            buffer = BytesIO()
            with gzip.GzipFile(
                filename=text if mode else "", fileobj=buffer, mode="wb", mtime=0
            ) as output:
                output.write(b"sample")
            return buffer.getvalue()[3] & 0x08
        compressed = gzip.compress(text.encode(), mtime=0)
        with gzip.GzipFile(fileobj=BytesIO(compressed), mode="rb") as stream:
            return (stream.read() if mode else stream.readline()).decode()

    left, right = text.split()
    if axis == 0:
        if mode:
            left, right = left.casefold(), right.casefold()
        return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()
    lines = difflib.unified_diff(
        [left], [right], fromfile=left, tofile=right, lineterm="\n" if mode else ""
    )
    return list(lines)[:2]


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return one stage input and the serialized output of the requested operation."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))
