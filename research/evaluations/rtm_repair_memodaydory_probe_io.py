"""Fixed in-memory probes. The third input of each tool is held out."""

import base64
import binascii
import configparser
import datetime
import json

_JSON = (r'"a\nb"', '"a\nb"', '"xy\tz"')
_INI = ("[s]\nx=1\ny=2", "[s]\nx=1\nx=2", "[s]\nx=2\nX=3")
_B64 = (b"Zg==", b"Z g==", b"Y!mM=")
_DATES = ("19/03/2024", "04/17/2024", "03/07/2024")
_FORMATS = ("%d/%m/%Y", "%m/%d/%Y")
_SUCCESS = ("Will the call succeed?", "호출에 성공할까?")

SPECS = (
    {
        "name": "json.loads",
        "settings": ("strict=True", "strict=False"),
        "inputs": tuple(map(repr, _JSON)),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed and return a string of length 3?",
                "호출에 성공하고 길이가 3인 문자열을 반환할까?",
            ),
        ),
    },
    {
        "name": "configparser.ConfigParser",
        "settings": ("strict=False", "strict=True"),
        "inputs": tuple(map(repr, _INI)),
        "questions": (
            _SUCCESS,
            (
                "Will parsing succeed with x equal to '3' in section s?",
                "파싱에 성공하고 s 섹션의 x 값이 '3'일까?",
            ),
        ),
    },
    {
        "name": "base64.b64decode",
        "settings": ("validate=True", "validate=False"),
        "inputs": tuple(map(repr, _B64)),
        "questions": (
            _SUCCESS,
            (
                "Will decoding succeed and return exactly two bytes?",
                "디코딩에 성공하고 정확히 2바이트를 반환할까?",
            ),
        ),
    },
    {
        "name": "datetime.datetime.strptime",
        "settings": _FORMATS,
        "inputs": tuple(map(repr, _DATES)),
        "questions": (
            _SUCCESS,
            (
                "Will parsing succeed with March as the month?",
                "파싱에 성공하고 날짜의 월이 3월일까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    """Execute one option on a fresh input and return observation and outcomes."""
    if index not in range(4) or sample not in range(3) or setting not in range(2):
        raise ValueError("Unknown probe, input or setting")
    try:
        if index == 0:
            text = json.loads(_JSON[sample], strict=setting == 0)
            return repr(text), True, len(text) == 3
        if index == 1:
            parser = configparser.ConfigParser(strict=setting == 1)
            parser.read_string(_INI[sample])
            section = dict(parser["s"])
            return repr(section), True, section["x"] == "3"
        if index == 2:
            data = base64.b64decode(_B64[sample], validate=setting == 0)
            return repr(data), True, len(data) == 2
        # The observation is a calendar date, independent of any time zone.
        date = datetime.datetime.strptime(_DATES[sample], _FORMATS[setting]).date()  # noqa: DTZ007
        return date.isoformat(), True, date.month == 3
    except (ValueError, configparser.Error, binascii.Error) as exc:
        return type(exc).__name__, False, False
