"""Fixed offline text operations with one prior and one withheld input each."""

import csv
import html
import shlex
import textwrap
from xml.sax import saxutils

_SHELL = ("oak '#tag' ash", "beech # red birch")
_MARKUP = ("a&lt;b &amp; c", "r&#39;s &quot;t&quot;")
_ROW = ('ab,"c,d",ef', 'xy,"uv"w,z')
_PARAGRAPH = ("ice cream", "blueberries")

SPECS = (
    {
        "name": "shlex.split",
        "settings": ("comments=True", "comments=False"),
        "inputs": tuple(map(repr, _SHELL)),
        "questions": (
            (
                "Will parsing return at least two tokens?",
                "파싱 결과 토큰이 두 개 이상일까?",
            ),
            (
                "Will parsing return at least two tokens with '#' in the second?",
                "파싱 결과 토큰이 두 개 이상이고 두 번째 토큰에 '#'이 들어 있을까?",
            ),
        ),
    },
    {
        "name": "Entity decoding",
        "settings": ("xml.sax.saxutils.unescape", "html.unescape"),
        "inputs": tuple(map(repr, _MARKUP)),
        "questions": (
            (
                "Will the returned string be shorter than the input?",
                "반환 문자열의 길이가 입력보다 짧을까?",
            ),
            (
                "Will the returned string be shorter than the input and contain no '&'?",
                "반환 문자열의 길이가 입력보다 짧고 '&' 문자가 없을까?",
            ),
        ),
    },
    {
        "name": "next(csv.reader([input], ...))",
        "settings": ("strict=False", "strict=True"),
        "inputs": tuple(map(repr, _ROW)),
        "questions": (
            (
                "Will the call succeed?",
                "호출에 성공할까?",
            ),
            (
                "Will the call succeed and return exactly three fields?",
                "호출에 성공하고 필드를 정확히 세 개 반환할까?",
            ),
        ),
    },
    {
        "name": "textwrap.wrap",
        "settings": (
            "width=4, break_long_words=True",
            "width=4, break_long_words=False",
        ),
        "inputs": tuple(map(repr, _PARAGRAPH)),
        "questions": (
            (
                "Will the result have at least two lines?",
                "결과가 두 줄 이상일까?",
            ),
            (
                "Will there be at least two lines, each at most four characters long?",
                "결과가 두 줄 이상이고 모든 줄의 길이가 네 글자 이하일까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    """Return the measured representation and the two nested predicates."""
    if index not in range(4) or sample not in range(2) or setting not in range(2):
        raise ValueError("Unknown text operation, input or setting")
    try:
        if index == 0:
            tokens = shlex.split(_SHELL[sample], comments=setting == 0)
            enough = len(tokens) >= 2
            return repr(tokens), enough, enough and "#" in tokens[1]
        if index == 1:
            raw = _MARKUP[sample]
            decode = (saxutils.unescape, html.unescape)[setting]
            text = decode(raw)
            shorter = len(text) < len(raw)
            return ascii(text), shorter, shorter and "&" not in text
        if index == 2:
            fields = next(csv.reader([_ROW[sample]], strict=setting == 1))
            return repr(fields), True, len(fields) == 3
        lines = textwrap.wrap(
            _PARAGRAPH[sample], width=4, break_long_words=setting == 0
        )
        enough = len(lines) >= 2
        return repr(lines), enough, enough and all(len(line) <= 4 for line in lines)
    except (ValueError, csv.Error, StopIteration) as exc:
        return type(exc).__name__, False, False
