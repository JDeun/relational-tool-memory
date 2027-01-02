"""Three independent binary input factors per offline text operation."""

import ast
import difflib
import string
import unicodedata
from itertools import product

# product changes the rightmost bit first, so the row is 4*a + 2*b + c.
_BITS = tuple(product((0, 1), repeat=3))
_FORMATS = tuple(
    "{" + ("0", "1")[a] + ("", "!s")[b] + (":d", ":s")[c] + "}" for a, b, c in _BITS
)
_ARGS = ((21, "p"), ("p", 21))
_SOURCES = tuple(
    ("", "x = ")[a] + ("(", "")[b] + ("1 + 2", "1 +\n2")[c] + (")", "")[b]
    for a, b, c in _BITS
)
_MODES = ("eval", "exec")
_WORDS = tuple(("l", "p")[a] + ("i", "a")[b] + ("ght", "ne")[c] for a, b, c in _BITS)
_CANDIDATES = ("light", "pine", "late")
_CUTOFFS = (0.4, 0.75)
_LABELS = tuple(
    ("A", "\ufb01")[a] + ("e", "ee")[b] + ("Z", "\u2161")[c] for a, b, c in _BITS
)
_FORMS = ("NFKC", "NFC")

SPECS = (
    {
        "name": "string.Formatter().format(input, *args)",
        "settings": ("args=(21, 'p')", "args=('p', 21)"),
        "factors": (
            "field index: 0 -> 0, 1 -> 1",
            "conversion: 0 -> none, 1 -> !s",
            "format spec: 0 -> d, 1 -> s",
        ),
        "inputs": tuple(map(repr, _FORMATS)),
        "question": ("Will formatting succeed?", "서식 지정에 성공할까?"),
    },
    {
        "name": "ast.parse(input, mode=mode)",
        "settings": ("mode='eval'", "mode='exec'"),
        "factors": (
            "prefix: 0 -> none, 1 -> 'x = '",
            "sum: 0 -> parenthesized, 1 -> bare",
            r"after '+': 0 -> space, 1 -> newline (\n)",
        ),
        "inputs": tuple(map(repr, _SOURCES)),
        "question": (
            "Will the parser accept the input without a syntax error?",
            "구문 오류 없이 입력을 파싱할 수 있을까?",
        ),
    },
    {
        "name": "difflib.get_close_matches(input, ('light','pine','late'), n=2)",
        "settings": ("cutoff=0.4", "cutoff=0.75"),
        "factors": (
            "first letter: 0 -> 'l', 1 -> 'p'",
            "second letter: 0 -> 'i', 1 -> 'a'",
            "suffix: 0 -> 'ght', 1 -> 'ne'",
        ),
        "inputs": tuple(map(repr, _WORDS)),
        "question": (
            "Will the returned list contain two matches?",
            "반환된 목록에 일치 후보가 두 개 있을까?",
        ),
    },
    {
        "name": "unicodedata.normalize(form, input)",
        "settings": ("form='NFKC'", "form='NFC'"),
        "factors": (
            "prefix: 0 -> 'A', 1 -> U+FB01 (fi ligature)",
            "middle: 0 -> 'e', 1 -> 'ee'",
            "suffix: 0 -> 'Z', 1 -> U+2161 (Roman numeral two)",
        ),
        "inputs": tuple(map(ascii, _LABELS)),
        "question": (
            "Will the normalized string contain exactly four Unicode code points?",
            "정규화된 문자열의 유니코드 코드 포인트 수가 정확히 네 개일까?",
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool]:
    """Observe one call. The syntax probe only parses and never executes."""
    if index not in range(4) or sample not in range(8) or setting not in range(2):
        raise ValueError("Unknown text operation, input or setting")
    if index == 0:
        try:
            text = string.Formatter().format(_FORMATS[sample], *_ARGS[setting])
        except (ValueError, TypeError) as exc:
            return type(exc).__name__, False
        return repr(text), True
    if index == 1:
        try:
            tree = ast.parse(_SOURCES[sample], mode=_MODES[setting])
        except SyntaxError as exc:
            return type(exc).__name__, False
        return type(tree).__name__, True
    if index == 2:
        matches = difflib.get_close_matches(
            _WORDS[sample], _CANDIDATES, n=2, cutoff=_CUTOFFS[setting]
        )
        return repr(matches), len(matches) == 2
    label = unicodedata.normalize(_FORMS[setting], _LABELS[sample])
    return ascii(label), len(label) == 4
