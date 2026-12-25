"""Unselected input pools for four in-memory standard-library operations."""

import fnmatch
import io

_TEXT = ("cafe", "pi\u00f1ata", "tea?", "caf\u00e9", "\uc11c\uc6b8", "cost: \u20ac5")
_FIELDS = ("north:east:west", "river", "a::b", ":red", "one:two", "up:down:")
_NAMES = (
    ("box-a.txt", "box-12.txt", "box-2.csv"),
    ("box-4.log", "box-5.txt", "box-6.txt"),
    ("log.txt", "box-34.csv", "file.txt"),
    ("box-.txt", "box-k.csv", "box-m.xml"),
    ("box-8.txt", "box-9.log", "box-b.txt"),
    ("box-r.tsv", "box-test.txt", "box-z.txt"),
)
_PATTERNS = ("box-?.*", "box-*.txt")
_LINES = (
    "oak\rmaple",
    "ash\nelm\n",
    "lime\r\nfir",
    "pine",
    "\r\rcedar",
    "yew\nbirch\r",
)

SPECS = (
    {
        "name": "str.encode",
        "settings": (
            "encoding='ascii', errors='replace'",
            "encoding='ascii', errors='strict'",
        ),
        "inputs": tuple(map(ascii, _TEXT)),
        "questions": (
            ("Will encoding succeed?", "인코딩에 성공할까?"),
            (
                "Will encoding succeed and the bytes contain a question mark?",
                "인코딩에 성공하고 결과 바이트에 물음표가 포함될까?",
            ),
        ),
    },
    {
        "name": "str.split",
        "settings": ("sep=':', maxsplit=1", "sep=':', maxsplit=2"),
        "inputs": tuple(map(repr, _FIELDS)),
        "questions": (
            ("Will there be at least two fields?", "필드가 두 개 이상일까?"),
            (
                "Will there be at least two fields and a colon in the second?",
                "필드가 두 개 이상이고 두 번째 필드에 콜론이 있을까?",
            ),
        ),
    },
    {
        "name": "fnmatch.filter",
        "settings": tuple(map(repr, _PATTERNS)),
        "inputs": tuple(map(repr, _NAMES)),
        "questions": (
            ("Will at least one name match?", "일치하는 이름이 하나 이상일까?"),
            (
                "Will at least one name match and the first match end in '.txt'?",
                "일치하는 이름이 하나 이상이고 첫 일치 항목이 '.txt'로 끝날까?",
            ),
        ),
    },
    {
        "name": "io.StringIO(input, ...).readlines()",
        "settings": ("newline=None", "newline=''"),
        "inputs": tuple(map(repr, _LINES)),
        "questions": (
            ("Will at least two lines be returned?", "두 줄 이상을 반환할까?"),
            (
                "Will at least two lines be returned with a carriage return in the first?",
                "두 줄 이상을 반환하고 첫 줄에 캐리지 리턴 문자가 있을까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    """Measure exactly one operation on the selected input and setting."""
    if index not in range(4) or sample not in range(6) or setting not in range(2):
        raise ValueError("Unknown text operation, input or setting")
    if index == 0:
        try:
            data = _TEXT[sample].encode("ascii", errors=("replace", "strict")[setting])
        except UnicodeEncodeError as exc:
            return type(exc).__name__, False, False
        return repr(data), True, b"?" in data
    if index == 1:
        fields = _FIELDS[sample].split(sep=":", maxsplit=setting + 1)
        enough = len(fields) >= 2
        return repr(fields), enough, enough and ":" in fields[1]
    if index == 2:
        names = fnmatch.filter(_NAMES[sample], _PATTERNS[setting])
        return repr(names), bool(names), bool(names) and names[0].endswith(".txt")
    with io.StringIO(_LINES[sample], newline=(None, "")[setting]) as stream:
        lines = stream.readlines()
    enough = len(lines) >= 2
    return repr(lines), enough, enough and "\r" in lines[0]
