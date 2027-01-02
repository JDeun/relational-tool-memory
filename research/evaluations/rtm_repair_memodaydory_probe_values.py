"""Fixed library probes. Samples 0 and 1 are history, sample 2 is held out."""

import re
from ast import literal_eval
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation
from statistics import StatisticsError, quantiles
from urllib.parse import parse_qsl

_SUCCESS = ("Will the call succeed?", "호출에 성공할까?")
SPECS = (
    {
        "name": "decimal.Decimal.quantize(0.1, prec=4, trap InvalidOperation)",
        "settings": ("ROUND_HALF_UP", "ROUND_DOWN"),
        "inputs": ("999.97", "2.55", "2.45"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with a result >= 2.5?",
                "호출에 성공하고 결과가 2.5 이상일까?",
            ),
        ),
    },
    {
        "name": "urllib.parse.parse_qsl(keep_blank_values=False)",
        "settings": ("strict_parsing=False", "strict_parsing=True"),
        "inputs": ("x=3&&y=7", "a=&b=3", "x=1&y&x=2"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed and return exactly two pairs?",
                "호출에 성공하고 정확히 두 쌍을 반환할까?",
            ),
        ),
    },
    {
        "name": r"re.fullmatch(r'\w+', text)",
        "settings": ("flags=re.ASCII", "flags=0 (Unicode)"),
        "inputs": ("'a_2'", r"'caf\u00e9'", r"'\u03b2_9'"),
        "questions": (
            (
                "Will the pattern match the whole text?",
                "패턴이 문자열 전체와 일치할까?",
            ),
            (
                "Will the whole text match and end in a digit?",
                "문자열 전체가 패턴과 일치하고 숫자로 끝날까?",
            ),
        ),
    },
    {
        "name": "statistics.quantiles(n=4)",
        "settings": ("method='inclusive'", "method='exclusive'"),
        "inputs": ("[]", "[2,4,6,8]", "[1,2,4,6,7,13]"),
        "questions": (
            _SUCCESS,
            (
                "Will it succeed with the third quartile >= 7?",
                "호출에 성공하고 제3사분위수가 7 이상일까?",
            ),
        ),
    },
)


def run(index: int, sample: int, setting: int) -> tuple[str, bool, bool]:
    if index not in range(4) or sample not in range(3) or setting not in (0, 1):
        raise ValueError("Unknown tool, sample or setting")
    raw = SPECS[index]["inputs"][sample]
    if index == 0:
        rounding = (ROUND_HALF_UP, ROUND_DOWN)[setting]
        context = Context(prec=4, rounding=rounding, traps=[InvalidOperation])
        try:
            result = Decimal(raw).quantize(Decimal("0.1"), context=context)
        except InvalidOperation as exc:
            return type(exc).__name__, False, False
        return str(result), True, result >= Decimal("2.5")
    if index == 1:
        try:
            pairs = parse_qsl(
                raw, keep_blank_values=False, strict_parsing=bool(setting)
            )
        except ValueError as exc:
            return type(exc).__name__, False, False
        return repr(pairs), True, len(pairs) == 2
    if index == 2:
        match = re.fullmatch(r"\w+", literal_eval(raw), flags=(re.ASCII, 0)[setting])
        if match is None:
            return "None", False, False
        text = match.group()
        return ascii(text), True, text[-1].isdigit()
    try:
        cuts = quantiles(
            literal_eval(raw), n=4, method=("inclusive", "exclusive")[setting]
        )
    except StatisticsError as exc:
        return type(exc).__name__, False, False
    return repr(cuts), True, cuts[2] >= 7
