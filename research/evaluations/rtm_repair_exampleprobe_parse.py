"""R7063. Extract one ordered pair of visible literals from a request."""

import json
import re

_OPEN = {"`": "`", "‘": "’", "“": "”", '"': '"'}
_TOKEN = re.compile(r'[`‘’“”"\[\]]|U\+|[+-]?(?:[0-9]|\.[0-9])')
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_POINT = r"U\+[0-9A-Fa-f]{4,6}(?![0-9A-Za-z])"
_RUN = re.compile(rf"{_POINT}(?:\s+{_POINT})*")
_BRACKETED = re.compile(rf"\[\s*({_RUN.pattern})\s*\]")
_JSON = json.JSONDecoder()


def _decode(run):
    text = "".join(chr(int(p.removeprefix("U+"), 16)) for p in run.split())
    text.encode("utf-8")  # Reject isolated surrogates.
    return text


def _array(body, i):
    if match := _BRACKETED.match(body, i):
        return _decode(match[1]), match.end()
    # Validate JSON delimiters and escapes without reformatting the literal.
    _, end = _JSON.raw_decode(body, i)
    return body[i:end], end


def _literals(body):
    values = []
    quoted = False
    end = 0
    while token := _TOKEN.search(body, end):
        i = token.start()
        char = body[i]
        if char in _OPEN:
            end = body.index(_OPEN[char], i + 1) + 1
            value = body[i + 1 : end - 1]
            if not value.strip():
                return None
            if value.startswith("["):
                value, length = _array(value, 0)
                if length != end - i - 2:
                    return None
            elif _RUN.fullmatch(value):
                value = _decode(value)
        elif char == "[":
            value, end = _array(body, i)
        elif char == "U":
            run = _RUN.match(body, i)
            if not run:
                return None
            value, end = _decode(run[0]), run.end()
            # A redundant code-point gloss must agree with the quoted text.
            if quoted:
                if value not in values[-1]:
                    return None
                quoted = False
                continue
        else:
            number = _NUMBER.match(body, i)
            if not number or (i and re.match(r"[a-zA-Z0-9_.+-]", body[i - 1])):
                return None
            value, end = number[0], number.end()
            if re.match(r"[a-zA-Z0-9_]|[.][0-9]", body[end:]):
                return None
        quoted = char in _OPEN
        values.append(value)
        if len(values) > 2:
            return None
    return (values[0], values[1]) if len(values) == 2 else None


def parse(prompt: str) -> tuple[str, str] | None:
    """Assume input precedes output. Ignore all lines except the request."""
    lines = prompt.splitlines()
    if len(lines) != 5:
        return None
    prefix, delim, body = lines[2].partition(": ")
    if not delim or not prefix.strip():
        return None
    try:
        return _literals(body)
    except (ValueError, RecursionError):
        return None
