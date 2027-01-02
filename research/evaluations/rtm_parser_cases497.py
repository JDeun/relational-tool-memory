"""One literal input at a time, crossed with independent presentation choices."""

import csv
import random
import shlex
from collections.abc import Iterator

_FAMILIES = ("quote", "escape", "inline", "both", "plain_yes", "plain_no")
_VOCAB = (
    "ash bay bee cat clay crow dew dog elm fig fox frog gold hen ice jade lake oak owl pea pine pod rose sun",
    "ant bat birch corn fin goat hay ivy kite lime mint moon",
    "bean bell blue coal dove fern fish gum leaf moss nut red",
)


def count(tool: str, state: int, line: str) -> int:
    """Read data as text only. Bits 0 and 1 enable quotes and escapes respectively."""
    if type(state) is not int or state not in range(4):
        raise ValueError(state)
    escape = "\\" if state & 2 else ""
    if tool == "csv":
        reader = csv.reader(
            [line],
            quoting=csv.QUOTE_MINIMAL if state & 1 else csv.QUOTE_NONE,
            escapechar=escape or None,
        )
        return len(next(reader))
    if tool == "shlex":
        lexer = shlex.shlex(line, posix=True, punctuation_chars=False)
        lexer.whitespace = ","
        lexer.whitespace_split = True
        lexer.commenters = ""
        lexer.quotes = '"' if state & 1 else ""
        lexer.escape = escape
        return len(list(lexer))
    raise ValueError(tool)


def _line(rng, words, anchor, family, target):
    # Even insensitive controls have both symbols. Only their positions differ.
    a, b, c, d, *rest = rng.sample(words, 9)
    inner = anchor + ("," + a if family in {"quote", "inline", "both"} else "")
    quoted = (b if family == "inline" else "") + '"' + inner + '"'
    escaped = c + ("\\" + "," if family in {"escape", "both"} else "\\") + d
    n = target + (family == "plain_no")
    fields = [quoted, escaped, *rest[: n - 2]]
    rng.shuffle(fields)
    return ",".join(fields)


def _prompt(split, lang, tool, line, target, reverse):
    if lang == "en":
        question = (
            f"Does {tool} return exactly {target} fields for this comma-separated row?",
            f"Using {tool} with comma separators, is the field count exactly {target}?",
            f"Will I get exactly {target} fields if I split this row on commas with {tool}?",
        )[split]
        choices = ("Yes", "No")
    else:
        question = (
            f"{tool}에서 쉼표로 나누면 필드가 정확히 {target}개인가요?"
            if split == 1
            else f"이 행의 필드가 정확히 {target}개인지 {tool}로 쉼표를 기준 삼아 확인해 주세요."
        )
        choices = ("예", "아니요")
    a, b = reversed(choices) if reverse else choices
    return f"{question}\n{line}\nA. {a}  B. {b}\n" + (
        "Letter only." if lang == "en" else "영문자만 답하세요."
    )


def _build(split: int, seed: int) -> Iterator[dict]:
    rng = random.Random(seed)
    words = _VOCAB[split].split()
    anchors = rng.sample(words, len(words))
    tools = ("csv", "shlex") if split else ("csv",)
    languages = ("en", "ko") if split else ("en",)
    rows = []
    for rep in range(1 if split else 4):
        for j, family in enumerate(_FAMILIES):
            # Each family has both targets in training and across the two tests.
            target = 4 + (rep + j + split) % 2
            line = _line(rng, words, anchors.pop(), family, target)
            for tool in tools:
                for lang in languages:
                    for reverse in (False, True):
                        rows.append((family, tool, lang, reverse, line, target))
    rng.shuffle(rows)
    for i, (family, tool, lang, reverse, line, target) in enumerate(rows):
        yield {
            "id": f"s{split}-{i:02d}",
            "family": family,
            "tool": tool,
            "lang": lang,
            "reverse": reverse,
            "line": line,
            "target": target,
            "prompt": _prompt(split, lang, tool, line, target, reverse),
        }


def cases(split: int) -> Iterator[dict]:
    """Return fresh dictionaries. Only the prompt belongs in a model input."""
    if type(split) is not int or split not in range(3):
        raise ValueError(split)
    yield from _build(split, 492101001 + split)
