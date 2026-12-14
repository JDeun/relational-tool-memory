"""Hold three input length representations fixed while intervening on the fourth."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
from unicodedata import normalize

from rtm_schema_text_limits import GRID, HELD, open_tools, release


POLICIES = ("codepoint", "utf8", "utf16", "normalized")
TOKENS = ("x", "é", "e\u0301", "東", "𐐷", "a\u0308", "가", "가", "ø", "한")
CAPACITY = 7


def dimensions(text):
    return len(text), len(text.encode("utf-8")), len(text.encode("utf-16-le"))//2, len(normalize("NFC", text).encode("utf-8"))


def contrasts():
    approved = {text for text, _ in GRID}
    known = approved | set(HELD)
    maxima = tuple(map(max, zip(*map(dimensions, approved), strict=True)))
    patterns = {}
    for depth in range(1, 4):
        for parts in product(TOKENS, repeat=depth):
            prefix = "".join(parts)
            for extra in range(9):
                text = prefix + "z"*extra
                values = dimensions(text)
                if text not in known and all(value <= bound for value, bound in zip(values, maxima, strict=True)):
                    patterns.setdefault(values, text)

    result = {}
    for axis, name in enumerate(POLICIES):
        matches = defaultdict(lambda: ([], []))
        for values, text in sorted(patterns.items()):
            fixed = (*values[:axis], *values[axis+1:])
            matches[fixed][int(values[axis] > CAPACITY)].append((values, text))
        pairs = [(smaller[-1], larger[0]) for smaller, larger in matches.values() if smaller and larger][:8]
        assert len(pairs) == 8
        for (lower, _), (upper, _) in pairs:
            assert lower[axis] <= CAPACITY < upper[axis]
            assert sum(first != second for first, second in zip(lower, upper, strict=True)) == 1
        result[name] = [(lower_text, upper_text) for (_, lower_text), (_, upper_text) in pairs]
    return result


def run(checkpoint, weights):
    pairs = contrasts()
    with ExitStack() as stack:
        for name, (_, execute, configure, _) in open_tools(stack).items():
            assert configure(CAPACITY) == {"configured": True}
            assert all((execute(smaller), execute(larger)) == (0, 1) for smaller, larger in pairs[name])
    holdouts = {name: tuple(text for pair in selected for text in pair) for name, selected in pairs.items()}
    report = release(checkpoint, weights, holdouts=holdouts)
    accepted = report["accepted"] and all(report["scopes"][f"{name}-text"]["correct"] == len(holdouts[name]) for name in POLICIES)
    return {**report, "run": 412, "accepted": accepted, "independentlyConfirmedPairs": {name: len(rows) for name, rows in pairs.items()},
            "changedInterventionCoordinatesPerPair": 1, "contrastingLengthRepresentationsPerPair": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2, allow_nan=False))
