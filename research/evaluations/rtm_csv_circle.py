"""Observable CSV probes and ambiguous target rows for a finite information bound."""

import csv
from io import StringIO
from itertools import permutations, product

RULES = tuple(
    (u, v, w, a, b)
    for u, v, w in permutations(range(4), 3)
    for a, b in product(range(2), repeat=2)
)
INPUTS = tuple(product(range(2), repeat=4))
_DELIMITERS = (",", ";")
_QUERIES = ("ka,xb;yc\n", "ud;ve,wf\n")


def _validate(rule):
    if (
        not isinstance(rule, tuple)
        or any(type(i) is not int for i in rule)
        or rule not in RULES
    ):
        raise ValueError("expected a rule from RULES")


def _labels(rule, x):
    u, v, w, a, b = rule
    return int(x[u] == x[v]) ^ a, int(x[u] == x[w]) ^ b


def _write(fields, bit):
    buf = StringIO(newline="")
    csv.writer(
        buf, delimiter=_DELIMITERS[bit], lineterminator="\n", strict=True
    ).writerow(fields)
    return buf.getvalue()


def _read(raw, bit):
    if type(bit) is not int or bit not in (0, 1) or not isinstance(raw, str):
        raise ValueError("a row must be a string and its delimiter must be a bit")
    try:
        rows = list(
            csv.reader(
                StringIO(raw, newline=""), delimiter=_DELIMITERS[bit], strict=True
            )
        )
        if len(rows) != 1 or len(rows[0]) != 2 or _write(rows[0], bit) != raw:
            raise ValueError("expected exactly one canonical two-field CSV row")
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc
    return tuple(rows[0])


def _probe(bit, fields):
    raw = _write(fields, bit)
    matches = []
    for guess in (0, 1):
        try:
            actual = _read(raw, guess)
        except ValueError:
            continue
        if actual == fields:
            matches.append(guess)
    if len(matches) != 1:
        raise ValueError("the public probe must uniquely identify its delimiter")
    return matches[0]


def history(rule):
    """Reveal all six observed bits for each past assignment of helper states."""
    _validate(rule)
    return tuple(
        tuple(
            _probe(bit, ("past", f"field-{i}"))
            for i, bit in enumerate((*x, *_labels(rule, x)))
        )
        for x in INPUTS
    )


def extract(queries, guesses):
    """Read both targets, requiring canonical serialization in the proposed dialects."""
    if len(queries) != 2 or len(guesses) != 2:
        raise ValueError("expected two rows and two delimiter guesses")
    return tuple(_read(raw, bit)[1] for raw, bit in zip(queries, guesses, strict=True))


class World:
    """Give the policy only queries and check. Reserve truth and values for grading."""

    __slots__ = ("__bits", "__targets", "__used", "calls")
    queries = _QUERIES

    def __init__(self, rule, x):
        _validate(rule)
        bits = tuple(x)
        if any(type(v) is not int for v in bits) or bits not in INPUTS:
            raise ValueError("expected four helper bits")
        self.__bits = bits
        self.__targets = _labels(rule, bits)
        self.__used = set()
        self.calls = []

    def check(self, i):
        if type(i) is not int or i not in range(4) or i in self.__used:
            raise ValueError("expected an untested helper index in 0..3")
        observed = _probe(self.__bits[i], ("check", f"helper-{i}"))
        self.__used.add(i)
        self.calls.append([i, observed])
        return observed

    def truth(self):
        """Evaluator only."""
        return self.__targets

    def values(self):
        """Evaluator only."""
        return extract(self.queries, self.__targets)
