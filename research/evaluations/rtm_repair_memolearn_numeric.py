"""Held-out numeric and collection operators for the execution-memory panel."""

import math
import operator
import statistics
from collections import Counter
from itertools import chain, dropwhile, groupby


def _pair(left, right, past, probe, request):
    name_a, first = left
    name_b, second = right
    rows = []
    for args in (past, probe, request):
        a, b = first(*args), second(*args)
        if type(a) is not type(b) or a == b:
            raise ValueError("Expected two distinct outcomes of the same type")
        rows.append((repr(args), repr(a), repr(b)))
    return name_a, name_b, *rows


def entries() -> tuple:
    return (
        _pair(
            ("math.comb", math.comb),
            ("math.perm", math.perm),
            (6, 2),
            (7, 4),
            (9, 3),
        ),
        _pair(
            ("int.bit_length", int.bit_length),
            ("int.bit_count", int.bit_count),
            (18,),
            (71,),
            (256,),
        ),
        _pair(
            ("operator.invert", operator.invert),
            ("operator.neg", operator.neg),
            (12,),
            (-5,),
            (0,),
        ),
        _pair(
            ("statistics.stdev", statistics.stdev),
            ("statistics.variance", statistics.variance),
            ([1.0, 3.0, 5.0],),
            ([0.0, 0.5, 1.0],),
            ([0.0, 5.0, 10.0],),
        ),
        _pair(
            ("math.factorial", math.factorial),
            ("math.isqrt", math.isqrt),
            (3,),
            (5,),
            (9,),
        ),
        _pair(
            ("math.dist", math.dist),
            ("statistics.covariance", statistics.covariance),
            ([1, 2], [4, 6]),
            ([1, 5], [7, 13]),
            ([3, 8], [3, 1]),
        ),
        _pair(
            ("complex.real", lambda z: z.real),
            ("builtins.abs", abs),
            (3 + 4j,),
            (-8 + 6j,),
            (12 - 5j,),
        ),
        _pair(
            ("math.copysign", math.copysign),
            ("math.ldexp", math.ldexp),
            (1.5, -1),
            (-2.5, 2),
            (3.25, 1),
        ),
        _pair(
            ("list(reversed(values))", lambda xs: list(reversed(xs))),
            ("builtins.sorted", sorted),
            ([3, 1, 9],),
            ([4, 8, 1],),
            ([6, 2, 5],),
        ),
        _pair(
            ("list(dict.fromkeys(values))", lambda xs: list(dict.fromkeys(xs))),
            ("itertools.groupby run keys", lambda xs: [k for k, _ in groupby(xs)]),
            ([1, 1, 3, 1, 4],),
            ([2, 6, 6, 5, 2],),
            ([8, 4, 8, 4],),
        ),
        _pair(
            ("sorted set difference", lambda a, b: sorted(set(a).difference(b))),
            ("sorted set union", lambda a, b: sorted(set(a).union(b))),
            ([1, 5], [3, 5]),
            ([4, 8], [2, 3]),
            ([6, 7], [6, 9]),
        ),
        _pair(
            ("list(itertools.chain(a, b))", lambda a, b: list(chain(a, b))),
            (
                "interleave with zip",
                lambda a, b: list(chain.from_iterable(zip(a, b, strict=True))),
            ),
            ([1, 4], [2, 9]),
            ([8, 7], [6, 3]),
            ([5, 2], [4, 0]),
        ),
        _pair(
            ("itertools.dropwhile(bool, values)", lambda xs: list(dropwhile(bool, xs))),
            ("filter(bool, values)", lambda xs: list(filter(bool, xs))),
            ([2, 0, 3, 0, 1],),
            ([5, 1, 0, 2],),
            ([9, 0, 7, 6],),
        ),
        _pair(
            ("list(dict.keys())", lambda d: list(d.keys())),
            ("list(dict.values())", lambda d: list(d.values())),
            ({3: 5, 1: 7},),
            ({8: 2, 9: 4},),
            ({6: 1, 0: 3},),
        ),
        _pair(
            ("len(set(values))", lambda xs: len(set(xs))),
            ("builtins.len", len),
            ([1, 1, 1, 1],),
            ([3, 3, 3, 6, 6],),
            ([8, 7, 4, 8, 7, 4],),
        ),
        _pair(
            ("dict(enumerate(values))", lambda xs: dict(enumerate(xs))),
            ("dict(collections.Counter(values))", lambda xs: dict(Counter(xs))),
            ([3, 1, 3],),
            ([5, 8, 8],),
            ([9, 9, 2],),
        ),
    )
