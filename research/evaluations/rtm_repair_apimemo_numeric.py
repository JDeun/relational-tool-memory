"""Paired numeric APIs, each with a past call, a probe and a fresh request."""

import bisect
import heapq
import math
import operator
import statistics


def _pair(left, right, past, probe, request):
    name_a, first = left
    name_b, second = right

    def run(args):
        return repr(args), repr(first(*args)), repr(second(*args))

    return name_a, name_b, run(past), run(probe), run(request)


def entries() -> tuple:
    return (
        _pair(
            ("builtins.min", min),
            ("builtins.max", max),
            ([7, 3, 9],),
            ([1, 5, -2],),
            ([6, 10, 4],),
        ),
        _pair(
            ("math.lcm", math.lcm),
            ("math.gcd", math.gcd),
            (6, 8),
            (9, 15),
            (10, 25),
        ),
        _pair(
            ("statistics.mean", statistics.mean),
            ("statistics.median", statistics.median),
            ([1, 3, 11],),
            ([4, 10, 10],),
            ([2, 2, 17],),
        ),
        _pair(
            ("statistics.mode", statistics.mode),
            ("statistics.median_low", statistics.median_low),
            ([1, 1, 4, 6, 9],),
            ([2, 5, 6, 8, 8],),
            ([0, 0, 3, 5, 7],),
        ),
        _pair(
            ("operator.add", operator.add),
            ("operator.sub", operator.sub),
            (8, 3),
            (2, -4),
            (9, -5),
        ),
        _pair(
            ("operator.mul", operator.mul),
            ("operator.pow", operator.pow),
            (2, 3),
            (-3, 3),
            (5, 2),
        ),
        _pair(
            ("operator.mod", operator.mod),
            ("operator.floordiv", operator.floordiv),
            (23, 5),
            (17, 8),
            (62, 9),
        ),
        _pair(
            ("operator.xor", operator.xor),
            ("operator.and_", operator.and_),
            (5, 6),
            (8, 9),
            (10, 7),
        ),
        _pair(
            ("operator.lshift", operator.lshift),
            ("operator.rshift", operator.rshift),
            (3, 1),
            (-8, 2),
            (15, 2),
        ),
        _pair(
            ("bisect.bisect_left", bisect.bisect_left),
            ("bisect.bisect_right", bisect.bisect_right),
            ([2, 4, 6], 2),
            ([1, 2, 5, 7], 5),
            ([1, 2, 3, 4, 7], 7),
        ),
        _pair(
            ("heapq.nlargest", heapq.nlargest),
            ("heapq.nsmallest", heapq.nsmallest),
            (2, [7, 4, 8]),
            (2, [3, 6, 5]),
            (2, [2, 1, 9]),
        ),
        _pair(
            ("operator.itemgetter(0, 1)", operator.itemgetter(0, 1)),
            ("operator.itemgetter(1, 2)", operator.itemgetter(1, 2)),
            ([8, 2, 7],),
            ([1, 3, 9],),
            ([6, 5, 4],),
        ),
        _pair(
            ("operator.itemgetter(0)", operator.itemgetter(0)),
            ("operator.itemgetter(-1)", operator.itemgetter(-1)),
            ([8, 5, 4],),
            ([2, 0, 7],),
            ([5, 3, 1],),
        ),
        _pair(
            ("builtins.sum", sum),
            ("math.prod", math.prod),
            ([2, 3, 4],),
            ([3, -2, 4],),
            ([1, 2, 5],),
        ),
        _pair(
            ("operator.countOf", operator.countOf),
            ("operator.getitem", operator.getitem),
            ([1, 5, 1], 1),
            ([4, 7, 9], 2),
            ([8, 7, 0], 0),
        ),
        _pair(
            ("math.ceil", math.ceil),
            ("math.floor", math.floor),
            (-1.25,),
            (3.5,),
            (6.25,),
        ),
    )
