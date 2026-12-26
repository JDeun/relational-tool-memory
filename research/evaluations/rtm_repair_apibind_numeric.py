"""Sixteen pairs of public standard library calls on identical numeric inputs."""

import bisect
import builtins
import heapq
import math
import operator
import statistics


def _pair(module, first, second, *args):
    # Compiled functions can report private modules such as _bisect or _operator.
    arguments = ", ".join(map(repr, args))
    left = f"{module.__name__}.{first.__name__}({arguments})"
    right = f"{module.__name__}.{second.__name__}({arguments})"
    return left, right, repr(first(*args)), repr(second(*args))


def entries() -> tuple[tuple[str, str, str, str], ...]:
    return (
        _pair(math, math.gcd, math.lcm, 18, 24),
        _pair(math, math.perm, math.comb, 7, 3),
        _pair(math, math.floor, math.trunc, -2.75),
        _pair(
            statistics, statistics.median_high, statistics.median_low, [4, 11, 14, 20]
        ),
        _pair(statistics, statistics.mean, statistics.mode, [7, 7, 15, 23]),
        _pair(statistics, statistics.variance, statistics.pvariance, [2, 2, 8]),
        _pair(operator, operator.sub, operator.add, 38, 12),
        _pair(operator, operator.mod, operator.floordiv, 509, 21),
        _pair(operator, operator.lshift, operator.rshift, 36, 2),
        _pair(operator, operator.and_, operator.or_, 26, 23),
        _pair(bisect, bisect.bisect_right, bisect.bisect_left, [1, 3, 3, 9], 3),
        _pair(heapq, heapq.nsmallest, heapq.nlargest, 2, [9, 2, 7, 3]),
        _pair(operator, operator.indexOf, operator.countOf, [7, 9, 5, 5, 5, 5], 5),
        _pair(builtins, builtins.max, builtins.min, [16, 19, 21]),
        _pair(operator, operator.mul, operator.pow, 5, 4),
        _pair(builtins, builtins.any, builtins.all, [1, 0, 1]),
    )
