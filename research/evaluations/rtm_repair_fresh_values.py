"""Fresh numerical and collection operations with independent local inputs."""

import calendar
import cmath
import datetime
import heapq
import itertools
import math
import operator
import random
import statistics
from collections import ChainMap
from fractions import Fraction


def pairs():
    """Return good, historical, near, far and two corresponding probe inputs."""
    return [
        (
            (
                "math.factorial",
                math.factorial,
                (6, -1, -3, 1.5, -6, 3.5),
            ),
            (
                "statistics.correlation",
                lambda sample: statistics.correlation((2, 5, 7), sample),
                ((3, 6, 8), (4, 4, 4), (7, 7, 7), 5, (8, 8, 8), 9),
            ),
        ),
        (
            (
                "datetime.time",
                lambda hour: datetime.time(hour, 30),
                (13, 24, 25, "noon", 27, "midnight"),
            ),
            (
                "random.Random.sample",
                lambda size: random.Random(19).sample(("ice", "tea", "milk"), size),
                (2, 4, 7, 1.25, 9, 2.75),
            ),
        ),
        (
            (
                "heapq.heapreplace",
                lambda x: heapq.heapreplace(x[0][:], x[1]),
                (([1, 2, 4], 3), ([], 4), ([], 8), ((1, 3), 2), ([], 7), ((2, 6), 4)),
            ),
            (
                "operator.floordiv",
                lambda numbers: operator.floordiv(*numbers),
                ((25, 4), (12, 0), (13, 0), (10, "two"), (14, 0), (8, "four")),
            ),
        ),
        (
            (
                "itertools.islice",
                lambda x: tuple(itertools.islice(x[0], 0, 3, x[1])),
                (
                    ("purple", 2),
                    ("pink", 0),
                    ("blue", -1),
                    (17, 1),
                    ("gold", -2),
                    (37, 2),
                ),
            ),
            (
                "fractions.Fraction.limit_denominator",
                Fraction(31, 7).limit_denominator,
                (5, 0, -1, "low", -5, "high"),
            ),
        ),
        (
            (
                "collections.ChainMap.pop",
                lambda key: ChainMap({"red": 2}, {"green": 3}).pop(key),
                ("red", "item1", "item2", ["red"], "item3", ["green"]),
            ),
            (
                "builtins.int",
                lambda text: int(text, 10),
                ("2024", "2024A", "2024B", 1.5, "2024C", 2.75),
            ),
        ),
        (
            (
                "calendar.weekday",
                lambda day: calendar.weekday(2025, 2, day),
                (12, 29, 30, ("day",), 31, ("date",)),
            ),
            (
                "cmath.phase",
                cmath.phase,
                (3 + 4j, 10**320, 10**330, "west", 10**340, "east"),
            ),
        ),
    ]
