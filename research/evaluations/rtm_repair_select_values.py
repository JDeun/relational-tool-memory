"""Independent input errors across parsing, paths, sampling and arithmetic."""

import bisect
import io
import ipaddress
import random
import time
import uuid
from decimal import Context
from pathlib import PurePosixPath


def pairs():
    """Each operation receives valid, past, near, far and two probe inputs."""
    return [
        (
            (
                "ipaddress.IPv4Network",
                ipaddress.IPv4Network,
                (
                    "192.0.2.0/24",
                    "192.0.2.3/24",
                    "192.0.2.6/24",
                    "192.0.2.0/33",
                    "192.0.2.9/24",
                    "192.0.2.0/34",
                ),
            ),
            ("uuid.UUID", uuid.UUID, ("a" * 32, "ab", "cd", "z" * 32, "ef", "g" * 32)),
        ),
        (
            (
                "random.Random.choices",
                lambda x: random.Random(10).choices("abc", weights=x),
                ((1, 2, 3), (0, 0, 0), (-1, 0, 0), (3,), (-2, 0, 0), (2, 3)),
            ),
            (
                "io.BytesIO.seek",
                lambda x: io.BytesIO(b"xyz").seek(*x),
                ((1, 0), (-2, 0), (-3, 0), (1, 7), (-4, 0), (2, 9)),
            ),
        ),
        (
            (
                "PurePosixPath.with_name",
                lambda x: PurePosixPath(x[0]).with_name(x[1]),
                (
                    ("home/a", "b"),
                    ("home/b", "c/d"),
                    ("home/c", "g/h"),
                    ("/", "f"),
                    ("home/d", "q/r"),
                    (".", "x"),
                ),
            ),
            (
                "time.strptime",
                lambda s: time.strptime(s, "%Y-%m-%d"),
                (
                    "2019-12-01",
                    "2019-02-29",
                    "2021-02-29",
                    "2021-11-01X",
                    "2023-02-29",
                    "2023-06-11?",
                ),
            ),
        ),
        (
            (
                "decimal.Context.divide",
                lambda args: Context().divide(*args),
                ((12, 3), (1, 0), (2, 0), (0.25, 5), (3, 0), (2.5, 8)),
            ),
            (
                "bisect.insort_right",
                lambda args: bisect.insort_right([2, 4, 8], 3, lo=args[0], hi=args[1]),
                ((0, 3), (-1, 2), (-2, 3), (0, 9), (-4, 3), (1, 11)),
            ),
        ),
    ]
