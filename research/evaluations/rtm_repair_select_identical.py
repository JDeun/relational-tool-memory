"""Three pairs with indistinguishable historical exception types and messages."""

import datetime
import math
import statistics


def pairs():
    """Inputs are clean, historical, near, far, near probe and far probe."""
    return [
        (
            (
                "math.exp",
                math.exp,
                (1.5, "small", "medium", 800, "large", 900),
            ),
            (
                "math.log1p",
                math.log1p,
                (0.25, "one", "two", -2, "three", -4),
            ),
        ),
        (
            (
                "datetime.date",
                lambda fields: datetime.date(*fields),
                (
                    (2024, 2, 29),
                    (2025, 13, 4),
                    (2024, 14, 6),
                    (2025, 2, 30),
                    (2026, 15, 8),
                    (2026, 4, 31),
                ),
            ),
            (
                "datetime.datetime",
                lambda fields: datetime.datetime(*fields, tzinfo=datetime.UTC),
                (
                    (2025, 3, 8, 10),
                    (2025, 0, 7, 9),
                    (2026, 14, 5, 11),
                    (10000, 3, 4, 8),
                    (2025, 16, 6, 13),
                    (12000, 4, 9, 7),
                ),
            ),
        ),
        (
            (
                "statistics.mean",
                statistics.mean,
                ((10, 12, 15), 10, 12, (), 15, []),
            ),
            (
                "statistics.median",
                statistics.median,
                ((7, 5, 8), 7, 5, [], 8, ()),
            ),
        ),
    ]
