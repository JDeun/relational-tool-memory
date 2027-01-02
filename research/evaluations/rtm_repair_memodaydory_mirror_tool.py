"""Standalone binary tool environment for two independent families of worlds."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Device:
    base: int
    rule: int
    independent: bool

    def __post_init__(self):
        if (
            type(self.independent) is not bool
            or type(self.base) is not int
            or type(self.rule) is not int
        ):
            raise TypeError("Expected integer law and base, Boolean family")
        if not 0 <= self.base < 256 or not 0 <= self.rule < (
            16 if self.independent else 4
        ):
            raise ValueError("Invalid environment")

    def __call__(self, x, s):
        if (
            type(x) is not int
            or x not in range(8)
            or type(s) is not int
            or s not in (0, 1)
        ):
            raise ValueError("Bad tool input")
        a, b, c = x >> 2, (x >> 1) & 1, x & 1
        if self.independent:
            effect = a if a == b else (self.rule >> (x - 2)) & 1
        else:
            effect = (a, b)[(self.rule >> c) & 1]
        return ((self.base >> x) & 1) ^ (s & effect)


def environments(independent):
    for base in range(256):
        for rule in range(16 if independent else 4):
            for x in range(2, 6):
                yield Device(base, rule, independent), x
