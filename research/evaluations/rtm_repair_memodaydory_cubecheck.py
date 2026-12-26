"""Independent three-factor audit by successive one-axis differences."""

from numbers import Integral


def verify(values) -> tuple[int, ...]:
    """Return eight origin coefficients and four contrasts at the full setting.

    The input mask bits denote conversion, early write and deferred write.
    Each axis replaces (off, on) by (off, on - off), so its upper face
    records dependence on that factor, including mixed differences.
    """
    given = tuple(values)
    if len(given) != 8:
        raise ValueError("Expected all eight corners in mask order")
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in given):
        raise TypeError("Hits must be integers")
    v = tuple(map(int, given))
    if any(x not in (0, 1) for x in v):
        raise ValueError("Hits must be zero or one")
    coef = list(v)
    for stride in (1, 2, 4):
        for start in range(0, 8, 2 * stride):
            for i in range(start, start + stride):
                coef[i + stride] -= coef[i]
    full = v[7]
    adjacent = (v[6], v[5], v[3])
    local = int(full > max(adjacent)) - int(full < min(adjacent))
    unique = int(full > max(v[:7])) - int(full < min(v[:7]))
    return (*coef, local, unique, full - v[1], full - v[6])
