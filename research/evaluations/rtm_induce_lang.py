"""A two-input, list-valued subset of the DeepCoder operations.

Semantics reference:
https://github.com/google-research/google-research/blob/master/latent_programmer/tasks/deepcoder/deepcoder_dsl.py#L579-L647
The second list stays fixed. Drop removes one item. Arithmetic uses Python ints.
"""

from collections.abc import Sequence
from itertools import accumulate
from operator import add, sub

Vector = tuple[int, ...]
Row = tuple[Vector, Vector]
Code = tuple[int, ...]
Signature = tuple[Vector, ...]

OPS = (
    "reverse",
    "sort",
    "even",
    "positive",
    "negate",
    "increment",
    "double",
    "prefix",
    "drop",
    "add",
    "sub",
    "max",
)


def step(op: int, x: Vector, z: Vector) -> Vector:
    """Execute a single operation. Binary operations stop at the shorter list."""
    if op == 0:
        return x[::-1]
    if op == 1:
        return tuple(sorted(x))
    if op == 2:
        return tuple(v for v in x if v % 2 == 0)
    if op == 3:
        return tuple(v for v in x if v > 0)
    if op == 4:
        return tuple(-v for v in x)
    if op == 5:
        return tuple(v + 1 for v in x)
    if op == 6:
        return tuple(2 * v for v in x)
    if op == 7:
        return tuple(accumulate(x))
    if op == 8:
        return x[1:]
    if op == 9:
        return tuple(map(add, x, z))
    if op == 10:
        return tuple(map(sub, x, z))
    if op == 11:
        return tuple(map(max, x, z))
    raise ValueError(f"invalid operation {op!r}")


def program(code: Code, row: Row) -> Vector:
    x, z = row
    for op in code:
        x = step(op, x, z)
    return x


def extend(op: int, current: Signature, rows: Sequence[Row]) -> Signature:
    return tuple(step(op, x, row[1]) for x, row in zip(current, rows, strict=True))


def enumerate_all(rows: Sequence[Row], depth: int = 3) -> dict[Signature, Code]:
    """Find the shortest, lexicographically first program for each signature.

    For fixed rows, equal signatures stay equal under every common suffix.
    Breadth-first expansion in opcode order can therefore discard later copies.
    Equality only applies on the supplied inputs.
    """
    if depth < 0:
        raise ValueError("depth must be nonnegative")
    rows = tuple(rows)
    start = tuple(x for x, _ in rows)
    found: dict[Signature, Code] = {start: ()}
    frontier = [start]
    for _ in range(depth):
        following = []
        for current in frontier:
            code = found[current]
            for op in range(len(OPS)):
                result = extend(op, current, rows)
                if result not in found:
                    found[result] = code + (op,)
                    following.append(result)
        if not following:
            break
        frontier = following
    return found
