"""CHAMOIS. Scalar arithmetic and retained elements after the four-token repair."""

import json
from typing import NamedTuple


class Ops(NamedTuple):
    mul: int
    add: int

    def plus(self, other):
        return Ops(self.mul + other.mul, self.add + other.add)

    def times(self, copies):
        return Ops(self.mul * copies, self.add * copies)


class Shape(NamedTuple):
    keys: int = 3
    values: int = 2
    heads: int = 4
    updates: int = 3
    key_groups: int = 2


ZERO = Ops(0, 0)
DEFAULT = Shape()
LENGTHS = (1, 3, 5, 9, 32, 128)


def route(prepare, online, baseline, delta, retained, repeated, output):
    """Immutable inputs plus one live correction. Do not charge output twice."""
    return {
        "prepare": prepare._asdict(),
        "online": online._asdict(),
        "once": prepare.plus(online)._asdict(),
        "elements": {
            "baseline": baseline,
            "delta": delta,
            "retained": retained,
            "retained_expanded": repeated,
            "inputs": baseline + delta + retained,
            "inputs_expanded": baseline + delta + repeated,
            "output": output,
        },
    }


def costs(length, shape=DEFAULT):
    d, v, h, j, g = shape
    if length < 1 or min(shape) < 1 or h % g:
        raise ValueError("invalid length or head grouping")
    # Forward update per head: z = beta * (k.T @ delta), delta -= k @ z.T.
    # Reverse update per head: a = beta * dot(k, w), w -= k * a.
    # The decay multiplies the entire matrix or direction only once per token.
    forward_step = Ops(d * v + j * (2 * d + 1) * v, j * (2 * d - 1) * v)
    reverse_step = Ops(d + j * (2 * d + 1), j * (2 * d - 1))
    forward = forward_step.times(h * length)
    reverse = reverse_step.times(h * length)
    matrix = h * d * v
    raw = h * v
    # delta.T @ direction + original raw (no additional query normalization).
    read = Ops(d * raw, (d - 1) * raw + raw)
    merge = Ops(0, matrix)
    # Only keys and the original final query are shared within each group.
    shared = length * (g * j * d + h * j + h)
    expanded = length * (h * j * d + h * j + h)
    tail_query = g * d
    repeated_query = h * d
    # A transported direction depends on the value head's beta and decay.
    # To keep the full linear map, transport all d coordinate directions.
    directions = h * d
    basis = h * d * d
    return {
        "trace": {
            "keys": length * g * j * d,
            "keys_expanded": length * h * j * d,
            "beta": length * h * j,
            "decay": length * h,
            "total": shared,
            "total_expanded": expanded,
            "query": tail_query,
            "query_expanded": repeated_query,
        },
        "raw": {
            "forward": route(
                ZERO,
                forward.plus(read),
                raw,
                matrix,
                shared + tail_query,
                expanded + repeated_query,
                raw,
            ),
            "reverse": route(
                ZERO,
                reverse.plus(read),
                raw,
                matrix,
                shared + tail_query,
                expanded + repeated_query,
                raw,
            ),
            "prepared_direction": route(
                reverse, read, raw, matrix, directions, directions, raw
            ),
        },
        "matrix": {
            "forward": route(
                ZERO, forward.plus(merge), matrix, matrix, shared, expanded, matrix
            ),
            # Each output row uses one of the transported basis directions;
            # its final addition merges into the old matrix, not the raw read.
            "prepared_basis": route(
                reverse.times(d), read.times(d), matrix, matrix, basis, basis, matrix
            ),
        },
    }


def evaluate():
    return {
        "shape": DEFAULT._asdict(),
        "lengths": {str(n): costs(n) for n in LENGTHS},
        "scope": {
            "given": [
                "delta after four tokens",
                "stored exponential decays",
                "ordered normalized keys and coefficients",
                "prescaled final query and baseline raw for a read",
                "baseline final matrix for a matrix correction",
            ],
            "units": "One scalar multiply-add contributes one multiply and one add. Subtraction is an add.",
            "preparation": "Prepared paths discard the trace after building the direction or basis. Repeated edits share preparation only for the same suffix and fixed projections.",
            "storage": "Logical inputs and output size separately. No scratch, allocator, time, or peak-memory estimate.",
            "excluded": [
                "first four tokens",
                "normalization",
                "nonlinear operations",
                "gate",
                "output projection",
            ],
            "single_direction_recovers_matrix": False,
            "same_cost_for_direct": True,
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
