"""HADAR. Compare longer histories and controlled external calibrations."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_algol as a
import rtm_repair_memodaydory_zenith as z


def first(gain, count):
    if gain <= 0 or count == 0:
        return None
    return int(Q(count, 128) // gain) + 1


def intervention(side):
    if side == "none":
        return ((1, 1),)
    sign = {"U": 1, "D": -1}[side]
    hit = 43 + 6 * sign, 43 + 3 * sign
    return hit, tuple(50 - x for x in hit)


def weighted(laws, horizon, side):
    for weights in intervention(side):
        for left, right in zip(laws["A"][horizon], laws["B"][horizon], strict=True):
            u, d = (
                x * weights[0] + y * weights[1]
                for x, y in zip(left, right, strict=True)
            )
            yield u, d, max(sum(left) * weights[0], sum(right) * weights[1])


def compare(book, laws, side, horizon):
    correct = mass = hit = value = 0
    for u, d, right in weighted(laws, horizon, side):
        mass += u + d
        correct += right
        line = book.raw(Q(u, u + d))
        hit += u * line[0] + d * line[4]
        value += u * line[3] + d * line[7]
    return {
        "explanation": Q(correct, mass),
        "H": Q(hit, mass * 128 * book.mass),
        "net": Q(value, mass * 128 * book.mass),
    }


def study():
    book = z.compile_book()
    out = {}
    for n in range(3, 9):
        law = a.laws(n)
        for side in ("none", "U", "D") if n == 3 else ("none",):
            key = side if side != "none" else str(n)
            cost_units = n - 3 + int(side != "none")
            row = {"units": cost_units}
            for h in ("now", "next"):
                result = compare(book, law, side, h)
                gain = result["net"] - out["3"][h]["net"] if key != "3" else Q(0)
                if gain < 0:
                    raise ArithmeticError("nested experiment lost value")
                row[h] = {**result, "gain": gain, "first_paid": first(gain, cost_units)}
            if row["now"]["explanation"] != row["next"]["explanation"]:
                raise ArithmeticError("observation law")
            out[key] = row
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
