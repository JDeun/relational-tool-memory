"""Pure algebraic fixtures independent of all experimental episodes."""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

from rtm_repair_memodaydory_tri_counts import joint, posterior


def cases():
    for h, p, r, x, u in product((1, 3), range(2), range(16), range(16), range(16)):
        yield 4, h, p, r, x, u, (1, 1, 1, 1)
    ratios = (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 2, 4, 3),
        (7, 0, 2, 1),
    )
    for n in (5, 7, 12, 64):
        high = 1 << (n - 1)
        for i in range(48):
            mask = 2 * high - 1
            h = high | (i // 6 % 2)
            p = i // 12 % 2
            r = (i * 331 + 31) & mask
            x = (high ^ (i * 199 + 9)) & mask
            u = (mask - i * 43) & mask
            yield n, h, p, r, x, u, ratios[i % 6]


def render(probs, risk):
    def encode(q):
        return str(q.numerator) if q.denominator == 1 else str(q)

    def pair(q):
        return None if q is None else list(map(encode, q))

    return [*map(encode, probs), pair(risk(probs, 0)), pair(risk(probs, 1))]


def write(path):
    with path.open("x") as f:
        for arguments in cases():
            y = joint(*arguments)
            f.write(json.dumps(render(y, posterior), separators=(",", ":")) + "\n")


def audit(path):
    from rtm_repair_memodaydory_tri_oracle import oracle, risk

    records = {}
    with path.open() as f:
        for args, line in zip(cases(), f, strict=True):
            table = oracle(*args)
            if (
                json.loads(line) != render(table, risk)
                or min(table) < 0
                or sum(table) != 1
            ):
                raise ValueError("Oracle mismatch")
            r = records.setdefault(
                args[0],
                {
                    "rows": 0,
                    "impossible": 0,
                    "strictlyUseful": 0,
                    "unchanged": 0,
                    "certainBefore": 0,
                },
            )
            r["rows"] += 1
            for b in (0, 1):
                result = risk(table, b)
                if result is None:
                    r["impossible"] += 1
                else:
                    prob, loss = result
                    prior = prob * (1 - prob)
                    if not Fraction(0) <= loss <= prior:
                        raise ValueError(
                            "Conditional variance cannot increase in expectation"
                        )
                    r["certainBefore"] += int(not prior)
                    r["unchanged" if prior == loss else "strictlyUseful"] += 1
    return records


if __name__ == "__main__":
    dest = Path(sys.argv[2])
    if sys.argv[1] == "seal":
        write(dest)
    elif sys.argv[1] == "audit":
        print(json.dumps(audit(dest), sort_keys=True, indent=2))
    else:
        raise ValueError("Unknown phase")
