"""HEATHER. Choose whether to request a sign without access to test outcomes."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_poppy as p


def scores(m, f):
    a, b, c = m
    x, y, z = f
    return x * a + y * b + z * c, x + y * c + z * b, x * c + y + z * a


def choice(vals):
    before, r, c = vals
    rewards = (abs(before), abs(r) - 1 / 16, abs(c) - 1 / 16)
    a = rewards.index(max(rewards))
    return str(2 * a + int(vals[a] > 0)), str(int(before > 0))


def predict(m, contexts):
    codes, stop = zip(*(choice(scores(m, f)) for f in contexts), strict=True)
    return "".join(codes), "".join(stop)


def pack(estimates, inputs):
    contexts = inputs["contexts"]
    out = {"predictions": {}, "stops": {}}
    for n, rows in estimates.items():
        for part in out.values():
            part[n] = {}
        for method in p.METHODS:
            rules = [predict(row[method], contexts) for row in rows]
            out["predictions"][n][method], out["stops"][n][method] = zip(
                *rules, strict=True
            )
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            pack(*(json.loads(Path(f).read_text()) for f in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
