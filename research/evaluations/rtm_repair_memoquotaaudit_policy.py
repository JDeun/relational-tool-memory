"""R8077. Freeze public actions before scoring any stream outcomes."""

import numpy as np
import rtm_repair_memoquotabatch_data as base
from rtm_repair_memoquotaaudit_cases import build
from rtm_repair_memoquotaaudit_filter import infer

io, PINS = base.io, base.PINS
REG = "0068522393c613364a4b538d7dc5f8009b1fb4a7"
SEED = 807701
ARMS = ("trust", "ignore", "local", "pooled", "bayes", "margin")
READERS = ("qwen", "gemma", "direct")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotaaudit-{label}.json"


DEST = file(8077, "policy")


def catalogue(d, y):
    rows = d["site"] == "south"
    bits = np.column_stack(
        [
            d["transport"][rows] == "mcp",
            d["preferred"][rows] == "slate",
            *(d[k][rows] for k in ("reliability", "past", "current", "probe")),
        ]
    ).astype(int)
    raw = y["pred"][:, :, [7, 5, 0]].transpose(1, 2, 0, 3)
    table = np.full((2,) * 6 + (3, 3, 2), -1, np.int16)
    for i, b in enumerate(bits):
        value = table[tuple(b)]
        if value[0, 0, 0] >= 0:
            np.testing.assert_array_equal(value[:, :2], raw[i])
            np.testing.assert_array_equal(value[1:, 2], y["direct"][i, [2, 0]])
        value[:, :2] = raw[i]
        value[1:, 2] = y["direct"][i, [2, 0]]
    for b in bits:
        flip = b.copy()
        flip[3] ^= 1
        v = table[tuple(b)]
        opposite = table[tuple(flip)][2]
        np.testing.assert_array_equal(v[0, :2], opposite[:2])
        v[0, 2] = opposite[2]
    return table


def choose(table, public, choices):
    n, t, _r, k = public.shape
    if (
        k != 6
        or choices.shape != (n, t, 2, len(ARMS))
        or not np.isin(choices, [-1, 0, 1]).all()
        or not np.isin(public, [0, 1]).all()
    ):
        raise ValueError("Unexpected observations or directions")
    transport = public[..., 0]
    direction = choices[
        np.arange(n)[:, None, None], np.arange(t)[None, :, None], transport
    ]
    ix = tuple(public[..., j, None] for j in range(k))
    result = table[(*ix, direction.astype(int) + 1)]
    if np.any(result < 0):
        raise ValueError("Missing public action")
    return result


def decide(table, public, audit):
    beliefs = infer(audit)
    return {
        "public": public,
        "audit": audit,
        **beliefs,
        "actions": choose(table, public, beliefs["choices"]),
    }


def report():
    d = io.load(base.DEST, PINS[8062])
    y = io.load(base.file(8065, "policy"), PINS[8065])
    data = build(SEED)
    return {
        "run": 8077,
        "registration": REG,
        "sources": [PINS[8062], PINS[8065]],
        "seed": SEED,
        "arms": ARMS,
        "readers": READERS,
        "layout": "Actions indexed by stream, block, row, controller, frozen reader, lane and amount. Prior audits only. No state, permission, target or realized scored reward in policy.",
    }, decide(catalogue(d, y), data["public"], data["audit"])


if __name__ == "__main__":
    io.save(DEST, *report())
