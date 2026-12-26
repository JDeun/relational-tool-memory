"""R8335. Freeze the complete answer tree for each independent intervention."""

import json

import numpy as np
import rtm_repair_memotwin_data as p
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memodispute_policy import fingerprint
from rtm_repair_memopair_support import table
from rtm_repair_memotwin_bound import audit

io, PINS = p.io, p.PINS
DEST = p.file(8335, "policy")
eq = np.testing.assert_array_equal
NAMES = (
    "one0",
    "one1",
    "repeat0",
    "hard0",
    "hard1",
    "without",
    "free0",
    "free1",
    "stale0",
    "stale1",
    "both00",
    "both01",
    "both10",
    "both11",
)


def raw(j):
    name = p.MODELS[j]
    path = p.file(8333 + j, name)
    x = io.load(path, PINS[8333 + j])
    eq(json.loads(path.read_text())["arms"], NAMES)
    prior = io.load(p.p.last.previous.file(8240 + j, name), PINS[8240 + j])
    eq(x["fingerprint"], fingerprint(prior, "slot"))
    return x, prior


def choices(y):
    dist = (y[:, None] != table()).sum(2)
    support = np.isin(dist, [1, 3])
    questions = support.astype(int) @ table() == 2
    choice = questions.argmax(1)
    first = table()[:, choice].T
    one = support[:, None, :] & (first[:, None, :] == np.arange(2)[None, :, None])
    eq(one.sum(-1), 2)
    follow = (one.astype(int) @ table() == 1).argmax(-1)
    second = table()[:, follow].transpose(1, 2, 0)
    both = one[:, :, None, :] & (
        second[:, :, None, :] == np.arange(2)[None, None, :, None]
    )
    eq(both.sum(-1), 1)
    return {
        "choice": choice,
        "follow": follow,
        "support": support,
        "one": one,
        "resolved": both.argmax(-1),
        "near": dist.argmin(1),
    }


def trace(x, v):
    eq(x["generalMax"].shape, (120,))
    eq(x["generalMax"], 0)
    eq(x["testLogits"].shape, (128, 8, 14, 2))
    eq(x["testLogits"][:, :, 0], x["testLogits"][:, :, 2])
    eq(x["blindLogits"].shape, (32, 8, 2, 2))
    code = np.column_stack(
        (v["language"][128:], v["episode"], v["bits"][128:].reshape(128, -1))
    )
    unique, idx, inv, count = np.unique(
        code, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    eq(count, 4)
    eq(x["blindIndex"], idx)
    eq(x["inverse"], inv.reshape(-1))
    eq(unique[x["inverse"]], code)
    for part, n in (("test", 128), ("train", 128), ("blind", 32)):
        limits = x[part + "Bounds"]
        seq = x[part + "Tokens"]
        eq(limits.shape, (n * 8, 2))
        if (
            len(seq) != n * 8
            or not (limits[:, 1] > limits[:, 0]).all()
            or not (limits[:, 1] < seq.shape[1]).all()
        ):
            raise ValueError("Missing conditional span")
    actions = x["testLogits"].argmax(-1).astype(bool)
    blind = x["blindLogits"].argmax(-1).astype(bool)
    return {
        "one": actions[:, :, :2].transpose(0, 2, 1),
        "two": actions[:, :, 10:14].transpose(0, 2, 1).reshape(128, 2, 2, 8),
        "blind": blind[x["inverse"]].transpose(0, 2, 1),
        "without": actions[:, :, 5],
        "general": x["generalMax"].max(),
        "restored": np.asarray(
            np.array_equal(x["testLogits"][:, :, 0], x["testLogits"][:, :, 2])
        ),
    }


def report():
    v = io.load(p.DEST, PINS[8332])
    y = v["episode"]
    tree = choices(y)
    full = table().repeat(8, axis=0)
    full[np.arange(64), np.arange(64) % 8] ^= 1
    eq(np.unique(full, axis=0).shape, (64, 8))
    bound = audit(full)
    for k, values in choices(full).items():
        if k in bound:
            eq(values, bound[k])
    eq(bound["ceilings"], np.tile([0.25, 0.5, 1], (64, 1)))
    out = stack([trace(raw(j)[0], v) for j in range(2)])
    return {
        "run": 8335,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8240, 8241, 8332, 8333, 8334)],
        "layout": "Commit questions, answers under each branch and neutral forecasts. No selected replies or test labels.",
    }, {
        **out,
        **{"tree" + k: value for k, value in tree.items()},
        "states": p.states(v["bits"][128:]),
        "ceilings": bound["ceilings"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
