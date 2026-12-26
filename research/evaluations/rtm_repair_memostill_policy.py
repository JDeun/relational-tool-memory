"""R8353. Freeze all policies before opening the validator responses."""

import json

import numpy as np
import rtm_repair_memostill_data as p
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memodispute_policy import fingerprint
from rtm_repair_memopair_support import table
from rtm_repair_memostill_cross import scores
from rtm_repair_memostill_slots import verify
from rtm_repair_memotwintext_policy import credentials

io, PINS = p.io, p.PINS
DEST = p.file(8353, "policy")
eq = np.testing.assert_array_equal
NAMES = (
    "hard",
    "withoutCheck",
    "free",
    "off",
    "hidden",
    "soft",
    "directHybrid",
    "directHidden",
    "directChar",
    "directRow",
)
ARMS = (
    "best0",
    "best1",
    "repeat0",
    "other0",
    "other1",
    "outside0",
    "outside1",
    "soft0",
    "soft1",
)


def raw(j):
    name = p.MODELS[j]
    path = p.file(8351 + j, name)
    x = io.load(path, PINS[8351 + j])
    eq(json.loads(path.read_text())["arms"], ARMS)
    prior = io.load(p.p.p.last.previous.file(8240 + j, name), PINS[8240 + j])
    eq(x["fingerprint"], fingerprint(prior, "slot"))
    return x, prior


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-30)


def row_scores(x, labels):
    """Matched R8338 readout, in the new causal order."""
    kernels = []
    for key in ("Prefix", "Query"):
        combined = np.concatenate([x[s + key] for s in ("train", "test")]).astype(float)
        if key == "Prefix":
            combined = np.repeat(combined, 8, axis=0)
        vectors = unit(combined.reshape(3072, -1))
        centered = unit(vectors - vectors[:1024].mean(0))
        kernels.append(centered @ centered[:1024].T)
    k = (kernels[0] + kernels[1]) / 2
    y = np.eye(8)[np.repeat(labels, 8)]
    weights = np.linalg.solve(k[:1024] + np.eye(1024) * 0.1, y)
    return (k[1024:] @ weights).reshape(256, 8, 8)


def select(writes, slot, rule):
    matches = slot == rule[..., None]
    eq(matches.sum(-1), 1)
    return np.take_along_axis(
        writes, matches.argmax(-1)[..., None, None], axis=2
    ).squeeze(2)


def choose(tree, states, read, rows, slot, writes, soft, base):
    eligible = tree["one"]
    # Three condition-only methods share a single choice across all receipts.
    rules = np.where(eligible[:, :, None, :], read[:, None, :, :], -np.inf).argmax(-1)
    eq(rules[:, :, 0], slot[:, :, 0])
    hidden = select(writes, slot, rules[..., 1])
    direct = table()[rules[:, :, None, :], states[:, None, :, None]]
    by_row = np.where(eligible[:, :, None, :], rows[:, None], -np.inf).argmax(-1)
    direct_row = table()[by_row, states[:, None, :]]
    no_check = np.where(tree["support"], read[:, 0], -np.inf).argmax(-1)
    bit = table()[no_check, tree["choice"]]
    eq(slot[np.arange(256), bit, 0], no_check)
    once = writes[np.arange(256), bit, 0]
    agrees = table()[:, tree["choice"]].T[:, None, :] == np.arange(2)[None, :, None]
    unrestricted = np.where(agrees, read[:, None, 0], -np.inf).argmax(-1)
    free = select(writes, slot, unrestricted)
    internal = np.stack(
        (
            writes[:, :, 0],
            np.repeat(once[:, None], 2, 1),
            free,
            np.repeat(base[:, None], 2, 1),
            hidden,
            soft,
        ),
        axis=-1,
    )
    return np.concatenate(
        (internal, direct.astype(bool), direct_row[..., None].astype(bool)), axis=-1
    )


def audit_tokens(x, part, n):
    tokens = x[part + "Tokens"].reshape(n, 8, -1)
    bounds = x[part + "Bounds"].reshape(n, 8, 2)
    eq(x[part + "Drift"], np.zeros(n))
    eq(bounds, np.repeat(bounds[:, :1], 8, axis=1))
    if not (
        (bounds[..., 0] < bounds[..., 1]) & (bounds[..., 1] < tokens.shape[2])
    ).all():
        raise ValueError("Missing condition boundary")
    for row, (_, stop) in zip(tokens, bounds[:, 0], strict=True):
        eq(row[:, :stop], np.repeat(row[:1, :stop], 8, axis=0))


def decode(x, prior, v):
    audit_tokens(x, "train", 128)
    audit_tokens(x, "test", 256)
    labels = credentials(v, prior)
    read = x["scores"]
    np.testing.assert_allclose(
        read,
        scores(x["trainPrefix"], x["testPrefix"], v["conditions"], labels),
        rtol=0,
        atol=1e-8,
    )
    rows = row_scores(x, labels)
    logits = np.stack(
        [
            np.stack([x[name + bit] for name in ("best", "other", "outside")], 1)
            for bit in ("0", "1")
        ],
        1,
    )
    soft = np.stack([x["soft0"], x["soft1"]], 1)
    slot = x["slot"]
    tree = verify(v["episode"], read, slot, logits, x["testBase"], soft, x["repeat0"])
    eq(x["generalMax"].shape, (120,))
    eq(x["generalMax"], 0)
    writes = logits.argmax(-1).astype(bool)
    states = p.states(v["bits"][128:])
    actions = choose(
        tree,
        states,
        read,
        rows,
        slot,
        writes,
        soft.argmax(-1).astype(bool),
        x["testBase"].argmax(-1).astype(bool),
    )
    return {**tree, "states": states}, {
        "scores": read,
        "rowscore": rows,
        "slot": slot,
        "writes": writes,
        "actions": actions,
        "preserved": np.asarray(
            np.array_equal(x["best0"], x["repeat0"]) and not x["generalMax"].any()
        ),
    }


def report():
    v = io.load(p.DEST, PINS[8350])
    (tree, a), (other, b) = [decode(*raw(j), v) for j in range(2)]
    for k, item in tree.items():
        eq(item, other[k])
    return {
        "run": 8353,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8240, 8241, 8350, 8351, 8352)],
        "arms": NAMES,
        "layout": "Both possible first answers for each action. The unobserved choice never affects a selected branch. Training and evaluation prefix invariance checked.",
    }, {**tree, **stack([a, b])}


if __name__ == "__main__":
    io.save(DEST, *report())
