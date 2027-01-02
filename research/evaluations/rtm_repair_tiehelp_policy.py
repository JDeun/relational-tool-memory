"""R7105. Selective RTM fallback on two panels. No test target enters routing."""

import numpy as np
import rtm_repair_tagbank_data as new
import rtm_repair_tagbank_direct as text
import rtm_repair_tagbank_policy as tag
import rtm_repair_unique_data as old
import rtm_repair_unique_policy as combined
from rtm_repair_iodelta_policy import vote
from rtm_repair_unique_score import DIRECT as LEGACY

REG = "a61b6496e4961a5d7ad9894e0ef3cb75ee42fcab"
io, PINS = new.io, new.PINS
PANELS = ("new", "old")
BASE = (
    "keepConsensus",
    "useRTM",
    "useBlank",
    "otherWrite",
    *text.NAMES[:4],
    "continuous",
    "weighted",
)
EXTRA = {"new": (1, 8, 9), "old": LEGACY}
NAMES = {
    name: (*BASE, *[model.METHODS[k] for k in EXTRA[name]])
    for name, model in zip(PANELS, (tag, combined), strict=True)
}


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-tiehelp-{label}.json"


DEST = file(7105, "policy")


def literals(prompts):
    pairs = []
    for a, b in prompts:
        left = a.splitlines()[2].split("`")[1::2]
        right = b.splitlines()[2].split("`")[1::2]
        if len(left) != 2 or left != right or not all(left):
            raise ValueError("Missing or order-dependent literals")
        pairs.append(left)
    return np.asarray(pairs)


def weights(history, receipt, idx):
    # Only compare the four stored examples within their own group and language.
    if not np.array_equal(idx[:, :2], np.repeat(list(np.ndindex(8, 2)), 4, axis=0)):
        raise ValueError("Missing history")
    test = np.repeat(history, 2, axis=0)
    route = np.repeat(idx[:, :2], 2, axis=0)
    result = np.zeros((16, 4))
    for v in range(2):
        support = np.where(idx[:, 3] == v, 0, receipt)
        read = text.scores(history, test, route, support)[:4, ::2]
        held = idx[:, 3] == v
        result += (vote(read) * receipt * held).reshape(4, 16, 4).sum(-1).T
    return np.maximum(result, 0).astype(int)


def selective(panel, values, weight, route, frozen):
    size = route.shape[0]
    if route.shape != (size, 2) or values.shape != (4, size) or weight.shape != (16, 4):
        raise ValueError("Only visible routes and scores")
    signs = vote(values)
    total = signs.sum(0)
    primary = vote(total)
    gates = abs(total)[None] <= np.arange(2)[:, None]
    slot = 2 * route[:, 0] + route[:, 1]
    weighted = vote((weight[slot] * signs.T).sum(-1))
    controls = np.stack([*signs, vote(values.sum(0)), weighted])
    previous = frozen["choice"][:, 0]
    main, off, other = (
        (previous[:, 2], previous[:, 0], frozen["shared"])
        if panel == "new"
        else (previous[:, 9], previous[:, 3], previous[:, 8])
    )
    fallbacks = np.concatenate(
        [
            np.stack([np.tile(primary, (2, 1)), main, off, other], 1),
            np.broadcast_to(controls, (2, 6, size)),
            previous[:, EXTRA[panel]],
        ],
        axis=1,
    )
    choices = np.where(gates[:, None, None, :], fallbacks[None], primary)
    return gates, choices.astype(np.int8)


def prepare(name, data, frozen):
    if name == "new":
        hist, x = data["historyExample"], data["example"]
    else:
        hist, x = literals(data["history"]), literals(data["prompt"])
    route = data["index"][:, :2]
    receipt = data["receipt"]
    w = weights(hist, receipt, data["historyIndex"])
    values = np.concatenate(
        [
            text.scores(hist, x[s : s + 128], route[s : s + 128], receipt)[:4]
            for s in range(0, len(x), 128)
        ],
        axis=1,
    )
    gate, choice = selective(name, values, w, route, frozen)
    if name == "new" and not np.array_equal(choice[0, :, 0], frozen["choice"][:, 0, 7]):
        raise ValueError("Different direct consensus")
    return {
        name + "Text": values,
        name + "Weight": w,
        name + "Gate": gate,
        name + "Choice": choice,
        name + "Passed": frozen["passed"],
    }


def report():
    a = prepare("new", io.load(new.DEST, PINS[7096]), io.load(tag.DEST, PINS[7099]))
    b = prepare(
        "old", io.load(old.DEST, PINS[7081]), io.load(combined.DEST, PINS[7084])
    )
    return {
        "run": 7105,
        "registration": REG,
        "sources": [PINS[i] for i in (7081, 7084, 7096, 7099)],
        "names": NAMES,
        "layout": "New is R7096 and old is R7081. Weights by group-language block and four direct features from cross-validation over archived sites. Routes use only the absolute sum of the four text votes. Choice axes: exact tie or weak margin, backbone, reader, ticket.",
    }, {**a, **b}


if __name__ == "__main__":
    io.save(DEST, *report())
