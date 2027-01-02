"""One sealed split of the configuration trial, without a score report."""

import json
import sys

import numpy as np
from field_cache import Cache, full
from field_lab import (
    METHODS,
    SEEDS,
    SIZES,
    audit_key,
    edited,
    encode,
    labs,
    scores,
    train,
)
from field_policy import choose, decode, pick, update


def check(c):
    expected = full(c.weights, c.values[0])
    assert expected.tobytes() == c.values.tobytes()
    assert np.max(np.abs(c.weights @ c.values[:-1] - c.values[1:])) < 1e-12


def response(c, action, live, target):
    reply = None
    counts = None
    w = len(c.values[0])
    if action >= 0:
        reply = live.probe(*decode(action, w))
        counts = update(c, action, reply)
        check(c)
    q = c.values[-1, target].copy()
    return {"action": action, "reply": reply, "counts": counts, "q": q, "pick": pick(q)}


def audit(data, c, target, states, method, flip):
    # Evidence identifiers are retained. Change exactly one recorded bit.
    w = len(c.values[0])
    key = audit_key(data[-1], target)
    i, j = divmod(key, w)
    other = np.ones(c.values.shape[:2], bool)
    other[i + 1, j] = False
    other[i + 2] = ~data[-1][-w:].reshape(w, w)[:, j]
    untouched = c.values[other].tobytes()
    history = []
    for step, fix in enumerate((False, True, False, True)):
        row = scores(edited(data, key, flip == fix), states, method)[0]
        counts = c.replace(i + 1, j, row)
        check(c)
        assert c.values[other].tobytes() == untouched
        history.append({"counts": counts, "q": c.values[-1, target].copy(), "row": row})
        snapshot = (c.values.tobytes(), c.weights.tobytes())
        if step == 0:
            wrong = snapshot
        elif step == 1:
            correct = snapshot
        else:
            assert snapshot == (correct if step == 3 else wrong)
    return history


def solve(public, states, live, clean):
    data, roots = encode(public)
    w = len(roots)
    t = public["target"]
    out = {}
    fitted = {}
    for m in METHODS:
        weights = scores(data, states, m).reshape(-1, w, w)
        fitted[m] = weights
        c = Cache(weights, roots)
        before = c.values[-1, t].copy()
        action = choose(c, t, public["cost"])
        own = response(c, action, live, t)
        fixed = out["mixed"]["own"]["action"] if m != "mixed" else action
        common = (
            own if fixed == action else response(Cache(weights, roots), fixed, live, t)
        )
        out[m] = {
            "q": before,
            "pick": pick(before),
            "own": own,
            "common": common,
            "src": np.argmax(
                weights >= weights.max(-1, keepdims=True) - 1e-10, axis=-1
            ),
            "row": weights[-1, t],
        }
    # Isolated audit begins only after all scored actions, on fresh caches.
    i, j = divmod(audit_key(data[-1], t), w)
    flip = bool(clean[i, j] != public["y"][i, 8, j])
    for m in ("inside", "mixed", "external"):
        out[m]["audit"] = audit(data, Cache(fitted[m], roots), t, states, m, flip)
    return out


def native(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def run(tag):
    seed = SEEDS[tag]
    states = train(seed)
    cases = []
    for size in range(len(SIZES)):
        for public, hidden, live, clean in labs(seed, size):
            outputs = solve(public, states, live, clean)
            targets = [(SIZES[size][0], public["target"])]
            a, b = [int(live.deliver(bits, targets)[0]) for bits in public["bits"]]
            cases.append(
                {
                    "public": public,
                    "hidden": hidden,
                    "outputs": outputs,
                    "truth": 2 * a + b,
                }
            )
    print(
        json.dumps(
            {"seed": seed, "states": states, "cases": cases},
            default=native,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
