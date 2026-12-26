"""R5826. Replay only purchased order probes before selecting item-level checks."""

import numpy as np
import rtm_failure_log_plan as plan

io, transfer = plan.io, plan.transfer
cause = transfer.cause
fresh = plan.blind.source.fresh
REG = plan.REG
LOCK = "679fda8daf79530d9847e73457e020fb1c01498a"
SOURCE = "c9bebc72f96d5f57a86328b5bb3c01d9b254ffbc724aa5fe85518b6e9f302d09"
DEST = io.ROOT / "rtm-autoresearch-5826-failure-log-probes.json"


def marker(prefix, i):
    return prefix + "".join(chr(97 + int(i) // 26**k % 26) for k in range(4))


def read():
    x = io.load(plan.blind.DEST, plan.PUBLIC)
    again, hidden = plan.blind.generate()
    for k, a in x.items():
        np.testing.assert_array_equal(a, again[k])
    models = io.load(plan.DEST, SOURCE)
    np.testing.assert_array_equal(models["reliability"], models["restored"])
    messages = io.load(plan.packed.source.DEST, plan.packed.LABELS)["messages"]
    return x, models, hidden, messages


def visible(name, tag, reverse, strict, pair):
    _, _, _, message = fresh.run(name, tag, reverse, strict)
    a, b = pair
    if message != a and message != b:
        raise ValueError("Novel operation failed to reproduce expected diagnostic")
    return int(message == b)


def intervene(x, order, buy, messages):
    # The union of requests only deduplicates identical repeated tool execution.
    # Every method pays for and sees only its own requested observations.
    reply = np.full(len(order), 2, np.uint8)
    for i in np.flatnonzero(buy.any((0, 1))):
        k = x["tool"][i]
        reply[i] = visible(
            fresh.NAMES[k], marker("map", i), not order[i], True, messages[k]
        )
        if reply[i] != order[i]:
            raise ValueError("Unexpected order reply")
    return np.where(buy, reply, 2).astype(np.uint8)


def after(prior, z, r, buy, reply):
    if not np.isin(reply, [0, 1, 2]).all() or not np.array_equal(buy, reply != 2):
        raise ValueError("Missing or leaked probe")
    p = transfer.policy(prior, z, r)
    np.testing.assert_array_equal(buy, p["pay"])
    forecast = p["mixed"].copy()
    for bit, key in ((0, "no"), (1, "yes")):
        rows = reply == bit
        forecast[rows] = p[key][rows]
    return forecast


def item_replies(x, actions, messages):
    # A matched item probe uses the original order and one hidden setting.
    # Precompute possible branches of a requested probe, never of an unbought one.
    shape = actions.shape[2:]
    branches = np.full((*shape, 2, 2), 2, np.uint8)
    for check in (1, 2):
        request = (actions == check).any((0, 1))
        for i, j in zip(*np.where(request), strict=True):
            k = x["tool"][i]
            tag = marker("past" if check == 1 else "current", 8 * i + j)
            for strict in (0, 1):
                branches[i, j, check - 1, strict] = visible(
                    fresh.NAMES[k], tag, False, bool(strict), messages[k]
                )
    observed = np.full((*actions.shape, 3), 2, np.uint8)
    for check in (1, 2):
        values = branches[:, :, check - 1][:, :, cause.PAIRS[:, check - 1]]
        observed = np.where((actions == check)[..., None], values, observed)
    return observed, branches


def report():
    x, v, h, messages = read()
    buy = v["pay"]
    reply = intervene(x, h["order"], buy, messages)
    prior = cause.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    actions = np.empty((*buy.shape, 8), np.uint8)
    for idx in np.ndindex(buy.shape[:2]):
        p = after(prior, x["log"], v["reliability"][idx], buy[idx], reply[idx])
        actions[idx] = cause.choose(p)
    observed, branches = item_replies(x, actions, messages)
    np.testing.assert_array_equal(
        observed == 2, np.broadcast_to((actions == 0)[..., None], observed.shape)
    )
    return (
        {
            "run": 5826,
            "registration": REG,
            "lock": LOCK,
            "plans": SOURCE,
            "actualShared": int(buy.any((0, 1)).sum()),
            "actualItemBranches": int((branches != 2).sum()),
            "axes": "reply=model,arm,batch; 2 if no shared probe; actions adds item; observed adds cause, sentinel 2 if skipped; branches=batch,item,past/current,setting for requested questions",
        },
        {
            "reply": reply,
            "actions": actions,
            "observed": observed,
            "branches": branches,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
