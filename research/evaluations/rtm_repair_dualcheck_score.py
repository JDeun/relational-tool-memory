"""R6855. Replay one purchased response against distinct real library inputs."""

import numpy as np
import rtm_repair_dualcheck_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6855, "score")
LOCK = "0012fc8a835c3013f8a2f1b244da08a73f6a23001b1c2492091852cc8e94c3ba"
COMMIT = "009c1316dd16f59dfe34b4894ceb0bbca58e4710"


def select_axis(pair, axis):
    return np.take_along_axis(pair, axis[..., None], axis=-1)[..., 0]


def respond(select, other, reply, past):
    # Only the purchased bit and the old settings enter this function.
    old = select_axis(past, select)
    predicted = select_axis(other, reply ^ old) ^ select_axis(past, 1 - select)
    return np.stack(
        (np.where(select, predicted, reply), np.where(select, reply, predicted)),
        axis=-1,
    )


def replay(data, policy, pairs, after):
    ticket = data["ticketPair"]
    np.testing.assert_array_equal(
        ticket[pairs.reshape(24, 2)], np.repeat(np.arange(24)[:, None], 2, axis=1)
    )
    priority = np.empty(48, np.uint8)
    priority[pairs] = [0, 1]
    # Intern the serialized strings once. Equality of IDs is exact equality of responses.
    table = data["table"]
    if table.shape != (6, 2, 4, 2) or not np.all(table[..., 0] != table[..., 1]):
        raise ValueError("Probe or target has indistinguishable settings")
    ids = np.unique(table, return_inverse=True)[1].reshape(table.shape)
    start = src.bits(np.take(data["past"][..., -1], ticket, axis=1))
    true = src.bits(np.take(after, ticket, axis=2))
    family = (ticket // 4)[:, None, None]
    axis = np.arange(2)
    probe = ids[family, axis, 1, true]
    reference = ids[family, axis, 2, true]
    chosen, other = policy["select"], policy["other"]
    if (
        chosen.shape != (2, 4, 2, 6, 5, 48, 64)
        or other.shape != (*chosen.shape, 2)
        or not np.isin(chosen, [0, 1]).all()
        or not np.isin(other, [0, 1]).all()
    ):
        raise ValueError("Invalid one-check rule")
    expand = (slice(None), slice(None), None, None, None)
    actual = select_axis(probe[expand], chosen)
    reply = (actual == ids[(ticket // 4)[:, None], chosen, 1, 1]).astype(np.uint8)
    old = start[:, None, None, None, None]
    original = respond(chosen, other, reply, old)
    # Corrupt the observed result alone, then decode the original receipt again.
    wrong = respond(chosen, other, 1 - reply, old)
    reread = (actual != ids[(ticket // 4)[:, None], chosen, 1, 0]).astype(np.uint8)
    corrected = respond(chosen, other, reread, old)
    np.testing.assert_array_equal(original, corrected)
    np.testing.assert_array_equal(select_axis(original, chosen), reply)

    def hit(flags):
        return ids[family, axis, 2, flags] == reference[expand]

    good = hit(original)
    bad = hit(wrong)
    if not select_axis(good, chosen).all() or select_axis(bad, chosen).any():
        raise ValueError("Probe contradicts its own held-out result")
    unchanged = np.take(policy["skip"], ticket, axis=2) ^ start[:, None]
    skip = ids[family, axis, 2, unchanged] == reference
    np.testing.assert_array_equal(skip, unchanged == true)
    np.testing.assert_array_equal(good, original == true[expand])
    return {
        "pairs": pairs,
        "priority": priority,
        "after": after,
        "reply": reply,
        "hit": good,
        "wrongHit": bad,
        "skipHit": skip,
        "otherHit": select_axis(good, 1 - chosen),
        "restored": np.asarray(True),
    }


def report():
    if PINS[6853] != LOCK:
        raise ValueError("Unrecognized policy")
    check = io.load(src.file(6854, "verify"), PINS[6854])
    if not check["passed"] or check["maxError"] > 1e-12:
        raise ValueError("Inconsistent decisions")
    data = io.load(src.DEST, PINS[6851])
    policy = io.load(src.file(6853, "aligned"), LOCK)
    pairs = io.load(src.prior.file(6848, "score"), PINS[6848])["pairs"]
    fresh, target = src.generate(pairs)
    for k, v in fresh.items():
        np.testing.assert_array_equal(data[k], v)
    return {
        "run": 6855,
        "registration": REG,
        "sources": [PINS[n] for n in (6848, 6851, 6853, 6854)],
        "commit": COMMIT,
        "freeze": LOCK,
        "models": src.MODELS,
        "readers": src.READERS,
        "methods": src.METHODS,
        "scenarios": src.SCENARIOS,
        "layout": "Hidden post-transition mode revealed after freezing. Purchased setting response and target matches by panel, regime, model, reader, method, ticket and path. Hits add two axes. Wrong hits after replacing one receipt. Re-decoding original receipts must restore every paired prediction.",
    }, replay(data, policy, pairs, target)


if __name__ == "__main__":
    io.save(DEST, *report())
