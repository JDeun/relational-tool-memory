"""R6279. New physical outputs and history likelihoods, revealed after commitment."""

import numpy as np
import rtm_repair_stream_probe as probe

policy = probe.policy
data = policy.data
io = data.io
PINS = policy.PINS
LOCK = "62cb0f4748bc632ff536d9a892d45935d5f4faf2"
DEST = data.file(6279, "score")
WORLDS = ("stable", "switching", "single")


def likelihood(history):
    # Forward algorithm with independent observation errors. The seventh
    # outcome is unobserved until evaluation and adds one more transition.
    joint = np.full((3, len(history), 2), 0.5)
    for t in range(7):
        if t:
            r = np.array([0.0, 0.12, float(t == 4)])[:, None, None]
            joint = (1 - r) * joint + r * joint[..., ::-1]
        if t < 6:
            joint *= np.where(history[:, t, None] == np.arange(2), 0.8, 0.2)
    result = 0.8 * joint + 0.2 * joint[..., ::-1]
    np.testing.assert_allclose(result.sum((1, 2)), 1, rtol=0, atol=1e-12)
    return result


def mix(topic, links):
    changed = links[:, None, :] != links[None, :, :]
    w = []
    for index in (1, 0):
        high = topic[:, None] ^ links[:, index]
        p = np.where(high[:, :, None] == np.arange(2), 0.5, 0.125)
        w.append(
            0.25
            * np.where(changed, p[:, :, None, None], 1 - p[:, :, None, None]).prod(-1)
        )
    return np.stack(w, 2)


def topics(a, ids):
    table = {
        data.previous.prompts(f, line, data.tools)[0]: (j, t)
        for f, row in enumerate(data.language.NOTICES)
        for j, notes in enumerate(row)
        for t, line in enumerate(notes)
        if t >= 2
    }
    if len(table) != 48:
        raise ValueError("Non-unique notice")
    truth = np.array([table[p] for p in a["current"][:, 0]])
    np.testing.assert_array_equal(truth[a["family"] < 3, 0], a["train"])
    return truth[ids].T


def report():
    a = io.load(data.DEST, PINS[6271])
    b = io.load(policy.train.DEST, PINS[6274])
    p = io.load(policy.DEST, PINS[6277])
    z = io.load(probe.DEST, PINS[6278])
    ids = p["held"]
    topic, phrase = topics(a, ids)
    raw = np.array(
        [data.tools.call(f + 3, j, k, "target") for f, j, k in np.ndindex(3, 2, 2)]
    ).reshape(3, 2, 2, 2)
    if (raw[:, :, 0, 1] == raw[:, :, 1, 1]).any() or (
        raw[:, :, 0, 0] != raw[:, :, 1, 0]
    ).any():
        raise ValueError("Target does not distinguish the settings")
    for prev in (a["book"], z["book"]):
        if (prev[3:, :, :, 0] == raw[..., 0]).any():
            raise ValueError("Training or probe overlap")
    pred = z["prediction"]
    valid = np.ones(pred.shape[:-1], bool)
    for f, j in np.ndindex(3, 2):
        # Reduce text equality to a two-by-two comparison before expanding.
        code = raw[f, j, :, 1]
        same = code[:, None] == code[None, :]
        rows = a["family"][ids] == f + 3
        valid[:, :, :, rows] &= same[pred[..., j][:, :, :, rows], a["cases"][:, j]]
    w = mix(topic, a["cases"])
    law = likelihood(b["test"])
    branch = np.einsum("msanlhik,nlwik->msanlhw", valid, w, optimize=True)
    payoff = np.einsum("msanlhw,ehw->msanle", branch, law, optimize=True)
    return {
        "run": 6279,
        "registration": data.REG,
        "lock": LOCK,
        "sources": [PINS[n] for n in (6271, 6274, 6277, 6278)],
        "worlds": WORLDS,
        "calls": 12,
        "layout": "Law by world, six-observation history, next winner (0 relation, 1 episode). Weight by held notice, linkage, winner, prior pair, current pair. Success by model, seed, arm, held notice, linkage and world.",
    }, {
        "topic": topic,
        "phrase": phrase,
        "target": raw,
        "weight": w,
        "law": law,
        "correct": valid,
        "branch": branch,
        "success": payoff,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
