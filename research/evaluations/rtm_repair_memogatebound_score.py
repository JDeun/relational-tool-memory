"""R7988. Bound all history-dependent mixtures of three frozen write actions."""

import numpy as np
import rtm_repair_memogatebound_policy as p
from rtm_repair_memogatelearn_policy import audits, training_mass

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b92d6723386a63551d29d6d438a09b4dfd17a3512311948ce5d7b06b9bbe19f6"
COMMIT = "3daa84a487b90b0c61c541cb8487f30c82cfce19"
DEST = p.file(7988, "score")


def pooled(bucket):
    i, j, profile = audits()
    mass, half = training_mass(i, j)
    joint = np.stack([mass * (0.5 + half), mass * (0.5 - half)], -1).reshape(
        169, 2, 2, 2
    )
    # Integrate over hidden histories before making any decision.
    prob = np.einsum("ahbz,tohbk->atokz", joint, np.eye(4)[bucket])
    np.testing.assert_allclose(prob.sum((0, 3, 4)), 1, rtol=0, atol=1e-12)
    return profile, prob


def credits(prob, choices, actions):
    if not np.isin(choices, (-1, 0, 1)).all() or not np.isin(actions, (0, 1, 2)).all():
        raise ValueError("Invalid prediction")
    learned = np.take_along_axis(choices, actions[..., None], -1)[..., 0]
    p0, p1 = prob[..., 0], prob[..., 1]
    total = p0 + p1
    signed = p0 - p1
    credit = (total[..., None] + signed[..., None] * choices) / 2
    full = credit[..., 0]
    chosen = (total + signed * learned) / 2
    limited = credit.max(-1)
    truth_upper = (p0 * (1 + choices.max(-1)) + p1 * (1 - choices.min(-1))) / 2
    free = np.broadcast_to(np.maximum(p0, p1), full.shape)
    delta = (learned - choices[..., 0]) / 2
    gain = p0 * np.maximum(delta, 0) + p1 * np.maximum(-delta, 0)
    loss = p0 * np.maximum(-delta, 0) + p1 * np.maximum(delta, 0)
    changed = total * (learned != choices[..., 0])
    return np.stack((full, chosen, limited, truth_upper, free, gain, loss, changed), -1)


def evaluate(x, b, a):
    bucket = a["bucket"]
    profile, prob = pooled(bucket)
    votes = x["vote"]
    readers = [np.take(votes[r], [0, 14, 15], axis=-1) for r in (0, 1)]
    readers.append(np.take(votes[0], [8, 11, 12], axis=-1))
    choices = np.stack(readers)[:, profile].reshape(3, 169, 64, 2, 4, 3).astype(float)
    actions = x["actions"][..., 0].reshape(3, 169, 64, 2, 4)
    index = bucket.reshape(1, 1, 64, 2, 4)
    np.testing.assert_array_equal(
        choices, np.take_along_axis(choices, index[..., None], axis=4)
    )
    np.testing.assert_array_equal(actions, np.take_along_axis(actions, index, axis=4))
    values = credits(prob, choices, actions)
    table = values.sum((1, 4)).reshape(3, 16, 4, 2, 8).mean((2, 3))
    summary = table.mean(1)
    expected = b["groups"][:, :, :, 0].mean(2)
    ref = np.concatenate((expected[:, :, [1, 0]], expected[:1, :, [12, 13]]))
    np.testing.assert_allclose(table[..., :2], ref, atol=1e-12, rtol=0)
    limits = np.stack(
        (summary[:2, 0] + 0.005, b["summary"][:, 0, 7:].max(-1) + 0.02), 1
    )
    possible = summary[:2, 2, None] >= limits - 1e-12
    return {"table": table, "summary": summary, "possible": possible}


def report():
    if PINS[7987] != LOCK:
        raise ValueError("Observation partition changed")
    x = io.load(src.file(7984, "policy"), PINS[7984])
    b = io.load(src.file(7985, "score"), PINS[7985])
    a = io.load(p.DEST, LOCK)
    return {
        "run": 7988,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7984, 7985, 7987)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Qwen, Gemma, ridge by field. Full, learned, three-action visible bound, three-action truth bound, unrestricted visible bound, gross gain, gross loss, changed. Possible compares the visible bound with full + 0.005 and best control + 0.02, ignoring significance.",
    }, evaluate(x, b, a)


if __name__ == "__main__":
    io.save(DEST, *report())
