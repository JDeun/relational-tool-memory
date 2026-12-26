"""R6339. Score exact paired outputs with 16 possible vectors of first replies."""

import numpy as np
import rtm_repair_follow_probe as probe

priority = probe.priority
ex = priority.ex
data = probe.data
io = probe.io
PINS = probe.PINS
DEST = data.file(6339, "score")
LOCK = "be7fd9c2f8aeca3a3b99e8d2eae92d3c56343a8f"
VECTORS = np.array(list(np.ndindex(2, 2, 2, 2)))
RULES = (
    "uniform",
    "frequency",
    *(f"{r}-{s}" for r in priority.DIRECT for s in ("fixed", "switch")),
)
ARMS = (
    *(f"{probe.policy.ARMS[k]}/{rule}" for k in priority.FIRST for rule in RULES),
    *(f"joint/{m}" for m in priority.fit.ARMS),
)
PRIMARY = ARMS.index("joint/internal")


def key(a):
    pairs = data.language.PAIRS
    table = {
        data.notice.prompts(f, pairs[f][k][j], data.tools)[0]: (f, k, j)
        for f, k, j in np.ndindex(6, 4, 2)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Held alignment")
    family, k, topic = np.array([table[p] for p in a["current"][:, 0]]).T
    np.testing.assert_array_equal(family, a["family"])
    order = np.argsort(8 * family + 2 * k + topic)
    return topic, order.reshape(24, 2), k % 2


def truth(a, z, q, target):
    r, _, _, prev = z["testRows"].transpose(2, 0, 1)
    f = a["family"][r]
    success = []
    for state in ("prediction", "full"):
        correct = np.ones(q[state].shape[:-1], bool)
        for j in (0, 1):
            output = target[..., 1]
            y = output[f[..., None], j, q[state][..., j]]
            correct &= y == output[f[..., None], j, a["cases"][:, j]]
        success.append(correct)
    if not success[1].all():
        raise ValueError("Double probe did not identify the target")
    flip = a["cases"][prev][..., None, :] != a["cases"]
    return (~success[0]).astype(float), flip


def distribution(risk, flip, rates):
    high, low, joint = rates
    p = low + (high - low) * risk
    changes = flip.sum(-1)
    mass = np.where(
        changes == 2,
        joint,
        np.where(
            changes == 0,
            1 - high - low + joint,
            np.where(
                flip[..., 0], p[..., None] - joint, high + low - p[..., None] - joint
            ),
        ),
    )
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-13, rtol=0)
    if mass.min() < -1e-12:
        raise ValueError("Negative probability")
    return mass.clip(min=0)


def conditional(mass, reply, errors):
    obs = reply[..., None] == np.arange(2)
    chance = (mass[..., None] * obs).sum(-2)
    wrong = (mass[..., None] * obs * errors[..., None]).sum(-2)
    cond = np.divide(wrong, chance, out=np.zeros_like(wrong), where=chance > 0)
    weight = chance[:, np.arange(4), VECTORS].prod(-1)
    np.testing.assert_allclose(weight.sum(-1), 1, atol=1e-13, rtol=0)
    cost = cond[:, np.arange(4), VECTORS]
    start = 1 - wrong.sum((-1, -2)) / 4
    return weight, cost, start


def value(problem, score):
    weight, cost, start = problem
    order = np.broadcast_to(score, (len(weight), 4, 2))[:, np.arange(4), VECTORS]
    chosen = order == order.max(-1, keepdims=True)
    saved = (chosen * cost).sum(-1) / chosen.sum(-1)
    return start + (weight * saved).sum(-1) / 4


def gates(rate):
    mean = rate.mean(-1)
    x = mean[..., PRIMARY]
    others = np.delete(mean, PRIMARY, axis=-1)
    return np.stack(
        [
            x - mean[..., 0] >= 0.005 - 1e-12,
            x - mean[..., 2] >= 0.002 - 1e-12,
            x - mean[..., 3] >= 0.002 - 1e-12,
            (rate[..., PRIMARY, :] - rate[..., 3, :]).min(-1) >= -0.005 - 1e-12,
            x - others.max(-1) >= 0.01 - 1e-12,
            x - mean[..., ARMS.index("off/uniform")] >= 0.03 - 1e-12,
        ],
        -1,
    )


def report():
    a = io.load(data.DEST, PINS[6328])
    z = io.load(ex.DEST, PINS[6334])
    p = io.load(priority.DEST, PINS[6337])
    q = io.load(probe.DEST, PINS[6338])
    law = io.load(ex.dev.DEST, PINS[6311])["law"].mean(0)
    first = io.load(probe.policy.DEST, PINS[6333])
    target = np.array(
        [data.tools.call(f, j, t, "target") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (target[:, :, 0, 1] == target[:, :, 1, 1]).any() or (
        target[:, :, 0, 0] != target[:, :, 1, 0]
    ).any():
        raise ValueError("Ambiguous target")
    for prev in (a, q):
        if (prev["book"][..., 0] == target[..., 0]).any():
            raise ValueError("Input repeated")
    topic, pairs, language = key(a)
    r, c, h, _ = z["testRows"].transpose(2, 0, 1)
    wins = law[h] / law[h].sum(-1, keepdims=True)
    risky = topic[r][..., None] ^ a["cases"][c][..., ::-1]
    risk = (wins * (risky == 0)).sum(-1)
    errors, flip = truth(a, z, q, target)
    scores = np.full((2, 2, len(ARMS), 4, 256), np.nan)
    start = np.empty((2, 2, len(priority.FIRST), 4, 256))
    for e, rates in enumerate(ex.RATES):
        mass = distribution(risk, flip, rates)
        for i, j, k in np.ndindex(2, 2, len(priority.FIRST)):
            problem = conditional(mass, q["reply"][i, j, k], errors[i, j, k])
            start[i, j, k, e] = problem[-1]
            values = [
                value(problem, 0.0),
                value(problem, p["frequency"][e, :, None, :]),
            ]
            for idx in range(len(priority.DIRECT)):
                left = value(problem, p["low"][i, j, k, idx])
                right = value(problem, p["high"][i, j, k, idx])
                values.extend([left, left + (right - left) * p["switch"][e]])
            slots = slice(k * len(RULES), (k + 1) * len(RULES))
            scores[i, j, slots, e] = values
            if k == 0:
                for idx in range(3):
                    scores[i, j, PRIMARY + idx, e] = value(
                        problem, p["learned"][i, j, idx, e]
                    )
    if not ((scores >= 0) & (scores <= 1 + 1e-12)).all():
        raise ValueError("Invalid success")
    np.testing.assert_allclose(
        scores[:, :, :: len(RULES)][:, :, :7], 0.25 + 0.75 * start, rtol=0, atol=2e-13
    )
    rate = scores.mean(-1)
    checks = gates(rate)
    semantic = first["scores"][..., 0, :] @ law.sum(-1)
    hit = (semantic < 0) == topic
    counts = np.stack([hit[..., language == lang].sum(-1) for lang in range(2)], -1)
    return {
        "run": 6339,
        "registration": data.REG,
        "freeze": LOCK,
        "sources": [PINS[k] for k in (6311, 6328, 6333, 6334, 6337, 6338)],
        "arms": ARMS,
        "models": probe.policy.NAMES,
        "calls": 24,
        "layout": "Joint output success by model, seed, method, environment and sampled group, exact over first responses. Conditional seventh winner integrated given each six-bit history. Semantic hit counts on 24 English then 24 Korean tickets with both links forward. First four checks for improvement, all six for distinct gain.",
    }, {
        "target": target,
        "topic": topic,
        "language": language,
        "pairs": pairs,
        "risk": risk,
        "rates": ex.RATES,
        "semantic": semantic,
        "hits": counts,
        "paired": hit[..., pairs].all(-1).sum(-1),
        "start": start,
        "scores": scores,
        "rate": rate,
        "checks": checks,
        "passed": checks[..., :4].all(-1),
        "distinct": checks.all(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
