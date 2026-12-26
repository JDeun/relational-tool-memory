"""R6373. Reveal the library targets and compare causal and inspection decisions."""

import numpy as np
import rtm_repair_cause_probe as probe

policy = probe.policy
plan = policy.plan
data = probe.data
io = probe.io
PINS = probe.PINS
DEST = data.file(6373, "score")
LOCK = "87eff40d94b236790d8ed58154f33dc3a842ee99"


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


def direction(p, z, truth):
    target = plan.evidence(p)[0]
    result = []
    for j, probs in enumerate(p["probs"]):
        prior = (probs * target).sum(-1)
        after = plan.posterior(probs, target, z["actions"][j], z["reply"][j])
        fixed = plan.posterior(probs, target, z["actions"][3], z["reply"][3])
        result.append(np.stack([prior, fixed, after]))
    prob = np.stack(result).reshape(3, 3, 6, 4, 64)
    correct = ((prob > 0.5) == truth).astype(float)
    correct[abs(prob - 0.5) < 1e-12] = 0.5
    success = correct.mean((2, 4))
    inside = success[:, :, :3].mean(-1)
    checks = np.stack(
        [
            inside[:, 2] - inside[:, 0] >= 0.05 - 1e-12,
            inside[:, 2] - inside[:, 1] >= 0.01 - 1e-12,
        ],
        -1,
    )
    return prob, success, checks


def table(q, a, target):
    # The selected state comes from the real probe. Both predicted settings
    # are scored by comparing actual outputs on a new input.
    settings = a["cases"]
    correct = np.empty((6, 2, 4, 4), bool)
    for f, j, old, now in np.ndindex(6, 2, 4, 4):
        lookup = target[f, :, :, 1]
        predicted = q["prediction"][f, j, old, now]
        correct[f, j, old, now] = np.array_equal(
            lookup[np.arange(2), predicted], lookup[np.arange(2), settings[now]]
        )
    changes = settings[:, None, :] != settings[None, :, :]
    success = np.empty((6, 2, 2))
    for high in (0, 1):
        rate = np.where(np.arange(2) == high, 0.6, 0.1725)
        mass = np.where(changes, rate, 1 - rate).prod(-1) / 4
        success[:, :, high] = (correct * mass).sum((-1, -2))
    return correct, success


def gates(avg, conditions):
    x = avg[:, :, 0]
    ext = policy.EXTERNAL
    return np.stack(
        [
            x - avg[:, :, 3] >= 0.01 - 1e-12,
            x - avg[:, :, 5] >= 0.03 - 1e-12,
            x >= avg[:, :, 1:3].max(-1) - 1e-12,
            (conditions[:, :, 0] - conditions[:, :, 3]).min(-1) >= -0.01 - 1e-12,
            x - avg[:, :, ext].max(-1) >= 0.01 - 1e-12,
            (conditions[:, :, 0] - conditions[:, :, ext].max(2)).min(-1)
            >= -0.02 - 1e-12,
        ],
        -1,
    )


def report():
    a = io.load(data.DEST, PINS[6364])
    p = io.load(plan.DEST, PINS[6367])
    z = io.load(policy.observe.DEST, PINS[6368])
    choice = io.load(policy.DEST, PINS[6371])["choice"]
    q = io.load(probe.DEST, PINS[6372])
    target = np.array(
        [data.tools.call(f, j, t, "target") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (target[:, :, 0, 1] == target[:, :, 1, 1]).any() or (
        target[:, :, 0, 0] != target[:, :, 1, 0]
    ).any():
        raise ValueError("Ambiguous target")
    if (
        any((prev["book"][..., 0] == target[..., 0]).any() for prev in (a, q))
        or (z["receipt"][0, ::256, :, 0] == target[:, :, 0, 0]).any()
    ):
        raise ValueError("Input repeated")
    topic, pairs, language = key(a)
    obs, hidden = plan.world(plan.TEST)
    for name, val in obs.items():
        np.testing.assert_array_equal(val, p[name])
    truth = hidden["truth"].reshape(6, 4, 64)
    prob, acc, probe_checks = direction(p, z, truth)
    high = topic[:, None, None] ^ truth[a["family"]]
    correct, point = table(q, a, target)
    value = point[a["family"][:, None, None], choice, high]
    conditions = value.mean((3, 5))
    mean = conditions.mean(-1)
    tools = np.stack(
        [value[:, :, :, a["family"] == f].mean((3, 4, 5)) for f in range(6)], -1
    )
    checks = gates(mean, conditions)
    return {
        "run": 6373,
        "registration": data.REG,
        "freeze": LOCK,
        "models": policy.NAMES,
        "arms": policy.ARMS,
        "conditions": plan.CONDITIONS,
        "calls": 24,
        "sources": [PINS[k] for k in (6364, 6367, 6368, 6371, 6372)],
        "layout": "Direction accuracy by learned seed or exact control, prior, fixed or active, condition. Ties count half. Reconstruction by model, seed, method, ticket, condition and draw. First four integration gates and last two external gates.",
    }, {
        "target": target,
        "topic": topic,
        "pairs": pairs,
        "language": language,
        "truth": truth,
        "mask": hidden["mask"],
        "prob": prob,
        "accuracy": acc,
        "probeChecks": probe_checks,
        "correct": correct,
        "value": value,
        "conditions": conditions,
        "mean": mean,
        "tools": tools,
        "checks": checks,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
