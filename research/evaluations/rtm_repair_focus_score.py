"""R6402. Read held output targets and integrate frozen choices on every branch."""

import numpy as np
import rtm_repair_focus_probe as probe
import rtm_repair_transfer_score as prior

policy = probe.policy
channel = policy.channel
data = policy.data
PINS = policy.PINS
io = policy.io
DEST = data.file(6402, "score")
FREEZE = "fe982ca16be50229d09a5b73e6e415b3f2aa86ab"


def inputs():
    return tuple(
        io.load(p, PINS[n])
        for p, n in (
            (channel.support.DEST, 6376),
            (channel.balance.mixed.DEST, 6378),
            (channel.balance.DEST, 6380),
            (channel.DEST, 6383),
            (data.DEST, 6394),
            (policy.DEST, 6400),
            (probe.DEST, 6401),
        )
    )


def key(a):
    table = {
        data.notice.prompts(f, t, data.tools)[0]: (f, k, j)
        for f, pairs in enumerate(data.language.PAIRS)
        for k, pair in enumerate(pairs)
        for j, t in enumerate(pair)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Question mismatch")
    fam, k, topic = np.array([table[t] for t in a["current"][:, 0]]).T
    np.testing.assert_array_equal(fam, a["family"])
    return topic, np.argsort(8 * fam + 2 * k + topic).reshape(24, 2), k % 2


def choices_costs(family, choice, topic, point):
    reward = []
    for d in (0, 1):
        value = point[family, :, topic ^ d]
        chosen = (
            value[:, 0, None] * (1 + choice) + value[:, 1, None] * (1 - choice)
        ) / 2
        reward.append(chosen.mean(-2))
    return np.stack(reward, -1)


def aggregate(c, z, b, v, w, payoff, parts):
    cell, pick = prior.joint_mass(c, z, b, w)
    result = np.empty((*payoff.shape[:3], 6, 3))
    for part in np.unique(parts):
        action = v["index"][part]
        ids = np.flatnonzero(parts == part)
        # Reduce over contexts separately for each branch and class.
        mass = np.empty((6, 3, payoff.shape[-2], 2))
        for k, d in np.ndindex(3, 2):
            local = (pick * cell[k, d]).reshape(6, -1)
            for j in range(6):
                mass[j, k, :, d] = np.bincount(
                    action.ravel(), weights=local[j], minlength=payoff.shape[-2]
                )
        mass *= 3 / w.sum()
        np.testing.assert_allclose(mass.sum((-1, -2)), 1, atol=1e-12, rtol=0)
        result[:, :, ids] = np.einsum(
            "msaud,hkud->msahk", payoff[:, :, ids], mass, optimize=True
        )
    return np.concatenate([result.mean(-1, keepdims=True), result], axis=-1)


def average(x):
    return np.stack([x[..., 0], x[..., 1:].mean(-1)], -1)


def gates(rate):
    weighted = rate[:, :, :, :, -1]
    per = weighted[:, :, :, :, 0]
    avg = average(per)
    new = avg[:, :, 0]

    def both(diff, threshold):
        return (diff >= threshold - 1e-12).all(-1)

    return np.stack(
        [
            both(new - avg[:, :, 3], 0.01),
            both(new - avg[:, :, [1, 4]].max(2), -0.0025),
            both(new - avg[:, :, 5], 0.03),
            both(new - avg[:, :, 15:17].max(2), 0.0),
            both(new - average(rate[:, :, 0, :, 0, 0]), 0.01),
            both(new - avg[:, :, policy.EXT].max(2), 0.01),
            (weighted[:, :, 0] - weighted[:, :, policy.EXT].max(2))[..., 1:].min(
                (-1, -2)
            )
            >= -0.02 - 1e-12,
        ],
        axis=-1,
    )


def report():
    c, z, b, v, a, p, q = inputs()
    target = np.array(
        [data.tools.call(f, j, t, "target") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (target[:, :, 0, 1] == target[:, :, 1, 1]).any() or (
        target[:, :, 0, 0] != target[:, :, 1, 0]
    ).any():
        raise ValueError("Non-identifying target")
    for prev in (
        q["book"][:, :, 0, 0],
        a["book"][:, :, 0, 0],
        q["receipt"][q["index"][:, 0, 0], :, 0],
    ):
        if (prev == target[:, :, 0, 0]).any():
            raise ValueError("Repeated target")
    np.testing.assert_array_equal(
        q["reply"], np.broadcast_to(c["answers"], q["reply"].shape)
    )
    observed = {**c, "answers": q["reply"][0]}
    correct, point = prior.previous.table(q, a, target)
    topic, pairs, language = key(a)
    pay = choices_costs(a["family"], p["choice"][:, :, p["head"]], topic, point)
    rates = np.stack(
        [
            aggregate(observed, z, b, v, prior.shift.masses(c, z, e, r), pay, p["part"])
            for e, r in prior.GRID
        ],
        axis=3,
    )
    return {
        "run": 6402,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6376, 6378, 6380, 6383, 6394, 6400, 6401)],
        "targetCalls": 24,
        "methods": prior.POLICIES,
        "arms": policy.ARMS,
        "layout": "Two-output accuracy by model, seed, reader, environment, policy, pooled/single/XOR/AND. Four post-readout criteria and three additional criteria for unique gain. All response distributions weighted after freezing the policy.",
    }, {
        "grid": prior.GRID,
        "topic": topic,
        "pairs": pairs,
        "language": language,
        "target": target,
        "correct": correct,
        "point": point,
        "payoff": pay,
        "rate": rates,
        "checks": gates(rates),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
