"""R6388. Integrate the frozen choice on each branch, then average over tickets."""

import numpy as np
import rtm_repair_cause_score as previous
import rtm_repair_cause_shift as shift
import rtm_repair_transfer_data as data
import rtm_repair_transfer_policy as policy

channel = policy.channel
io = channel.io
PINS = channel.PINS
support = channel.support
DEST = channel.file(6388, "score")
FREEZE = "50f4cbd969e1964e91ee53e2ed96da45e9950253"
POLICIES = ("skip", *channel.balance.NAMES)
GRID = np.vstack([[2, 2], shift.GRID])


def inputs():
    return tuple(
        io.load(p, PINS[n])
        for p, n in (
            (support.DEST, 6376),
            (channel.balance.mixed.DEST, 6378),
            (channel.balance.DEST, 6380),
            (channel.DEST, 6383),
            (data.DEST, 6384),
            (policy.DEST, 6387),
        )
    )


def key(a):
    table = {
        data.base.notice.prompts(f, t, data.base.tools)[0]: (f, k, j)
        for f, pairs in enumerate(data.language.PAIRS)
        for k, pair in enumerate(pairs)
        for j, t in enumerate(pair)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Ticket alignment")
    fam, group, topic = np.array([table[t] for t in a["current"][:, 0]]).T
    np.testing.assert_array_equal(fam, a["family"])
    return topic, np.argsort(8 * fam + 2 * group + topic).reshape(24, 2), group % 2


def costs(a, p, topic):
    past = io.load(data.base.DEST, PINS[6364])
    probe = io.load(previous.probe.DEST, PINS[6372])
    y = io.load(previous.DEST, PINS[6373])
    _, point = previous.table(probe, past, y["target"])
    choice = p["choice"][:, :, p["head"]]
    if not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid sign")
    result = []
    for direction in (0, 1):
        by_action = point[a["family"], :, topic ^ direction]
        result.append(
            (
                by_action.mean(1)[:, None]
                + choice * ((by_action[:, 0] - by_action[:, 1]) / 2)[:, None]
            ).mean(-2)
        )
    return np.stack(result, -1)


def joint_mass(c, z, b, w):
    # Mass by class, direction, branch, observable context. Only one response
    # per action and latent rule is eligible, even where actions tie.
    label = z["target"]
    cell = np.zeros((3, 2, 17, len(w)))
    allowed = np.vstack(
        [
            np.ones(len(c["kind"]), bool),
            *[r == bit for r in c["answers"] for bit in (0, 1)],
        ]
    )
    for k, d in np.ndindex(3, 2):
        cell[k, d] = (allowed * ((c["kind"] == k)[None, :])) @ (w * (label == d)).T
    pick = np.zeros((6, 17, len(w)))
    pick[0, 0] = 1
    pick[1:, 1:] = np.repeat(b["policy"].transpose(0, 2, 1), 2, axis=1)
    return cell, pick


def aggregate(c, z, b, v, w, payoff):
    # Joint weights are reduced by the write index only after choosing an action.
    cell, pick = joint_mass(c, z, b, w)
    total = w.sum()
    result = np.empty((*payoff.shape[:3], 6, 3))
    for part, index in enumerate(v["index"]):
        mass = np.empty((6, 3, payoff.shape[-2], 2))
        for h, k, d in np.ndindex(6, 3, 2):
            mass[h, k, :, d] = np.bincount(
                index.ravel(),
                (cell[k, d] * pick[h]).ravel(),
                minlength=payoff.shape[-2],
            )
        np.testing.assert_allclose(
            mass.sum((-1, -2)) / total, 1 / 3, rtol=0, atol=1e-12
        )
        ids = np.where(policy.PART == part)[0]
        result[:, :, ids] = np.einsum(
            "msaud,hkud->msahk", payoff[:, :, ids], mass * (3 / total), optimize=True
        )
    return np.concatenate([result.mean(-1, keepdims=True), result], -1)


def gates(rate):
    # model, seed, arm, environment, inspection policy, mechanism (+ pooled)
    weighted = rate[:, :, :, :, -1]
    primary = weighted[:, :, 0]
    best_start = rate[:, :, 0, :, 1:3].max(-2)
    advantage = primary - best_start
    ext = weighted[:, :, policy.EXT]

    def avg(x):
        return np.stack([x[..., 0], x[..., 1:].mean(-1)], -1)

    def over(x, threshold):
        return np.all(x >= threshold - 1e-12, axis=-1)

    q = avg(primary[..., 0])
    return np.stack(
        [
            over(avg(advantage[..., 0]), 0.001),
            advantage[..., 1:].min((-1, -2)) >= -0.01 - 1e-12,
            over(q - avg(rate[:, :, 0, :, 0, 0]), 0.01),
            over(q - avg(weighted[:, :, 2, :, 0]), 0.03),
            over(q - avg(weighted[:, :, 9:11, :, 0]).max(2), 0.0),
            over(q - avg(ext[..., 0]).max(2), 0.01),
            (primary - ext.max(2))[..., 1:].min((-1, -2)) >= -0.02 - 1e-12,
        ],
        -1,
    )


def report():
    c, z, b, v, a, p = inputs()
    topic, pairs, language = key(a)
    payoff = costs(a, p, topic)
    rates = np.stack(
        [aggregate(c, z, b, v, shift.masses(c, z, e, r), payoff) for e, r in GRID],
        axis=3,
    )
    checks = gates(rates)
    return {
        "run": 6388,
        "registration": channel.REG,
        "freeze": FREEZE,
        "models": policy.MODELS,
        "methods": POLICIES,
        "arms": policy.ARMS,
        "sources": [
            PINS[n] for n in (6364, 6372, 6373, 6376, 6378, 6380, 6383, 6384, 6387)
        ],
        "layout": "Both outputs correct by model, seed, reader, environment, intervention and overall/single/XOR/AND. All 48 new tickets cross every context. Checks for intervention (2), integration (3) and unique effect (2). Old table of calls reused. Errors and reliabilities use R6381 units.",
    }, {
        "grid": GRID,
        "topic": topic,
        "pairs": pairs,
        "language": language,
        "payoff": payoff,
        "rate": rates,
        "checks": checks,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
