"""R6629. Count lost and recovered answers on irrelevant requests."""

import numpy as np
import rtm_repair_replica_harm as previous
import rtm_repair_span_score as score

io = score.io
data = score.data
PINS = score.PINS
DEST = data.file(6629, "protect")


def ordinary(active):
    rows = []
    for j, name in enumerate(score.policy.MODELS):
        u = io.load(data.file(6625 + j, "apply-" + name), PINS[6625 + j])
        display = u["display"]
        mask = active[j, :, 96:]
        np.testing.assert_array_equal(display.sum(1), np.ones(24))
        # Reorder gates only for the historical assessor's on/off sentinels.
        order = np.array([0, 1, 2, 3, 6, 7, 4, 5])
        result = []
        for role in score.policy.ROLES:
            answer = previous.assess(u[role + "_ordinary_logits"], display, mask[order])
            result.append(answer[:, np.argsort(order)])
        rows.append(np.stack(result, 1))
    return np.stack(rows)


def report():
    v, ticket, active = score.inputs()
    labels = io.load(previous.DEST, PINS[6598])["literalGold"][:, 0]
    target = 1 - 2 * labels[ticket]
    if not np.isin(target, [-1, 1]).all():
        raise ValueError("Unbalanced key")
    shape = (2, 2, 8, len(score.policy.HEADS), *ticket.shape[:-1])
    path, loss, gain, flip = (np.empty(shape) for i in range(4))
    for m, a, chosen in score.routed(v, ticket, active, 1):
        off = chosen[:, 1:2]
        before = off == target
        good = chosen == target
        path[m, :, a] = good.mean(-1)
        loss[m, :, a] = (before & ~good).mean(-1)
        gain[m, :, a] = (~before & good).mean(-1)
        flip[m, :, a] = (chosen != off).mean(-1)
    np.testing.assert_allclose(
        path, path[:, :, :, 1:2] + gain - loss, atol=1.0e-14, rtol=0
    )
    general = ordinary(active)
    counts = general.sum(-2)
    safe = loss[:, :, :, 0].mean(-1) <= 0.01 + 1.0e-12
    return {
        "run": 6629,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6591, 6598, 6622, 6625, 6626, 6627)],
        "layout": "Literal correct, lost, gained and changed fractions per trajectory on display-balanced decisions. Zero margin counts as incorrect. Ordinary flags by model, seed, forced vector source, activation, question and metric (base correct, correct, flip, lost, gained) require both displays. The general stress vectors are sampled from tickets.",
    }, {
        "path": path,
        "loss": loss,
        "gain": gain,
        "flip": flip,
        "general": general,
        "counts": counts,
        "safe": safe,
        "noLoss": counts[..., 3] == 0,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
