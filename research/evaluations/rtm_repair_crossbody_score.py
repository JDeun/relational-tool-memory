"""R6678. Separate requested actions, literal answers and stated priorities."""

import numpy as np
import rtm_repair_crossbody_policy as policy

io = policy.io
PINS = policy.PINS
data = policy.data
DEST = data.file(6678, "score")
# Digest of the frozen response and gate manifest, including input pins.
FREEZE = PINS.get(6677, "")
METRICS = ("recovery", "loss", "accuracy", "priority")
SOURCE = (6596, 6598, 6672, 6675, 6676, 6677)
PRIMARY = slice(14, 18)


def targets(a):
    old = io.load(data.prev.old.held.file(6596, "score"), PINS[6596])
    first = io.load(data.prev.old.held.file(6598, "harm"), PINS[6598])["literalGold"][
        :, 0
    ].astype(int)
    topic = old["topic"].astype(int)
    truth = np.tile(first, (18, 1))
    truth[14:16] = topic
    edge = np.take_along_axis(old["edge"][list(data.TAKE)], a["time"], axis=-1)
    edge = np.moveaxis(edge, -1, 0)
    if (
        edge.shape != (48, 4, 2, 16)
        or np.max(abs(edge)) > 1 + 1e-12
        or not np.isfinite(edge).all()
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("Unexpected reference actions")
    return edge, 1 - 2 * truth, 1 - 2 * topic


def metrics(sign, mask, edge, truth, priority):
    # Seed, reader, style, role, ticket, condition, population, path.
    if (
        sign.shape != (2, 7, 18, 2, 48, 4, 2, 16)
        or mask.shape != (4, 18, 2, 48)
        or mask.dtype.kind != "b"
        or not np.isin(sign, [-1, 0, 1]).all()
    ):
        raise ValueError("Expected balanced actions")
    output = []
    for active in mask:
        chosen = np.where(active[..., None, None, None], sign, sign[:, :1])
        act = chosen[:, :, :, 0]
        text = chosen[:, :, :, 1]
        right = text == truth[..., None, None, None]
        loss = right[:, :1] & ~right
        rate = 0.61375 + 0.21375 * (act * edge).mean(3)
        intent = act == priority[:, None, None, None]
        output.append(np.stack([rate, loss.mean(3), right.mean(3), intent.mean(3)], -1))
    result = np.stack(output, 1)
    np.testing.assert_array_equal(
        result[:, 3], np.broadcast_to(result[:, 3, :1], result[:, 3].shape)
    )
    return result


def report():
    if len(FREEZE) != 64:
        raise ValueError("Freeze the policy before scoring")
    a = io.load(data.DEST, PINS[6672])
    z = io.load(policy.DEST, PINS[6677])
    reference = targets(a)
    rows = []
    for j, name in enumerate(data.NAMES):
        v = io.load(data.file(6675 + j, "apply-" + name), PINS[6675 + j])["margin"]
        rows.append(metrics(np.sign(v).astype(np.int8), z["active"][j], *reference))
    m = np.stack(rows)
    raw = z["score"][:, :, :72].reshape(2, 2, 2, 18, 2)[:, :, :, PRIMARY, :]
    correct = ((raw > 0) == np.array([True, False])).sum(-2)
    return {
        "run": 6678,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[n] for n in SOURCE],
        "metrics": METRICS,
        "layout": "Model, seed, gate, reader, style, condition, population, path, metric. Mean over the 48 tickets. The priority metric is descriptive for recovery actions. Text questions ask priority only at styles 14 and 15. Classifier correct by model, gate, language and role, four distinct new instructions each.",
    }, {
        "metric": m,
        "correct": correct,
        "ordinary": z["ordinary"].sum(-1),
        "fresh": m[:, :, :, :, PRIMARY].mean((4, 7)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
