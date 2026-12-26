"""R6781. Check negative-fold thresholds, frozen decisions and all path swaps."""

import numpy as np
import rtm_repair_allswap_verify as swaps
import rtm_repair_cautious_data as src
import rtm_repair_gatehold_verify as held

io, PINS = src.io, src.PINS
DEST = src.file(6781, "verify")
EQUAL = np.testing.assert_array_equal


def _errors(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing or invalid comparison cells")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    return abs(a - b)


def gates(a, policy, general):
    """Use the last prompt line as the key and keep standalone and task gates separate."""
    index, ordinary, train = a["heldIndex"], a["ordinaryIndex"], a["trainIndex"]
    scores, task = policy["scores"], policy["task"]
    oof, prior = policy["oof"], policy["prior48"]
    if (
        index.shape != (2, 8, 2)
        or ordinary.shape != (24,)
        or train.shape != (80,)
        or a["question"].shape != (136,)
        or a["language"].shape != (48,)
        or not np.isin(a["language"], [0, 1]).all()
        or scores.shape != (2, 3, 136)
        or task.shape != (2, 768)
        or general.shape != (2, 24)
        or oof.shape != (2, 2, 80)
        or prior.shape != (2, 136)
        or not all(np.isfinite(v).all() for v in (scores, task, general, oof, prior))
    ):
        raise ValueError("Wrong gate or fold layout")
    EQUAL(np.sort(np.concatenate([train, index.ravel(), ordinary])), np.arange(136))
    EQUAL(a["trainY"].reshape(2, 20, 2), np.tile([1, -1], (2, 20, 1)))
    EQUAL(a["locale"][train], np.repeat([0, 1], 40))
    EQUAL(a["locale"][index].ravel(), np.repeat([0, 1], 16))
    lookup = {s: j for j, s in enumerate(a["question"])}
    if len(lookup) != 136:
        raise ValueError("Duplicate instruction")
    rows = np.array([lookup[s.rstrip().splitlines()[-1]] for s in a["prefix"]])
    EQUAL(rows, a["row"])
    EQUAL(rows.reshape(8, 2, 48), index[a["language"]].transpose(1, 2, 0))

    # Each omitted pair contributes two negative roles, one from each language.
    negative = oof.reshape(2, 2, 2, 20, 2)[..., 1]
    threshold = np.maximum(0, negative.max((2, 3)))
    EQUAL(threshold, policy["threshold"])
    EQUAL(scores[:, 0], scores[:, 2] - threshold[:, 0, None])
    EQUAL(oof[0, 1], oof[1, 1])
    EQUAL(scores[0, 1], scores[1, 1])
    enabled = scores > 0
    EQUAL(enabled[:, 0], scores[:, 2] > threshold[:, 0, None])
    active = np.zeros((2, 5, 768), bool)
    general_mask = np.zeros((2, 5, 24), bool)
    active[:, 3] = general_mask[:, 3] = True
    for m in range(2):
        for gate in range(3):
            active[m, gate] = (task[m] > 0) & enabled[m, gate, rows]
            general_mask[m, gate] = (general[m] > 0) & enabled[m, gate, ordinary]
    miss = enabled[:, :, index].copy()
    miss[..., 0] = ~miss[..., 0]
    correct48 = prior[:, index] > 0
    correct48[..., 1] = ~correct48[..., 1]
    active = active.reshape(2, 5, 8, 2, 48)
    return (
        active,
        general_mask,
        {
            "miss": miss,
            "correct": 8 - miss.sum(-2),
            "correct48": correct48.sum(-2),
            "ordinaryRaw": enabled[:, :, ordinary].sum(-1),
            "ordinary": general_mask.sum(-1),
            "enabled": active.sum((2, 4)) / 384,
        },
    )


def report():
    a = io.load(src.DEST, PINS[6773])
    policy = io.load(src.file(6776, "policy"), PINS[6776])
    frozen = io.load(src.file(6779, "freeze"), PINS[6779])
    grade = io.load(src.file(6780, "score"), PINS[6780])
    old = src.previous.old
    bodies = io.load(old.DEST, PINS[6672])
    for key in ("family", "language"):
        EQUAL(a[key], bodies[key])
    EQUAL(a["question"][a["ordinaryIndex"]], bodies["question"][72:])
    general = np.stack(
        [
            io.load(old.file(6675 + j, "apply-" + name), PINS[6675 + j])["task"][-24:]
            for j, name in enumerate(old.NAMES)
        ]
    )
    active, ordinary, standalone = gates(a, policy, general)
    for record in (policy, frozen):
        for key, expected in (("active", active), ("ordinary", ordinary)):
            if record[key].dtype.kind != "b":
                raise ValueError("Nonbinary activation")
            EQUAL(record[key], expected)
    for key, expected in standalone.items():
        EQUAL(grade[key], expected)
    if (
        frozen["sign"].shape != (2, *held.SIGN)
        or grade["metric"].shape != (2, 2, 5, 7, 8, 4, 2, 16, 4)
        or grade["fresh"].shape != (2, 2, 5, 7, 4, 2, 4)
        or grade["table"].shape != (2, 2, 5, 7, 4, 2, 2, 8, 8, 4)
    ):
        raise ValueError("Incomplete answer or exchange table")
    edge, literal, priority = held.previous.targets(bodies)
    EQUAL(literal[16], literal[17])
    metric_error, fresh_error, table_error, own = [], [], [], []
    for j, name in enumerate(old.NAMES):
        margin = io.load(src.file(6777 + j, "apply-" + name), PINS[6777 + j])["margin"]
        if margin.shape != held.SIGN or not np.isfinite(margin).all():
            raise ValueError("Missing signed decisions")
        sign = np.sign(margin).astype(np.int8)
        EQUAL(sign, frozen["sign"][j])
        metric = held.replay(sign, active[j], edge, priority, literal[16])
        fresh = metric.mean(6).mean(3)
        table = swaps.replay(sign, active[j], edge)
        own.append(metric[..., 0].mean(3))
        for field, rebuilt, errors in (
            ("metric", metric, metric_error),
            ("fresh", fresh, fresh_error),
            ("table", table, table_error),
        ):
            errors.append(_errors(grade[field][j], rebuilt).reshape(-1, 4).max(0))
    own_error = swaps.controls(grade["table"], np.stack(own))
    sources = (6596, 6598, 6672, 6675, 6676, 6773, 6776, 6777, 6778, 6779, 6780)
    return {
        "run": 6781,
        "registration": src.REG,
        "freeze": PINS[6779],
        "sources": [PINS[n] for n in sources],
        "layout": (
            "Thresholds from negative out-of-fold scores, exact checks of gate "
            "decisions, standalone counts and signed reader choices. Maximum "
            "discrepancies by model and metric for ticket scores, their means and "
            "all directed exchanges. Original path discrepancies by model."
        ),
    }, {
        "metricError": np.stack(metric_error),
        "freshError": np.stack(fresh_error),
        "tableError": np.stack(table_error),
        "ownError": own_error,
        "threshold": policy["threshold"],
        "correct": standalone["correct"],
        "correct48": standalone["correct48"],
        "ordinary": standalone["ordinary"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
