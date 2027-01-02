"""R6743. Replay each held instruction and ticket from separately frozen inputs."""

import numpy as np
import rtm_repair_crossbody_score as previous
import rtm_repair_gatehold_data as data

io, PINS, REG = data.io, data.PINS, data.REG
DEST = data.file(6743, "verify")
SIGN = (2, 7, 8, 2, 48, 4, 2, 16)


def gates(a, scores, task, general):
    """Recover question indices from the actual text, without trusting row labels."""
    if (
        scores.shape != (2, 3, 104)
        or task.shape != (2, 768)
        or general.shape != (2, 24)
        or not all(np.isfinite(x).all() for x in (scores, task, general))
        or a["heldIndex"].shape != (2, 8, 2)
        or a["ordinaryIndex"].shape != (24,)
        or a["language"].shape != (48,)
        or not np.isin(a["language"], [0, 1]).all()
    ):
        raise ValueError("Invalid gate inputs")
    held, ordinary = a["heldIndex"], a["ordinaryIndex"]
    ids = np.concatenate((a["trainIndex"], held.ravel(), ordinary))
    np.testing.assert_array_equal(np.sort(ids), np.arange(104))
    lookup = {s: j for j, s in enumerate(a["question"])}
    if len(lookup) != 104:
        raise ValueError("Repeated instruction")
    rows = np.array([lookup[s.splitlines()[-1]] for s in a["prefix"]])
    np.testing.assert_array_equal(rows, a["row"])
    np.testing.assert_array_equal(
        rows.reshape(8, 2, 48), held[a["language"]].transpose(1, 2, 0)
    )
    active = np.zeros((2, 5, 768), dtype=bool)
    ordinary_mask = np.zeros((2, 5, 24), dtype=bool)
    active[:, 3] = True
    ordinary_mask[:, 3] = True
    correct = np.zeros((2, 3, 2, 2), dtype=int)
    for model, gate in np.ndindex(2, 3):
        enabled = scores[model, gate] > 0
        active[model, gate] = enabled[rows] & (task[model] > 0)
        ordinary_mask[model, gate] = enabled[ordinary] & (general[model] > 0)
        for lang in range(2):
            correct[model, gate, lang, 0] = np.count_nonzero(enabled[held[lang, :, 0]])
            correct[model, gate, lang, 1] = np.count_nonzero(~enabled[held[lang, :, 1]])
    return active.reshape(2, 5, 8, 2, 48), ordinary_mask, correct


def replay(sign, active, edge, priority, first):
    """Integrate one recipient at a time. Literal loss uses all 48 recipients."""
    if (
        sign.shape != SIGN
        or not np.isin(sign, [-1, 0, 1]).all()
        or active.shape != (5, 8, 2, 48)
        or active.dtype.kind != "b"
        or edge.shape != (48, 4, 2, 16)
        or not np.isfinite(edge).all()
        or np.max(abs(edge)) > 1 + 1e-12
        or priority.shape != (48,)
        or first.shape != (48,)
        or not np.isin([priority, first], [-1, 1]).all()
    ):
        raise ValueError("Invalid replay inputs")
    out = np.zeros((2, 5, 7, 8, 4, 2, 16, 4))
    for i in range(48):
        chosen = []
        for role in range(2):
            votes = sign[:, None, :, :, role, i]
            use = active[None, :, None, :, role, i, None, None, None]
            chosen.append(np.where(use, votes, votes[:, :, :1]))
        repair, text = chosen
        # A tied repair earns the mean payoff. Tied answers do not count as correct.
        good = 0.61375 + 0.21375 * edge[i]
        bad = 0.61375 - 0.21375 * edge[i]
        out[..., 0] += np.where(repair > 0, good, np.where(repair < 0, bad, 0.61375))
        gold = np.repeat([priority[i], first[i]], 4)[:, None, None, None]
        was_right = sign[:, None, :1, :, 1, i] == gold
        out[..., 1] += was_right & (text != gold)
        out[..., 2] += text == gold
        out[..., 3] += repair == priority[i]
    return out / 48


def report():
    a = io.load(data.DEST, PINS[6735])
    old = io.load(data.old.DEST, PINS[6672])
    p = io.load(data.file(6738, "policy"), PINS[6738])
    frozen = io.load(data.file(6741, "freeze"), PINS[6741])
    grade = io.load(data.file(6742, "score"), PINS[6742])
    equal = np.testing.assert_array_equal
    equal(a["question"][a["ordinaryIndex"]], old["question"][72:])
    for key in ("family", "language"):
        equal(a[key], old[key])
    general = np.stack(
        [
            io.load(data.old.file(6675 + j, "apply-" + name), PINS[6675 + j])["task"][
                -24:
            ]
            for j, name in enumerate(data.old.NAMES)
        ]
    )
    active, ordinary, correct = gates(a, p["scores"], p["task"], general)
    for item in (p, frozen):
        for key, expected in (("active", active), ("ordinary", ordinary)):
            if item[key].dtype.kind != "b":
                raise ValueError("Gate masks must be boolean")
            equal(item[key], expected)
    equal(grade["correct"], correct)
    equal(grade["ordinary"], ordinary.sum(-1))
    held = p["scores"][:, :, a["heldIndex"]] > 0
    equal(grade["miss"], held == np.array([False, True]))
    equal(grade["ordinaryRaw"], (p["scores"][:, :, a["ordinaryIndex"]] > 0).sum(-1))
    np.testing.assert_allclose(
        grade["enabled"], active.sum((2, 4)) / 384, rtol=0, atol=1e-12
    )
    if (
        frozen["sign"].shape != (2, *SIGN)
        or grade["metric"].shape != (2, 2, 5, 7, 8, 4, 2, 16, 4)
        or not np.isfinite(grade["metric"]).all()
    ):
        raise ValueError("Unexpected frozen decisions or scores")

    edge, literal, priority = previous.targets(old)
    first = literal[16]
    equal(literal[17], first)
    errors = []
    for j, name in enumerate(data.old.NAMES):
        margin = io.load(data.file(6739 + j, "apply-" + name), PINS[6739 + j])["margin"]
        if margin.shape != SIGN or not np.isfinite(margin).all():
            raise ValueError("Invalid reader margins")
        sign = np.sign(margin).astype(np.int8)
        equal(frozen["sign"][j], sign)
        expected = replay(sign, active[j], edge, priority, first)
        actual = grade["metric"][j]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            grade["fresh"][j], expected.mean(6).mean(3), atol=1e-12, rtol=0
        )
        errors.append(np.max(abs(actual - expected), axis=tuple(range(7))))
    sources = (6596, 6598, 6672, 6675, 6676, 6735, 6738, 6739, 6740, 6741, 6742)
    return {
        "run": 6743,
        "registration": REG,
        "freeze": PINS[6741],
        "sources": [PINS[n] for n in sources],
        "layout": (
            "Maximum absolute error by backbone and metric, instruction-only correct "
            "counts by backbone, rule, language and role, ordinary activations by "
            "backbone and rule. Exact checks of all frozen gates and reader signs."
        ),
    }, {
        "metricError": np.stack(errors),
        "correct": correct,
        "ordinary": ordinary.sum(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
