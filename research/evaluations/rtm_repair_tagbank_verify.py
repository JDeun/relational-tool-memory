"""R7101. Replay the tools, rebuild all eleven readers and verify the comparisons."""

from unicodedata import normalize

import numpy as np
import rtm_repair_tagbank_data as src
import rtm_repair_tagbank_direct as direct
from rtm_repair_tagbank_tools import bank, execute

io, PINS = src.io, src.PINS
DEST = src.file(7101, "verify")
SIGNS = np.array([(1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0)])


def validate(data):
    canonical = np.indices((8, 2, 2, 2)).reshape(4, -1).T
    idx, order = data["index"], data["order"]
    history, live = data["historyExample"], data["example"]
    if (
        history.shape != (64, 2)
        or live.shape != (128, 2)
        or not np.array_equal(data["historyIndex"], canonical)
        or not np.array_equal(data["receipt"], 1 - 2 * canonical[:, 2])
        or idx.shape != (128, 3)
        or idx.dtype.kind not in "iu"
        or not np.isin(idx[:, 0], np.arange(8)).all()
        or not np.isin(idx[:, 1:], (0, 1)).all()
        or order.shape != (128, 4)
        or order.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid examples, receipt or operation assignment")
    route = 2 * idx[:, 0].astype(int) + idx[:, 1].astype(int)
    keys = 2 * route + idx[:, 2].astype(int)
    if not np.array_equal(np.sort(keys), np.repeat(np.arange(32), 4)):
        raise ValueError("Unbalanced group, language or role")
    if not np.array_equal(np.sort(order, axis=1), 4 * route[:, None] + np.arange(4)):
        raise ValueError("Incorrect displayed support rows")
    values = bank()
    if (
        len({"".join(normalize("NFC", s).casefold().split()) for s in values.flat})
        != 160
    ):
        raise ValueError("Repeated bank entry")
    for (g, l, s, v), (x, y) in zip(canonical, history, strict=True):
        if (
            x != values[g, 2 * l + v]
            or y != execute(g, s, x)
            or y == execute(g, 1 - s, x)
        ):
            raise ValueError("Incorrect or ambiguous history")
    for g in range(8):
        examples = live[idx[:, 0] == g, 0]
        if not np.array_equal(np.sort(examples), np.sort(values[g, 4:])):
            raise ValueError("Overlapping or missing test inputs")
    for (g, _, s), (x, y) in zip(idx, live, strict=True):
        if y != execute(g, s, x) or y == execute(g, 1 - int(s), x):
            raise ValueError("Incorrect or ambiguous live output")


def labels(data):
    variant = data["historyIndex"][:, 3]
    return SIGNS[:, variant] * data["receipt"]


def strings(data):
    return np.stack(
        [
            direct.scores(
                data["historyExample"], data["example"], data["index"][:, :2], row
            )
            for row in labels(data)
        ]
    )


def unit(a):
    n = np.sqrt(np.einsum("...d,...d->...", a, a))
    if not np.isfinite(n).all() or not (n > 0).all():
        raise ValueError("Invalid hidden norm")
    return a / n[..., None]


def projection(points, query, signs):
    """Compare squared distances from the two active centroids in one ticket."""
    first = points[signs == 1].mean(0)
    second = points[signs == -1].mean(0)
    axis = first - second
    den = axis @ axis
    if den <= 4e-24:
        return 0.0
    a = query - first
    b = query - second
    return np.clip((b @ b - a @ a) / den, -1.0, 1.0)


def hidden_readers(data, hidden):
    if hidden.ndim != 4 or hidden.shape[:3] != (128, 2, 5):
        raise ValueError("Invalid hidden panel")
    rows = unit(unit(hidden.astype(float)).mean(axis=1))
    lbl = labels(data)
    result = np.empty((6, 2, 128))
    for i, ids in enumerate(data["order"]):
        v = data["historyIndex"][ids, 3]
        points, query = rows[i, :4], rows[i, 4]
        for state, signs in enumerate(lbl[:, ids]):
            result[state, 0, i] = projection(points, query, signs)
            parts = []
            for variant in (0, 1):
                use = v == variant
                if signs[use].any():
                    parts.append(projection(points[use], query, signs[use]))
            result[state, 1, i] = np.mean(parts)
    return result


def vote(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    return (x > 1e-12).astype(np.int8) - (x < -1e-12).astype(np.int8)


def readers(data, raw, text):
    logits = raw["logits"].astype(float)
    drift = raw["ordinaryError"]
    if (
        logits.shape != (16, 128, 2, 2)
        or text.shape != (6, 5, 128)
        or drift.shape != (24,)
        or not np.isfinite(drift).all()
        or not (drift >= 0).all()
        or any(
            raw[k].shape != (24,) or not np.isfinite(raw[k]).all()
            for k in ("ordinaryFirst", "ordinaryLast")
        )
    ):
        raise ValueError("Wrong logit, bypass or text shape")
    diff = logits[..., 0] - logits[..., 1]
    top = vote(diff[..., 0] - diff[..., 1])
    choice = np.empty((6, 11, 128), dtype=np.int8)
    choice[:, 0] = top[0]
    choice[:, 1] = top[1:7]
    choice[:, 2] = top[8:14]
    choice[:, 3:8] = vote(text)
    choice[:, 8:10] = vote(hidden_readers(data, raw["hidden"]))
    choice[:, 10] = vote(choice[:, [1, 7, 8]].sum(1))
    local = np.where(data["index"][:, 0] == 2, 9, 8)
    t = np.arange(128)
    error = np.asarray(
        [
            np.max(abs(logits[14] - logits[local, t])),
            np.max(abs(logits[15] - logits[8])),
            drift.max(),
        ]
    )
    restored = (
        (error <= 0.002).all()
        and np.array_equal(top[14], top[local, t])
        and np.array_equal(top[15], top[8])
        and np.array_equal(raw["ordinaryFirst"], raw["ordinaryLast"])
    )
    return choice, top[7], restored, error


def expected(choice, shared, index):
    if (
        choice.shape != (2, 6, 11, 128)
        or shared.shape != (2, 128)
        or not np.isin(choice, (-1, 0, 1)).all()
        or not np.isin(shared, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid reader choices")
    target = 1 - 2 * index[:, 2].astype(int)
    hit = (1 + target * choice) / 2
    common = (1 + target * shared) / 2

    def gaps(keep):
        rates = hit[:, 0][..., keep].mean(-1)
        baseline = common[:, keep].mean(-1)
        strongest = np.delete(rates, 2, axis=1).max(1)
        return rates[:, 2, None] - np.column_stack([rates[:, 0], baseline, strongest])

    return {
        "hit": hit,
        "delta": gaps(np.ones(128, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def verify(data, captures, policy, score):
    from rtm_repair_tagbank_check import physical

    validate(data)
    text = strings(data)
    geometry = np.stack([physical(data, raw) for raw in captures])
    if geometry.shape != (2, 2) or not np.isfinite(geometry).all():
        raise ValueError("Incomplete physical checks")
    rows = [readers(data, raw, text) for raw in captures]
    choices, shared, restored, drift = (np.stack(v) for v in zip(*rows, strict=True))
    for k, v in (("choice", choices), ("shared", shared), ("passed", restored)):
        if not np.array_equal(policy[k], v):
            raise ValueError(f"Incorrect {k} in frozen policy")
    errors = {}
    for k, value in expected(choices, shared, data["index"]).items():
        if score[k].shape != value.shape or not np.isfinite(score[k]).all():
            raise ValueError(f"Malformed {k} in grading")
        diff = abs(value - score[k])
        errors[k + "Error"] = diff.max(-1) if k == "hit" else diff
    worst = max(e.max() for e in errors.values())
    if worst > 1e-12:
        raise ValueError("Incorrect accuracy or control comparison")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "geometryError": geometry,
        "restored": restored,
        "logitError": drift,
        "checked": np.asarray(choices.size),
        "decisions": np.asarray(choices.size + shared.size),
        "passed": np.asarray(restored.all()),
    }


def report():
    data = io.load(src.DEST, PINS[7096])
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7097)
    ]
    policy = io.load(src.file(7099, "policy"), PINS[7099])
    score = io.load(src.file(7100, "score"), PINS[7100])
    return {
        "run": 7101,
        "registration": src.REG,
        "sources": [PINS[n] for n in range(7096, 7101)],
        "layout": "Replay historical and live outputs. Independently reconstruct normalized hidden comparisons and votes, reusing frozen string functions. Logit errors by local reversal, restoration and bypass. Check contextual accuracy gaps against blank, shared and best other reader.",
    }, verify(data, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
