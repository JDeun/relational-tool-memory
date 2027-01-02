"""R7080. Replay the three probe sources and count corrected outcome frequencies."""

from itertools import product

import numpy as np
import rtm_repair_pairaudit_policy as src
from rtm_repair_anchorkey_verify import read
from rtm_repair_casewrite_tools import _run, call
from rtm_repair_exampleprobe_parse import parse

io, PINS = src.io, src.PINS
DEST = src.file(7080, "verify")
LABELS = ((1, 1), (-1, -1), (-1, 1), (1, -1))
WEIGHTS = (2, 2, 1, 1)
CHANGE = np.array([0, 1, 6, 10, 20])
NOISE = np.array([0, 1, 3, 5, 10])
# English and local label weights, old-record error, two independent probe
# errors, then four parts for choosing one support or two of eight tickets.
DEN = 6 * 6 * 50 * 10 * 10 * 4
DIRECT = (1, 2, 3, 4, 5, 6, 7, 10, 12)


def replay(data, policy):
    """Confirm the first endpoint's exact text for each actual orientation."""
    past, diag, live = (
        policy[k] for k in ("historyReply", "diagnosticReply", "liveReply")
    )
    if past.shape != (8, 2, 2) or diag.shape != (8, 2, 2) or live.shape != (2, 64):
        raise ValueError("Incomplete probe traces")
    expected = set(np.ndindex(8, 2, 2, 2))
    for field in ("historyIndex", "index"):
        index = data[field]
        if (
            index.shape != (64, 4)
            or index.dtype.kind not in "iu"
            or set(map(tuple, index)) != expected
        ):
            raise ValueError("Missing or repeated operation ticket")
    lookup = {
        tuple(key): value
        for key, value in zip(data["historyIndex"], data["historyExample"], strict=True)
    }
    for g, m, v in np.ndindex(8, 2, 2):
        x, y = lookup[g, 0, m, v]
        other, opposite = lookup[g, 0, 1 - m, v]
        if other != x or y == opposite or _run(g, m, x) != y or past[g, m, v] != y:
            raise ValueError("Incorrect English support response")
        stage = 2 + v
        probe, response = call(g, m, 0, stage)
        if (
            probe != data["inputs"][g, stage]
            or response != data["outputs"][g, 0, m, stage]
            or response == data["outputs"][g, 0, 1 - m, stage]
            or diag[g, m, v] != response
        ):
            raise ValueError("Incorrect mapping diagnostic")
    pairs = {}
    for t, (g, lang, side, variant) in enumerate(data["index"]):
        x, y = data["example"][t]
        displays = data["prompt"][t]
        if len(displays) != 2 or any(parse(text) != (x, y) for text in displays):
            raise ValueError("Changed visible example")
        for m in (0, 1):
            response = _run(g, m, x)
            if response != live[m, t] or (response == y) != (m == side):
                raise ValueError("Incorrect live endpoint response")
        key = (g, lang, variant)
        item = (x, *live[:, t])
        if pairs.setdefault(key, item) != item:
            raise ValueError("Mismatched input or response across paired tickets")
    if len({item[0] for item in pairs.values()}) != 32:
        raise ValueError("Expected four distinct paired inputs per group")
    return data["index"]


def frequencies():
    """Factor out the fair current orientation by using all signs relative to D.

    The first axis distinguishes shared errors (also every English ticket)
    from independent Korean errors. Last axes encode corrected labels and
    whether the selected mapping is wrong. Direct example calls bypass both.
    """
    mass = np.zeros((2, 5, 5, 5, 4, 2), dtype=np.int64)
    direct = np.zeros((2, 5, 5, 5), dtype=np.int64)
    old_wrong = 5 + 2 * CHANGE
    for independent, e, k in np.ndindex(2, 4, 4):
        if not independent and e != k:
            continue
        english, local = LABELS[e], LABELS[k]
        label_weight = WEIGHTS[e] * (WEIGHTS[k] if independent else 6)
        for a, first, second in product((1, -1), repeat=3):
            # a = A*D, and each fresh call has sign D times its own noise.
            previous = old_wrong if a < 0 else 50 - old_wrong
            n0 = NOISE if first < 0 else 10 - NOISE
            n1 = NOISE if second < 0 else 10 - NOISE
            weight = label_weight * np.outer(previous, n0 * n1)
            repaired = (
                local[0] * a * first * english[0],
                local[1] * a * second * english[1],
            )
            mass[independent, :, :, 0, LABELS.index(repaired), int(a < 0)] += 4 * weight
            for v in (0, 1):
                one = list(local)
                one[v] *= first * second * english[v]
                slot = LABELS.index(tuple(one))
                mass[independent, :, :, 1, slot, int(first < 0)] += 2 * weight
            diagnosed = first if first == second else a
            mass[independent, :, :, 2, k, int(diagnosed < 0)] += 4 * weight
            mass[independent, :, :, 3, k, int(a < 0)] += 3 * weight
            # Every ticket is selected with probability two out of eight.
            # A direct example is correct exactly when its fresh sign is clean.
            if first > 0:
                direct[independent, :, :, 3] += weight
            mass[independent, :, :, 4, k, int(a < 0)] += 4 * weight
    totals = mass.sum((-1, -2))
    totals[..., 3] += DEN // 4
    if (
        not (totals == DEN).all()
        or not (direct[..., 3] == (10 - NOISE) * DEN // 40).all()
    ):
        raise ValueError("Lost orientation or live-example probability mass")
    return mass, direct


def expected(choices, index):
    if choices.shape != (2, 4, 13, 64) or not np.isin(choices, (-1, 0, 1)).all():
        raise ValueError("Invalid R7075 decisions")
    truth = 1 - 2 * index[:, 2].astype(int)
    language = index[:, 1]
    mass, direct = frequencies()
    # Twice the hits gives ties exactly one unit. Multiply the eight latent
    # (label, mapping) counts by every model, reader and ticket together.
    aligned = choices.astype(np.int64) * truth
    hits = np.stack([1 + aligned, 1 - aligned], axis=2).transpose(1, 2, 0, 3, 4)
    numerator = np.tensordot(mass, hits, axes=((-2, -1), (0, 1)))
    numerator += 2 * direct[..., None, None, None]
    # The independent regime changes only the Korean tickets.
    numerator[1, ..., language == 0] = numerator[0, ..., language == 0]
    rate = numerator / (2 * DEN)
    main = rate[0, 1, 0]

    def gaps(keep):
        avg = main[..., keep].mean(-1)
        y = avg[0, :, 8]
        return np.column_stack(
            [y - avg[1:4, :, 8].max(0), y - avg[0][:, DIRECT].max(1)]
        )

    return {
        "rate": rate,
        "distinctLive": 2 * rate[:, :, :, 3] - rate[:, :, :, 4],
        "delta": gaps(np.ones(64, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
        "language": np.stack(
            [rate[:, 1, 0][..., language == lang].mean(-1) for lang in range(2)], axis=1
        ),
    }


def verify(data, previous, policy, score):
    # Check paired inputs and both replies before verifying reuse.
    index = replay(data, policy)
    want = expected(previous["choice"], index)
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = (
            diff.max(-1) if key in ("rate", "distinctLive") else diff
        )
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect outcomes, comparisons or language means")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(want["rate"].size),
        "distinctChecked": np.asarray(want["distinctLive"].size),
        "responses": np.asarray(
            sum(
                policy[k].size for k in ("historyReply", "diagnosticReply", "liveReply")
            )
        ),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.prev.DEST, PINS[7072])
    previous = io.load(src.prev.file(7075, "policy"), PINS[7075])
    policy = io.load(src.DEST, PINS[7078])
    score = io.load(src.file(7079, "score"), PINS[7079])
    return {
        "run": 7080,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7072, 7075, 7078, 7079)],
        "layout": "Replay support, diagnostic and live endpoint responses. Count corrected labels and inferred orientation relative to the true map with integer frequencies. Compare every request rate, full and omitted-group advantage, and language mean.",
    }, verify(data, previous, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
