"""R7077. Independent axis comparisons and reliability-gated case decisions."""

import numpy as np
import rtm_repair_axisprobe_check as check
import rtm_repair_axisprobe_data as src
import rtm_repair_iodelta_data as earlier
import rtm_repair_iodelta_verify as prior
from rtm_repair_anchorkey_verify import read, vote

io, PINS = src.io, src.PINS
DEST = src.file(7077, "verify")
CORRUPT = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
WRITES = (1, 2, 8, 9)
LEGACY = (6, 7, 11, 12)
DIRECT = (1, 2, 3, 4, 5, 6, 7, 10, 12)


def characters(data):
    """Reassign historical examples before computing each literal prototype."""
    clean, current = prior.characters(data)
    values = [current]
    for signs in CORRUPT[1:]:
        reassigned = data["historyIndex"].copy()
        invert = signs[reassigned[:, 3]] < 0
        reassigned[invert, 2] = 1 - reassigned[invert, 2]
        values.append(prior.characters(dict(data, historyIndex=reassigned))[1])
    return clean, np.stack(values)


def calibrate(raw, index, h):
    """Estimate all slopes on the 56 clean calibration rows outside each group."""
    a, y = prior.margin(read(raw, "calibrationLogits", (2, 64, 2, 2)))
    scores = read(raw, "calibrationScore", (2, 64, 3))[1]
    fields = prior.designs(a, y, scores, h)
    weights = []
    slopes = []
    for g in range(8):
        keep = index[:, 0] != g
        if keep.sum() != 56:
            raise ValueError("Invalid held-out fold")
        target = 1 - 2 * index[keep, 2].astype(int)
        weights.append([prior.solve(x[keep], target) for x in fields])
        s = scores[keep, 0]
        if not s @ s > 0:
            raise ValueError("Undefined response slope")
        slopes.append(np.linalg.lstsq(s[:, None], y[keep] - a[keep], rcond=None)[0][0])
    return [np.stack(k) for k in zip(*weights, strict=True)], np.array(slopes)


def gates(individual, pooled):
    """Require three identical nonzero votes after changing the local labels."""
    if individual.shape != (64, 2) or not np.isfinite(individual).all():
        raise ValueError("Missing per-input scores")
    first, second = vote(individual).T
    both = vote(pooled)
    return (
        (both != 0)
        & (both == CORRUPT[:, 0, None] * first)
        & (both == CORRUPT[:, 1, None] * second)
    )


def readers(raw, calibration_index, group, old_h, h, individual):
    weights, slopes = calibrate(raw, calibration_index, old_h)
    logits = read(raw, "logits", (13, 64, 2, 2))
    scores = read(raw, "score", (13, 64, 3))
    use = gates(individual, scores[list(WRITES), :, 0])
    margins = prior.margin(logits)
    a = margins[0]
    rows = []
    for k, (new, old) in enumerate(zip(WRITES, LEGACY, strict=True)):
        y, s = margins[new], scores[new, :, 0]
        fields = prior.designs(a, y, scores[new], h[k])
        fitted = [
            (values * beta[group]).sum(1)
            for values, beta in zip(fields, weights, strict=True)
        ]
        rows.append(
            vote(
                np.stack(
                    [
                        *fitted,
                        a,
                        *scores[new].T,
                        h[k],
                        y,
                        margins[old],
                        a + slopes[group] * s,
                        np.where(use[k], y, a),
                        np.where(use[k], s, a),
                    ]
                )
            )
        )

    primary = vote(margins)
    matched = True
    errors = []
    tickets = np.arange(64)
    for stage in (3, 4, 5, 10):
        ref = np.where((group == 4) & (stage == 4), 2, 1)
        errors.append(abs(logits[stage] - logits[ref, tickets]).max())
        matched &= np.array_equal(primary[stage], primary[ref, tickets])
    errors.append(abs(read(raw, "ordinaryError", (6,))).max())
    ordinary = np.array_equal(
        read(raw, "ordinaryFirst", (6,)), read(raw, "ordinaryLast", (6,))
    )
    return (
        np.stack(rows),
        use,
        matched and ordinary and max(errors) <= 0.002,
        np.array(errors),
    )


def expected(choices, index, prompts):
    """Count hits under the joint endpoint law before mixing label states."""
    if choices.shape != (2, 4, 13, 64) or not np.isin(choices, (-1, 0, 1)).all():
        raise ValueError("Invalid axis reader decisions")
    target = 1 - 2 * index[:, 2].astype(int)
    joint = prior.reference()["joint"]
    conditional = np.zeros((5, 5, 2, 4, 13, 64))
    for true, inferred in np.ndindex(2, 2):
        selected = choices * (1 - 2 * inferred)
        correct = selected == target * (1 - 2 * true)
        hit = np.where(selected == 0, 0.5, correct)
        conditional += joint[:, :, true, inferred, None, None, None, None] * hit
    clean, flipped = conditional[:, :, :, 0], conditional[:, :, :, 1]
    rate = np.stack(
        [((10 - n) * clean + n * flipped) / 10 for n in (0, 1, 3, 5, 10)], axis=2
    )

    def gaps(keep):
        avg = rate[1, 1, 0][..., keep].mean(-1)
        return np.column_stack(
            [
                avg[:, 8] - avg[:, 3],
                avg[:, 8] - avg[:, 9],
                avg[:, 8] - avg[:, DIRECT].max(1),
            ]
        )

    means = conditional[1, 1].mean(-1)
    by_state = np.stack([means[:, 0], means[:, 2:].mean(1), means[:, 1]], axis=-1)
    trust = np.stack([by_state[:, [8, 3, 11]], by_state[:, [4, 3, 12]]], axis=1)
    strategy = trust.mean(-1)
    return {
        "rate": rate,
        "delta": gaps(np.ones(64, bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
        "paired": prior.paired(choices[:, 0], index, prompts),
        "trust": trust,
        "trustDelta": strategy[:, :, 2] - strategy[:, :, :2].max(-1),
    }


def verify(data, old, captures, policy, score):
    old_h, h = characters(data)
    geometry = []
    results = []
    for previous, raw in zip(old, captures, strict=True):
        for key in ("historyParts", "historyState", "axis"):
            current = "legacyAxis" if key == "axis" else key
            if not np.array_equal(previous[key], raw[current]):
                raise ValueError("Changed R7067/68 support or legacy axis")
        geometry.append(check.physical(data, raw))
        individual = check.individual(data, raw)
        results.append(
            readers(
                raw, data["calibrationIndex"], data["index"][:, 0], old_h, h, individual
            )
        )
    geometry = np.stack(geometry)
    if geometry.shape != (2, 8) or not np.isfinite(geometry).all():
        raise ValueError("Incomplete physical checks")
    choices, gate, restored, logit_error = [
        np.stack(x) for x in zip(*results, strict=True)
    ]
    if (
        not np.array_equal(policy["choice"], choices)
        or not np.array_equal(policy["gate"], gate)
        or not np.array_equal(policy["passed"], restored)
    ):
        raise ValueError("Incorrect reader, case gate or restoration")
    want = expected(choices, data["index"], data["prompt"])
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect rates, comparisons, paired outcomes or trust")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "geometryError": geometry,
        "logitError": logit_error,
        "restored": restored,
        "checked": np.asarray(want["rate"].size),
        "pairs": np.asarray(32 * want["paired"].size),
        "decisions": np.asarray(choices.size),
        "gates": np.asarray(gate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[7072])
    old = [
        io.load(earlier.file(n, name), PINS[n])
        for n, name in enumerate(src.MODELS, 7067)
    ]
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7073)
    ]
    policy = io.load(src.file(7075, "policy"), PINS[7075])
    score = io.load(src.file(7076, "score"), PINS[7076])
    return {
        "run": 7077,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7067, 7068, 7072, 7073, 7074, 7075, 7076)],
        "layout": "Recompute group-excluded slopes and fits, votes, case gates, paired success, rates and trust. Geometry errors cover legacy axis, new axis, then calibration and test pairs for scores, write norms and projections. Projection errors use the larger discrepancy across both references. Logit errors cover first restoration, fifth-group inversion, second and final restorations, then ordinary questions. Max error covers score comparisons.",
    }, verify(data, old, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
