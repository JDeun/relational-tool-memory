"""Attainment and impossibility bounds for one write on the frozen GDP relay grid."""

import math
from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_cone as cg
import rtm_repair_memodaydory_conecheck as ck
import rtm_repair_memodaydory_coneproof as proof
import rtm_repair_memodaydory_epochgrade as eg

DENOMINATOR = 2 * eg.PER_RESET


def limits(raw):
    """Critical multipliers are infima; at equality a strict sign can fail."""
    out = [[], [], []]
    for i, row in enumerate(raw["rows"]):
        normal = tuple(
            tuple(int(sign) * x for x in ck._exact(axis))
            for sign, axis in zip(row[[3, 1]], raw["axes"][i], strict=True)
        )
        base = ck._exact(raw["state"][i, :, 0])
        rhs = tuple(-ck._dot(g, base) for g in normal)
        late = ck._minimum(normal, rhs) / Fraction.from_float(float(raw["cap"][i])) ** 2
        col = tuple(map(ck._exact, raw["transport"][i].T))
        moved = tuple(tuple(ck._dot(g, v) for v in col) for g in normal)
        early = ck._minimum(moved, rhs) / Fraction.from_float(0.05) ** 2
        for j, val in enumerate((late, early, min(late, early))):
            out[j].append(val)
    report = []
    for j, ratios in enumerate(out):
        ratio = max(ratios)
        feasible = np.array([x <= 1 for x in ratios])
        mask = (
            raw["reachable"]
            if j == 0
            else raw["early"]
            if j == 1
            else raw["early"] | raw["reachable"]
        )
        np.testing.assert_array_equal(feasible, mask)
        if j != 2:
            normal, rhs, cap = cg.problem(raw, j == 1)
            check = np.linalg.norm(cg.project_pair(normal, rhs), axis=1) / cap
            np.testing.assert_allclose(
                check, np.sqrt(np.array(ratios, dtype=float)), atol=1e-12, rtol=1e-12
            )
        report.append(
            {
                "reachable": int(feasible.sum()),
                "unreachable": int((~feasible).sum()),
                "criticalNormMultiplier": math.sqrt(float(ratio)),
                "exactSquaredInfimum": str(ratio),
                "exampleIndex": ratios.index(ratio),
            }
        )
    return report


def successes(raw, epoch):
    # [desired relative sign, true relative sign, arm, metric]
    old, other, desired = raw["rows"][:, [0, 1, 3]].T
    weight = eg.mass(epoch["events"])
    ref = np.empty((2, 2, 4, 3), np.int64)
    for d in range(2):
        ix = desired * old == 2 * d - 1
        b_ok = raw["pred"][:, ix, 1] == other[ix]
        for t in range(2):
            a_ok = raw["pred"][:, ix, 0] == old[ix] * (2 * t - 1)
            ref[d, t] = np.stack((a_ok, b_ok, a_ok & b_ok), axis=-1).sum(1)
    sel = raw["stages"][:, :, None] == [-1, 1]
    totals = np.einsum("sed,wet->wsdt", sel, weight)
    counts = np.einsum("wsdt,dtam->wsam", totals, ref)
    np.testing.assert_array_equal(counts[:, :2], counts[:, 2:])
    benchmark = eg.tables(epoch["rows"], epoch["scores"])
    previous = np.einsum("wdt,dt->w", totals[:, 0], benchmark[:, :, 4, 2])
    return counts, previous


def grade(raw, epoch):
    counts, previous = successes(raw, epoch)
    joint = counts[:, 0, :, 2]
    validated = proof.verify(raw, epoch, joint, DENOMINATOR)
    if not np.all(previous == previous[0]) or not (joint[:, 0] >= previous).all():
        raise ValueError("Late correction did not bound the previous joint result")
    return {
        "worlds": eg.WORLD,
        "arms": cg.ARMS,
        "metrics": eg.OUTCOMES,
        "denominator": DENOMINATOR,
        "minimaxCounts": joint.min(0).tolist(),
        "minimax": (joint.min(0) / DENOMINATOR).tolist(),
        "achieved": (counts[:, 0] / DENOMINATOR).tolist(),
        "stageJointCounts": counts[:, :, :, 2].tolist(),
        "priorJoint": float(previous[0] / DENOMINATOR),
        "lateGain": float((joint[0, 0] - previous[0]) / DENOMINATOR),
        "tiesDirect": (joint[0, :3] == joint[0, 3]).tolist(),
        "extraOverMargin": int((raw["reachable"] & ~epoch["feasible"]).sum()),
        "critical": limits(raw),
        "proof": validated,
    }
