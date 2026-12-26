"""R8045. Grade the two generated fields on the held-out regional grid."""

import numpy as np
import rtm_repair_memoquotaact_data as p
import rtm_repair_memoquotaact_direct as direct

io, PINS, ARMS = p.io, p.PINS, p.ARMS
LOCK = "a3e18dd3d363b5241ba684803c834cfe95787bc2a15f5af1a4bc4c8a375f875c"
COMMIT = "8fdf81ede2016a30248f03618c342ffd44b34405"
DEST = p.file(8045, "score")


def _actions(a, shape):
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or not np.isin(a[..., 0], (0, 1)).all()
        or not np.isin(a[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected a lane index and quantity from 1 through 8")


def _checks(a, allowed, target):
    approved = allowed[np.arange(64)[:, None], a[..., 0], a[..., 1] - 1]
    exact = approved & (a == target[:, None]).all(-1)
    return np.stack((approved, exact), axis=-1)


def _groups(checks, weight, groups, size):
    """Condition on one axis, retaining the probability law within each group."""
    if groups.shape != (64,) or not np.isin(groups, np.arange(size)).all():
        raise ValueError("Invalid evaluation groups")
    means = []
    for i in range(size):
        mass = weight * (groups == i)
        if not mass.any():
            raise ValueError("Empty evaluation group")
        means.append(np.average(checks, axis=-3, weights=mass))
    return np.stack(means, axis=-3)


def _gates(accuracy, paired, vs_table, restored):
    def ahead(names, margin):
        return (paired[:, [ARMS.index(name) for name in names]] >= margin - 1e-12).all(
            1
        )

    mechanism = (
        (accuracy >= 0.80 - 1e-12)
        & ahead(("off", "text"), 0.10)
        & ahead(("noPast", "noProbe"), 0.05)
        & restored
    )
    both = mechanism & ahead(("noJoint", "noIndividuals"), 0.02)
    internal = both & ahead(("external",), 0.02) & (vs_table[:, 0] >= 0.02 - 1e-12)
    return {"pass": mechanism, "both": both, "internal": internal}


def score(d, y):
    south = d["site"] == "south"
    if south.shape != (128,) or south.sum() != 64:
        raise ValueError("Expected 64 held-out cases")
    allowed, target, weight = (d[k][south] for k in ("allowed", "target", "weight"))
    if (
        allowed.shape != (64, 2, 8)
        or allowed.dtype.kind != "b"
        or weight.shape != (64,)
        or weight.dtype.kind not in "fiu"
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or not np.isclose(weight.sum(), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid permissions or held-out weights")
    _actions(target, (64, 2))
    if not allowed[np.arange(64), target[:, 0], target[:, 1] - 1].all():
        raise ValueError("A target was refused by the policy")
    pred, lookup = y["pred"], y["direct"]
    _actions(pred, (2, 64, len(ARMS), 2))
    _actions(lookup, (64, 5, 2))
    checks = _checks(pred, allowed, target)
    baseline = _checks(lookup, allowed, target)
    summary = np.average(checks, axis=1, weights=weight)
    table = np.average(baseline, axis=0, weights=weight)
    slot = checks[:, :, :1, 1].astype(float)
    paired = np.average(slot - checks[..., 1], axis=1, weights=weight)
    vs_table = np.average(slot - baseline[..., 1], axis=1, weights=weight)
    restored = (pred[:, :, 0] == pred[:, :, ARMS.index("restore")]).all((1, 2))
    result = {
        "checks": checks,
        "summary": summary,
        "table": table,
        "paired": paired,
        "vsTable": vs_table,
        "restored": restored,
        **_gates(summary[:, 0, 1], paired, vs_table, restored),
    }
    for field, size in (("reliability", 2), ("mode", 4)):
        groups = d[field][south]
        result["by" + field.capitalize()] = _groups(checks, weight, groups, size)
        result["tableBy" + field.capitalize()] = _groups(baseline, weight, groups, size)
    # The south-fitted oracle is diagnostic and cannot affect any decision.
    result["ceiling"] = direct.ceiling(d)
    return result


def report():
    if PINS[8044] != LOCK:
        raise ValueError("Predictions changed")
    d = io.load(p.DEST, PINS[8041])
    y = io.load(p.file(8044, "policy"), LOCK)
    return {
        "run": 8045,
        "registration": p.REG,
        "sources": [PINS[8041], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": ARMS,
        "layout": "South only. Checks by model, case, arm and approval/exact. Summary and table use south weights. Paired and vsTable subtract each alternative's exact decision from slot within each case. Group means condition on reliability or mode. Pass, both and internal are cumulative per model. Ceiling is diagnostic only.",
    }, score(d, y)


if __name__ == "__main__":
    io.save(DEST, *report())
