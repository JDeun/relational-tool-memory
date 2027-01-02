"""Count logical row-layer traversals, never elapsed time, FLOPs, or memory.

Run only after the primary pass and the separate action-selection audit.
The faster joint control is hypothetical and assumes invariant inactive reads.
"""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_field_cost import ARMS

REGISTRATION = "eec0b9c359e516f183d16e59cf383e55c04ed875"


def compare(plan, amplitude, pending, oracle):
    """Verify the hypotheses before using the row-layer inequality."""
    _, source, exit_at = plan
    if (
        not 0 <= source < exit_at < 51
        or amplitude.shape != (len(ARMS), 8, 8)
        or pending.shape != amplitude.shape
        or not np.isfinite(amplitude).all()
        or pending.dtype != np.bool_
    ):
        raise ValueError("Unexpected plan or masks")
    masks = amplitude != 0
    active = masks[ARMS.index("write")]
    base, joint = pending[ARMS.index("base")], pending[ARMS.index("joint")]
    fixed = base & ~active
    result = {
        "plan": list(plan),
        "parityPassed": oracle["parityPassed"],
        "maskDisagreements": int((masks != active).sum()),
        "jointDisagreements": int((joint != fixed).sum()),
        "activeByBatch": active.sum(axis=1).tolist(),
        "jointPendingByBatch": joint.sum(axis=1).tolist(),
        "inactivePendingChanges": {
            arm: int(((pending[ARMS.index(arm)] != base) & ~active).sum())
            for arm in ("write", "reverse")
        },
    }
    if (
        not result["parityPassed"]
        or result["maskDisagreements"]
        or result["jointDisagreements"]
    ):
        return {**result, "bound": None}

    # Every row compound available to the oracle is frozen outside active.
    options = np.where(active, pending[:3], base)
    if (joint & ~options).any():
        raise ValueError("Oracle can exit a fixed joint-pending row")
    a, j = int(active.sum()), int(joint.sum())
    menus = oracle["menus"]
    if not menus or any(
        m["minimumPending"] < j or m["possibleWithFewerPending"] for m in menus.values()
    ):
        raise ValueError("Inconsistent action bound")
    gap, remaining = exit_at - source, 51 - exit_at
    # An unchanged earlier joint classifier drops all a eligible rows at source.
    # Compare this hypothetical cost to a candidate which waits until exit_at.
    required = gap * a // remaining + 1
    exact = pending[ARMS.index("write")]
    candidate_cost = gap * active.size + remaining * int(exact.sum())
    late_joint_cost = gap * active.size + remaining * j
    early_joint_cost = late_joint_cost - gap * a
    result["bound"] = {
        "active": a,
        "jointPending": j,
        "oracleMinimumPendingByMenu": {
            k: m["minimumPending"] for k, m in menus.items()
        },
        "actualWriteContainsJoint": not (joint & ~exact).any(),
        "observedWriteRowLayers": candidate_cost,
        "observedJointRowLayers": late_joint_cost,
        "hypotheticalEarlyJointRowLayers": early_joint_cost,
        "writeMinusEarlyJoint": candidate_cost - early_joint_cost,
        "requiredPendingReductionAtZeroEarlyExits": required,
        "enoughJointPendingEvenIfAllRemoved": j >= required,
    }
    return result


def report(folder, seal):
    oracle = json.loads((folder / "oracle.json").read_text())
    if oracle.get("seal") != seal:
        raise ValueError("Require the sealed action audit")
    from rtm_repair_memodaydory_field_score import load, run
    from rtm_repair_memodaydory_oracle_audit import report as audit

    if audit(folder, seal) != oracle or tuple(run.ARMS) != ARMS:
        raise ValueError("Changed action audit or arm order")
    z = load(folder, seal)
    return {
        "registration": REGISTRATION,
        "seal": seal,
        "trainingOnly": True,
        "unit": "logical row-layer visits after source",
        "plans": {
            str(plan[1]): compare(
                plan, z["amplitude"][i], z["pending"][i], oracle["plans"][str(plan[1])]
            )
            for i, plan in enumerate(run.PLANS)
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
