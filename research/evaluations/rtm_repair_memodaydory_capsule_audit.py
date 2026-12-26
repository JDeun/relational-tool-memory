"""Post-seal synthetic teacher agreement and cost limits, reported separately."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_capsule_cost as cost
import rtm_repair_memodaydory_capsule_math as independent
import rtm_repair_memodaydory_capsule_run as run


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def parity(z, widths, order):
    if run.ARMS != cost.ARMS or not _same(z["order"], order):
        raise ValueError("Different treatment order")
    pre = z["h13"]
    expected = np.broadcast_to(widths[:, None, None], (8, 8, 52)).copy()
    expected[:, 2:, 14:] = 2
    delta = z["proposal"]
    checks = {
        "layers": _same(z["widths"], expected),
        "sameInputStates": _same(pre, np.broadcast_to(pre[:, :1], pre.shape)),
        "unmodifiedScores": _same(z["raw"][:, :7].astype(float), z["final"][:, :7]),
        "repeats": all(_same(z["final"], scores) for scores in z["scores"]),
        "deleteZero": not delta[:, [0, 2, 5]].any(),
        "reverse": np.array_equal(delta[:, 4], -delta[:, 3]),
        "sameProposal": all(_same(delta[:, j], delta[:, 3]) for j in (1, 6, 7)),
    }
    for key, a, b in (("delete", 5, 2), ("restore", 6, 3), ("direct", 7, 2)):
        fields = (
            ("h14", "h51", "raw") if key == "direct" else ("h14", "h51", "raw", "final")
        )
        checks[key] = all(_same(z[k][:, a], z[k][:, b]) for k in fields)
    return {**checks, "passed": all(checks.values())}


def fidelity(final):
    """The primary target is the intact model's decision, never a task label."""
    if (
        final.shape != (8, 8, 8)
        or final.dtype != np.float64
        or not np.isfinite(final).all()
    ):
        raise ValueError("Expected eight batches of eight arms and eight margins")
    teacher = final[:, 0]
    same = (final > 0) == (teacher[:, None, :] > 0)
    write = same[:, run.ARMS.index("write")]
    arms = {}
    for j, arm in enumerate(run.ARMS):
        correct = same[:, j]
        diff = write.astype(int) - correct.astype(int)
        per_batch = diff.sum(axis=1)
        arms[arm] = {
            "hits": int(correct.sum()),
            "both": int(correct.reshape(8, 4, 2).all(axis=2).sum()),
            "hitsByBatch": correct.sum(axis=1).tolist(),
            "writeGains": int((diff > 0).sum()),
            "writeLosses": int((diff < 0).sum()),
            "gap": int(diff.sum()),
            "omissionGaps": (diff.sum() - per_batch).tolist(),
            "meanAbsoluteMarginError": float(abs(final[:, j] - teacher).mean()),
        }
    overall = all(arms[k]["gap"] > 0 for k in ("base", "direct", "reverse"))
    robust = all(min(arms[k]["omissionGaps"]) > 0 for k in ("base", "direct"))
    return {
        "passed": overall and robust,
        "overall": overall,
        "robust": robust,
        "referencePositive": int((teacher > 0).sum()),
        "arms": arms,
    }


def report(folder, first, second):
    train = run.load(folder, first)
    evaluated = run.load(folder, second, first)
    rng = np.random.default_rng(run.SEED)
    expected_keys = {
        kind + "_" + k
        for kind in run.KINDS
        for k in (
            "h13",
            "h14",
            "h51",
            "widths",
            "before",
            "after",
            "raw",
            "proposal",
            "peak",
            "final",
            "ns",
            "order",
            "scores",
        )
    }
    if set(evaluated) != expected_keys:
        raise ValueError("Wrong capture fields")
    results = {}
    for kind in run.KINDS:
        t, z = run.group(train, kind), run.group(evaluated, kind)
        for k in ("h13", "h14", "h51", "proposal", "raw"):
            shape = (8, 8, 8) if k == "raw" else (8, 8, 8, 8)
            if z[k].shape != shape or z[k].dtype != np.dtype(kind):
                raise ValueError("Wrong capture shape or precision")
        if z["scores"].shape != (3, 8, 8, 8) or t["h"].dtype != np.dtype(kind):
            raise ValueError("Wrong treatment repeats or training precision")
        order = np.array([[rng.permutation(8) for _ in range(8)] for _ in range(3)])
        widths = np.array([16 + 4 * (seed % 4) for seed in run.TEST])
        checks = parity(z, widths, order)
        math = independent.audit(
            t,
            {
                "h": z["h13"][:, 3],
                "delta": z["proposal"][:, 3],
                "base": z["raw"][:, 2],
                "direct": z["final"][:, 7],
            },
        )
        metrics = fidelity(z["final"])
        usage = cost.summarize(z["ns"], z["peak"], z["before"], z["after"])
        changed = {
            k: int((z[k][:, 3] != z[k][:, 2]).any(axis=-1).sum())
            for k in ("h14", "h51")
        }
        results[kind] = {
            "parity": checks,
            "arithmetic": math,
            "agreement": metrics,
            "resources": usage,
            "changedRows": changed,
            "passed": all(row["passed"] for row in (checks, math, metrics, usage)),
        }
    return {
        "train": first,
        "eval": second,
        "syntheticOnly": True,
        "results": results,
        "advance": all(row["passed"] for row in results.values()),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2], sys.argv[3]),
            sort_keys=True,
            allow_nan=False,
        )
    )
