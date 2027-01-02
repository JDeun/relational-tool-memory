"""Compare the always-paired internal reader with all nine paired direct readers."""

import numpy as np
import rtm_repair_memodayrank_grade as rank
import rtm_repair_memodayselect_policy as select

SEED = 859803
METRICS = rank.METRICS
ARMS = (
    "internal",
    "linearH",
    "mlp",
    "ridgeH01",
    "ridgeH1",
    "ridgeF01",
    "ridgeF1",
    "frozen",
    "linearF",
    "matched",
)
# The grading routines use 3..10 and 19 for the nine direct paths, and
# contrast index 2 for their maximum after pooling the three initializations.
_COLUMNS = (0, *range(3, 11), 19)
_DUAL = (3, 4, 7, 8, 9, 10, 6, 2, 1)


def _inputs(frozen, pairs, perm):
    pred, pairs, perm = rank._inputs(frozen["prediction"], pairs, perm)
    dual = np.asarray(frozen["dual"])
    if (
        dual.shape != (2, 3, 11, 256)
        or dual.dtype.kind != "f"
        or not np.isfinite(dual).all()
    ):
        raise ValueError("Expected eleven finite two-view scores per notice")
    return pred, dual, pairs, perm


def _summarize(panel, pred, pairs, perm, evaluator):
    if not np.array_equal(panel[:, :, 10], pred[:, :, 17]):
        raise ValueError("Two-view linearF does not reproduce frozen arm 17")
    report = evaluator(panel, pairs, perm, seed=SEED)
    rate = report["rate"][..., _COLUMNS]
    return {
        "target": report["target"],
        "rate": rate,
        "bestDirect": 1 + np.argmax(rate[..., 1:], axis=-1),
        "delta": report["delta"][..., 2],
        "interval": report["interval"][..., 2, :],
        "passed": report["passed"][..., 2],
    }


def grade(frozen, pairs, perm):
    """Use the native written day from arm 16 and copy each direct selection."""
    pred, dual, pairs, perm = _inputs(frozen, pairs, perm)
    panel = np.zeros_like(pred)
    panel[:, :, 0] = pred[:, :, 16]
    panel[:, :, _COLUMNS[1:]] = np.where(
        dual[:, :, _DUAL, :, None] >= 0, pairs[:, 0], pairs[:, 1]
    )
    return _summarize(panel, pred, pairs, perm, rank.grade)


def recount(frozen, pairs, perm):
    """Rebuild the direct panel from the original reader mapping, then recount."""
    pred, dual, pairs, perm = _inputs(frozen, pairs, perm)
    panel = np.zeros_like(pred)
    panel[:, :, 0] = pred[:, :, 16]
    for arm in select.DIRECT:
        column = (dual[:, :, select.SOURCE[arm]] < 0).astype(np.int64)
        panel[:, :, arm] = pairs.T[column]
    return _summarize(panel, pred, pairs, perm, rank.recount)
