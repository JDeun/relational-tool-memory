"""Paired-source answer changes and corrections on verified bilingual panels."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_sentinelscore import endpoints
from rtm_repair_memodaydory_swapcheck import check

REG = "8e616b2c972ec90e13b4a5fafd43d9a481d30831"


def evaluate(scores, yes, layout):
    if (
        scores.ndim != 4
        or scores.shape[1:] != (8, 4, 2)
        or not np.isfinite(scores).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
    ):
        raise ValueError("Expected 32 text pairs with complete predictions")
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    order = np.argsort(layout.ravel())
    target = yes.reshape(32, 2)[order].reshape(8, 2, 2, 2)
    np.testing.assert_array_equal(target[:, :, 0], target[:, :, 1])
    flip = target[..., 0] != target[..., 1]
    np.testing.assert_array_equal(flip.sum(1), 1)
    # Axes: model, situation, question, language, source.
    out = scores.reshape(len(scores), 32, 2)[:, order].reshape(-1, 8, 2, 2, 2)
    pred = out > 0
    good = pred == target
    count = good.sum(-1)
    changed = pred[..., 0] != pred[..., 1]

    def parts(a):
        return np.column_stack([a[:, m].sum(1) for m in (flip, ~flip)]).tolist()

    complete = good.all((2, 4))
    summary = {
        "hits": good.sum((1, 2, 3, 4)).tolist(),
        "both": parts(count == 2),
        "one": parts(count == 1),
        "wrong": parts(count == 0),
        "changed": parts(changed),
        "translated": (pred[:, :, :, 0] == pred[:, :, :, 1]).sum((1, 2, 3)).tolist(),
        "pattern": (changed == flip).all(2).sum((1, 2)).tolist(),
        "complete": complete.sum(1).tolist(),
        "full": complete.all(2).sum(1).tolist(),
    }
    if not check(scores, yes, layout, summary):
        raise ValueError("Pair accounting mismatch")
    strong = abs(out[0]) >= 2
    for key, mask in (("strong", strong), ("weak", ~strong)):
        correct = good[:, mask].sum(1)
        gained = (good & ~good[0])[:, mask].sum(1)
        lost = (~good & good[0])[:, mask].sum(1)
        np.testing.assert_array_equal(correct, correct[0] + gained - lost)
        summary[key] = {
            "size": int(mask.sum()),
            "hits": correct.tolist(),
            "rescued": gained.tolist(),
            "harmed": lost.tolist(),
        }
    np.testing.assert_array_equal(
        np.add(summary["strong"]["hits"], summary["weak"]["hits"]), summary["hits"]
    )
    return summary


def report(folder, digest):
    names, scores, yes, types = endpoints(folder, digest)
    if len(names) == 9:
        from rtm_repair_memodaydory_focuspanel import design

        layout = design()[1]
    elif len(names) == 13:
        from rtm_repair_memodaydory_twostate_prepare import design

        layout = design()[1]
    elif len(names) == 17:
        from rtm_repair_memodaydory_boundwrite_prepare import TEST
        from rtm_repair_memodaydory_mistake_prepare import design

        layout = design(TEST)[1]
    elif len(names) == 14:
        from rtm_repair_memodaydory_mistake_prepare import TEST, design

        layout = design(TEST)[1]
    else:
        raise ValueError("Study has a different question assignment")
    result = evaluate(scores, yes, layout)
    np.testing.assert_array_equal(2 * np.array(result["both"]) + result["one"], types)
    return {
        "registration": REG,
        "source": digest,
        "arms": list(names),
        "priorPanel": len(names) == 9,
        "verified": True,
        "layout": "both/one/wrong/changed: conflict, invariant pairs out of 16 each. pattern /16; complete EN/KO /8 each; full /8; translated /32. strong: |base margin| >= 2.",
        **result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
