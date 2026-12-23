"""R8561. Maximum attainable scores if fixed source decisions cannot change."""

import numpy as np
import rtm_repair_memodayceiling_policy as data


def panel(pred, pairs, order, fixed):
    if (
        pred.shape != (2, 4, 256, len(pairs))
        or fixed.shape != (2, 256)
        or fixed.dtype.kind != "b"
    ):
        raise ValueError("Invalid fixed-source evaluation shape")
    np.testing.assert_array_equal(np.sort(order), np.arange(256))
    if (
        pairs.shape != (len(pairs), 2)
        or not len(pairs)
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError("Days must disagree")
    targets = pairs.T[(order % 2) ^ (order // 2 % 2)]
    hit = pred == targets
    if ((hit[:, 0].any(-1) != hit[:, 0].all(-1)) & fixed).any():
        raise ValueError("A fixed choice changed correctness")
    perfect = hit[:, 0] | ~fixed[:, :, None]
    cases = np.concatenate((hit, perfect[:, None]), axis=1)
    same = cases[:, :, order.argsort()].reshape(2, 5, 32, 2, 2, 2, len(pairs))
    joint = same.all(axis=4)
    hits = np.stack((cases.sum((2, 3)), joint.sum((2, 3, 4, 5))), axis=1)
    denom = np.array([256, 128]) * len(pairs)
    errors = denom[0] - hits[:, 0, 0]
    wrong = (~perfect[:, :, 0]).sum(-1)
    unavoidable = wrong * len(pairs)
    fixed_share = unavoidable / np.maximum(1, errors)
    accuracy = hits / denom[:, None]
    gap = accuracy[:, :, 4] - accuracy[:, :, 3]
    required = np.maximum(0, hits[:, :, 3] + (denom + 49) // 50 - hits[:, :, 4])
    return {
        "hits": hits,
        "accuracy": accuracy,
        "errors": errors,
        "fixedWrong": wrong,
        "fixedErrors": unavoidable,
        "share": fixed_share,
        "maxGain": gap,
        "required": required,
        "refuted": required > 0,
    }


def report():
    frozen = data.read(8560)
    order = np.random.default_rng(data.base.SHUFFLE).permutation(256)
    summaries = [
        panel(frozen[k + "Pred"], frozen[k], order, frozen["fixed"])
        for k in data.PANELS
    ]
    out = {key: np.stack([s[key] for s in summaries]) for key in summaries[0]}
    out["fixedCount"] = frozen["fixed"].sum(1)
    clean = frozen["freshPred"]
    out["changed"] = (clean != frozen["wrongPred"]).sum((2, 3))
    out["restoreError"] = (clean != frozen["restoredPred"]).sum((2, 3))
    out["allAbove80"] = np.all(out["share"] >= 0.8, axis=0)
    out["jointImpossible"] = out["refuted"].any(axis=(1, 2))
    return {
        "run": 8561,
        "registration": data.REG,
        "sources": [data.PINS[8553], data.PINS[8560]],
        "panels": data.PANELS,
        "models": data.MODELS,
        "arms": data.ARMS + ("upperBound",),
        "layout": "Panel, model, all then both, arm. Upper bound fills every nonfixed policy perfectly and leaves all unanimous answers intact. Required counts the additional correct rows or pairs needed above that ceiling for a two-point lead over direct. Zero means the bound alone is inconclusive.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8561, "score"), *report())
