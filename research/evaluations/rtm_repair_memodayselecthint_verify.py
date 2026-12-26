"""R8963. Recount optimistic routing bounds and the minimum activation budget."""

import numpy as np
import rtm_repair_memodaypairedhint_data as prior
import rtm_repair_memodayselecthint_data as data


def _budgets(errors):
    """Best hit count at each exact budget, choosing once per four requests."""
    best = [0]
    for on, off in zip(errors[3], errors[4], strict=True):
        use = 4 - np.count_nonzero(on)
        skip = 4 - np.count_nonzero(off)
        # Two transitions per reachable budget. No gain ranking is needed.
        enabled = [-1] + [x + use for x in best]
        disabled = [x + skip for x in best] + [-1]
        best = list(map(max, enabled, disabled))
    return best


def _replay(row, errors):
    wall = row["wallMs"]
    if (
        wall.shape != (7, 64, 4)
        or wall.dtype.kind not in "iuf"
        or not np.isfinite(wall).all()
        or np.any(wall <= 0)
    ):
        raise ValueError("Expected finite positive durations for all paths")

    flat = errors.reshape(7, 256)
    ceiling = np.empty((2, 3), dtype=np.int64)
    for j, width in enumerate((8, 4, 1)):
        # Pay the smallest error count across paths, separately for each unit.
        internal = extended = 256
        for i in range(0, 256, width):
            miss = np.count_nonzero(flat[:, i : i + width], axis=1)
            loss = min(miss[3], miss[4])
            internal -= loss
            extended -= min(loss, miss[6])
        ceiling[:, j] = internal, extended
    both_wrong = np.count_nonzero(errors[3] & errors[4])
    np.testing.assert_equal(ceiling[0, 2], 256 - both_wrong)

    direct_misses = min(np.count_nonzero(errors[a]) for a in (0, 1, 2, 6))
    goal = 256 - direct_misses + 6
    budgets = _budgets(errors)
    np.testing.assert_equal(max(budgets), ceiling[0, 1])
    required = next((k for k, hits in enumerate(budgets) if hits >= goal), -1)

    quickest = np.where(wall[3] < wall[4], wall[3], wall[4]).sum(dtype=np.float64)
    max_rate = 1000 * ceiling[0, 2] / quickest
    early_rate = (
        1000 * (256 - np.count_nonzero(errors[6])) / wall[6].sum(dtype=np.float64)
    )
    return {
        "ceiling": ceiling,
        "targetHits": goal,
        "minPolicies": required,
        "bothWrong": both_wrong,
        "fastestMs": quickest,
        "maxGoodput": max_rate,
        "earlyGoodput": early_rate,
        "feasible": ceiling[0, 2] >= goal and max_rate > early_rate,
    }


def verify(raw, lock, truth, score):
    if len(raw) != 2:
        raise ValueError("Both models required")
    pred, target = lock["pred"], truth["target"]
    for x, shape in ((pred, (2, 7, 64, 4)), (target, (64, 4))):
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or not np.isin(x, (0, 1)).all()
        ):
            raise ValueError("Expected binary predictions and targets")
    rows = [_replay(r, p != target) for r, p in zip(raw, pred, strict=True)]
    checked = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    if score.keys() != checked.keys():
        raise ValueError("Missing or unknown upper-bound field")
    for key, value in checked.items():
        np.testing.assert_equal(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    qwen, gemma, lock = map(prior.read, (8957, 8958, 8959))
    checked = verify([qwen, gemma], lock, prior.labels(), data.read(8962))
    return {
        "run": 8963,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8948, 8955, 8957, 8958, 8959, 8962)],
        "layout": (
            "Independent error counts per bilingual question, policy and request. "
            "Dynamic programming checks every exact policy activation budget. "
            "Feasibility uses separate, optimistic accuracy and time bounds with "
            "free setup and selection. It is a necessary condition only."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "feasible": checked["feasible"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8963, "verify"), *report())
