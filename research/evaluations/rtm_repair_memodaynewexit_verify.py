"""R8954. Audit the fresh workload's resource gates and bilingual hit counts."""

import numpy as np
import rtm_repair_memodaybudgetexit_verify as budget
import rtm_repair_memodaynewexit_data as data

EXTRA = {
    "sourceHits",
    "byGroup",
    "byDomain",
    "byLanguage",
    "flips",
    "earlyRightWrong",
    "ciHits",
}


def _interval(change):
    """Resample whole bilingual questions, counting multiplicities per draw."""
    pairs = change.reshape(2, 32, 2).sum(-1)
    draws = np.random.default_rng(894807).integers(32, size=(4096, 32))
    offsets = 32 * np.arange(len(draws))[:, None]
    freq = np.bincount((draws + offsets).ravel(), minlength=draws.size)
    ordered = np.sort(pairs @ freq.reshape(draws.shape).T, axis=1)
    bounds = []
    for numer in (1, 39):
        i, frac = divmod((len(draws) - 1) * numer, 40)
        bounds.append(((40 - frac) * ordered[:, i] + frac * ordered[:, i + 1]) / 40)
    return np.stack(bounds, axis=1)


def _extra(raw, ep, lock, truth):
    for x, n in ((truth["source"], 2), (ep["choice"], 2), (ep["group"], 3)):
        if (
            x.shape != (64,)
            or x.dtype.kind not in "biu"
            or not np.isin(x, range(n)).all()
        ):
            raise ValueError("Invalid source, choice or group vector")

    right = ep["choice"] == truth["source"]
    exits = np.stack([row["early"][3].sum(-1, dtype=np.int64) for row in raw])
    correct = (lock["pred"] == truth["target"]).astype(np.int64)
    hits = correct.sum(-1)
    change = correct[:, 3] - correct[:, 1]

    def split(group, n):
        indicators = np.eye(n, dtype=np.int64)[group.astype(np.int64)]
        return hits @ indicators

    return {
        "sourceHits": np.array(np.count_nonzero(right), dtype=np.int64),
        "byGroup": split(ep["group"], 3),
        "byDomain": split(np.arange(64) // 32, 2),
        "byLanguage": split(np.arange(64) % 2, 2),
        "flips": np.stack([(change == sign).sum((1, 2)) for sign in (1, -1)], axis=1),
        "earlyRightWrong": exits @ np.stack((right, ~right), axis=1),
        "ciHits": _interval(change.sum(-1)),
    }


def verify(raw, ep, lock, truth, score):
    """Recount all score fields from locked decisions and request traces."""
    if not EXTRA.issubset(score):
        raise ValueError("Missing fresh workload diagnostics")
    base = {k: v for k, v in score.items() if k not in EXTRA}
    checked = budget.verify(raw, lock, truth, base)
    extra = _extra(raw, ep, lock, truth)
    for key, value in extra.items():
        np.testing.assert_array_equal(score[key], value, strict=True, err_msg=key)
    return checked | extra


def report():
    ep, qwen, gemma, lock, score = map(data.read, range(8949, 8954))
    checked = verify([qwen, gemma], ep, lock, data.labels(), score)
    return {
        "run": 8954,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8949, 8954)],
        "layout": (
            "Resource comparisons in R8946 order, independently recounted per model. "
            "Source and subgroup counts use the new workload. Early internal minus "
            "single internal hit intervals resample 32 bilingual questions together."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8954, "verify"), *report())
