"""R5812. Does answering consistently distinguish useful from harmful evidence?"""

from itertools import combinations

import numpy as np
import rtm_failure_log_score as score

REG = "6c6703d463228bbd820543128b82d18fa47ec3b6"
SOURCE = "a8837f7034900161e928594cde52734216ddef60012f4d2e40000ed8cc248940"
DEST = score.DEST.with_name("rtm-autoresearch-5812-failure-log-abstain.json")


def agreement(s):
    return (s > 0).all(-1) | (s < 0).all(-1)


def equal_size(keep):
    rows = []
    for combo in combinations(range(keep.size), int(keep.sum())):
        row = np.zeros(keep.size, bool)
        row[list(combo)] = True
        rows.append(row.reshape(keep.shape))
    all_masks = np.stack(rows)
    match = (all_masks == keep).all(axis=(1, 2))
    if match.sum() != 1:
        raise ValueError("Consistency rule missing from reference set")
    return all_masks, int(np.flatnonzero(match)[0])


def analyze(s):
    keep = agreement(s)
    masks, index = equal_size(keep)
    p = score.sigmoid(s.mean(-1))
    tests = np.where(masks, p, 0.5)
    samples = np.concatenate([tests, p[None], np.full_like(p[None], 0.5)])
    cost = np.stack(
        [score.economics.assess(samples, flip)["risk"].mean(-1) for flip in (0.25, 0.5)]
    )
    actual = cost[:, index]
    reference = cost[:, : len(masks)]
    return (
        {
            "accepted": int(keep.sum()),
            "patterns": len(masks),
            "index": index,
            "observed": actual.tolist(),
            "blind": cost[:, -1].tolist(),
            "ungated": cost[:, -2].tolist(),
            "reference": reference.mean(-1).tolist(),
            "noWorse": (reference <= actual[:, None] + 1e-12).sum(-1).tolist()
            if len(masks) > 1
            else None,
        },
        {"masks": masks, "risk": cost, "accepted": keep, "prob": samples},
    )


def report():
    src = score.io.load(score.DEST, SOURCE)
    docs = []
    arrays = {}
    for i, name in enumerate(score.NAMES):
        meta, data = analyze(src["scores"][i, 4:])
        np.testing.assert_allclose(
            meta["ungated"],
            [src["test"][i, 0], src["independent"][i, 0]],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(meta["blind"], src["test"][i, 1], atol=1e-12, rtol=0)
        docs.append(meta)
        arrays.update({name + "_" + key: value for key, value in data.items()})
    return (
        {
            "run": 5812,
            "registration": REG,
            "source": SOURCE,
            "models": score.NAMES,
            "results": docs,
            "axes": "risk=actual flip [0.25,0.5],same-size masks followed by ungated and blind; accepted=held implementation,mode; noWorse counts matched-size subsets with loss no greater than consistent subset",
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.io.save(DEST, *report())
