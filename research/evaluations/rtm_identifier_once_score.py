"""R5864. Average risks, never predictions, across single-display policies."""

import numpy as np
import rtm_identifier_once as frozen
import rtm_identifier_trial as trial
from rtm_context_metrics import _sign_tail
from rtm_identifier_metrics import metrics

io = frozen.io
LOCK = "37df4b7df1ec0d1c61b698902907e5066f041e9f15aace3468653a1778826eb5"
DEST = frozen.data.file(5864, "score")


def score(p, events):
    masks = p["mask"]
    replies = events["reply"].reshape(*masks.shape[:-1], 2, 48)
    rows = []
    for i, j, k in np.ndindex(masks.shape[:3]):
        v = metrics(p["prob"][i, k], masks[i, j, k], replies[i, j, k], events["truth"])
        rows.append({key: v[key] for key in ("before", "post", "tool", "cost")})
    raw = {
        key: np.stack([r[key] for r in rows]).reshape(
            *masks.shape[:3], *rows[0][key].shape
        )
        for key in rows[0]
    }
    by_tool = raw["tool"].mean(axis=2)
    paired = by_tool[:, :, 0] - by_tool[:, :, 1]
    se = paired.std(-1, ddof=1) / np.sqrt(12)
    diff = paired.mean(-1)
    sign = np.array([[_sign_tail(v) for v in x] for x in paired])
    token_ok = (p["tokens"].sum(-1) <= p["internalTokens"][:, None]).all(-1)
    passes = (diff >= 0.005) & (diff - 2 * se > 0) & token_ok[:, None]
    return {
        **raw,
        "mean": by_tool.mean(-1),
        "meanBefore": raw["before"].mean(2),
        "paired": paired,
        "se": se,
        "diff": diff,
        "sign": sign,
        "tokenOk": token_ok,
        "passes": passes,
        "checkCount": masks.sum(-1).mean((2, 4)),
    }


def report():
    p = io.load(frozen.DEST, LOCK)
    mask = p["mask"]
    np.testing.assert_array_equal(mask[:, 1, :, :, 0], mask[:, 1, :, :, 1])
    np.testing.assert_array_equal(mask[:, 1, :, 0], mask[:, 1, :, 1])
    if not (mask[:, 1].sum(-1) == 12).all():
        raise ValueError("Unmatched budget")
    events = trial.execute(mask.reshape(-1, 2, 48))
    raw = score(p, events)
    return {
        "run": 5864,
        "registration": frozen.REG,
        "source": LOCK,
        "models": frozen.first.MODELS,
        "mean": raw["mean"].tolist(),
        "bothModels": raw["passes"].all(0).tolist(),
        "axes": "mean [model,schedule (own,common),method (RTM,single)]. paired = RTM minus single per tool. before,post,tool,cost add draw before method. checks method flattens model,schedule,draw,method.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
