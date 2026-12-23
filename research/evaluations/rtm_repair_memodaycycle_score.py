"""R8700. Quantify the cost of keeping the relation and refreshing the facts."""

import numpy as np
import rtm_repair_memodaycycle_data as data
from rtm_repair_memodaycycle_stats import GROUPS, summarize


def report():
    x, p = data.read(8695), data.read(8699)
    subject = data.prior.prior
    a, b = np.divmod(x["orders"], 4)
    target = subject.read(8686)["target"][subject.permutation()[x["notice"]], a, b]
    order = x["slot"].argsort(axis=1)
    aligned = np.take_along_axis(p["observed"], order[None, None], axis=3)
    truth = np.take_along_axis(target, order, axis=1)
    restored = (aligned[:, :, 1::4] == aligned[:, :, 3::4]).all(axis=(2, 3))
    oldDate = (aligned[:, :, 0::4] == truth[1::4]).sum((2, 3))
    oldBad = (aligned[:, :, 2::4] == truth[3::4]).sum((2, 3))
    oldText = (p["stale"] == target[4]).sum(-1)
    changes = np.stack(
        [
            (aligned[:, :, 0::4] != aligned[:, :, 1::4]).sum((2, 3)),
            (aligned[:, :, 2::4] != aligned[:, :, 3::4]).sum((2, 3)),
            (p["stale"] != p["observed"][:, :, 4]).sum(-1),
        ],
        axis=1,
    )
    metrics = []
    for i in (0, 1):
        raw = data.read(8697 + i)
        stats = summarize(raw, p["expected"][i], target)
        metrics.append({**stats, "payload": raw["payload"]})
    out = {k: np.stack([g[k] for g in metrics]) for k in metrics[0]}
    ok = (out["mismatch"][:, 0] == 0) & restored
    speed = out["correctPerSecond"]
    p95 = out["batchMs"][..., 1]
    extra = out["incrementMiB"]
    better = (
        (out["interval"][..., 1] < 1)
        & (speed[:, :, :1] > speed[:, :, 1:])
        & (p95[:, :, :1] <= p95[:, :, 1:])
        & (extra[:, :, :1] <= extra[:, :, 1:])
    )
    gate = ok.all(1) & better[:, [0, 6], 1:].all((1, 2))
    return {
        "run": 8700,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8686, 8695, 8697, 8698, 8699)],
        "groups": GROUPS,
        "arms": data.ARMS,
        "layout": "Seven pass groups. Stale comparisons on the second, recovery and replacement tasks respectively. Tensor capacity excludes raw keys. Efficiency gate uses first and last groups vs both role regressors.",
    }, {
        **out,
        "target": target,
        "restored": restored,
        "valid": ok,
        "staleChanges": changes,
        "staleHits": np.stack([oldDate, oldBad, oldText], 1),
        "efficient": gate,
    }


if __name__ == "__main__":
    data.io.save(data.file(8700, "score"), *report())
