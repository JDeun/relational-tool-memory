"""R9615. Paired effects of probe order, holding the number of SQL reads fixed."""

import numpy as np
import rtm_repair_memodayprobepriority_data as m
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodaytwinnative_score import contrasts


def outcomes(ticks, old, scores, truth, labels):
    n = len(old)
    if (
        ticks.shape != (3, n, 2, 2, 4, 32)
        or truth.shape != (n, 2, 32)
        or old.shape != (n, 32)
        or not np.isin(ticks, (0, 4, 8)).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(old, (-1, 1)).all()
    ):
        raise ValueError("Invalid phase or source")
    context = np.empty((2, 2, 9, n, 16))
    side = (truth[:, None, :, None, :] < 0).astype(int)
    ctx = np.arange(32) % 16
    prior = np.broadcast_to(1 + old[:, None, None, None, :], ticks.shape[1:])
    restored = np.array_equal(ticks[..., :2, :], ticks[..., 2:, :])
    for i in range(2):
        priority, baseline = ticks[[i + 1, 0]] // 4
        for j, arm in enumerate((0, 0, 0, 3, 4, 5, 6, 7, 3)):
            route = prior if j == 2 else baseline if j in (1, 8) else priority
            hits = ((scores[i, arm, ..., None] > 0) == labels).sum(-2, dtype=np.int8)
            values = hits[route, ctx, side]
            restored = restored and np.array_equal(
                values[..., :2, :], values[..., 2:, :]
            )
            stale = values[..., 1, :].reshape(n, 2, 2, 2, 16)
            context[i, :, j] = stale.sum(3).mean(2).transpose(1, 0, 2)
    return context, np.asarray(restored)


def evaluate(context, restored, ns):
    gain, ci = contrasts(context)
    ok = (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    better = restored & ok[:, 1] & (gain[:, 0, 1] >= 1)
    direct = (ok[:, 3:8] & (gain[:, 0, 3:8] >= 8)).all(-1)
    cost = ns[:, :, :, 1].transpose(3, 1, 0, 2, 4).reshape(3, 2, -1, 2)
    return {
        "context": context,
        "restored": restored,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "better": better,
        "superior": better & direct,
        "medianNs": np.median(cost, axis=2),
        "p95Ns": np.quantile(cost, 0.95, axis=2),
    }


def report():
    data = m.read(9613)
    labels = panel.focus.labels(panel.read(9586)["index"]).reshape(16, 16, 2)
    scores = m.base.read(9599)["scores"]
    context, restored = outcomes(
        m.read(9614)["ticks"], data["old"], scores, data["truth"], labels
    )
    return {
        "run": 9615,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9586, 9599, 9613, 9614)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Fresh histories, reused scored language panel. DP plans with eight reads. Differences versus each comparator, stale phase. Duration by plan and error regime wall and CPU ns for sorting plus eight reads and posterior only.",
    }, evaluate(context, restored, data["ns"])


if __name__ == "__main__":
    m.io.save(m.file(9615, "score"), *report())
