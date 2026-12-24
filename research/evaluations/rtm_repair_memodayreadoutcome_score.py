"""R9580. Count paired effects of the read schedule and hard decisions."""

import numpy as np
import rtm_repair_memodayreadoutcome_policy as m
from rtm_repair_memodaytwinnative_score import contrasts


def totals(scores, facts, truth, ticks):
    n = len(truth)
    site = np.arange(32) % 16
    side = (truth[:, None, :, None, :] < 0).astype(int)
    restored = np.array_equal(ticks[..., :2, :], ticks[..., 2:, :])
    ctx = np.empty((2, 5, 2, 7, n, 16))
    for i, j in np.ndindex(2, 5):
        table = ((scores[i, j, ..., None] > 0) == facts).sum(-2, dtype=np.int8)
        hits = table[ticks, site, side]
        restored = restored and np.array_equal(hits[..., :2, :], hits[..., 2:, :])
        stale = hits[..., 1, :].reshape(7, n, 2, 2, 2, 16)
        ctx[i, j] = stale.sum(-2).mean(3).transpose(2, 0, 1, 3)
    np.testing.assert_array_equal(
        ctx[:, :, :, 0] + ctx[:, :, :, 1], ctx[:, :, :, 5] + ctx[:, :, :, 6]
    )
    return ctx, restored


def report():
    results = []
    for i, (source, start, key) in enumerate(
        ((m.w, 9550, "scores"), (m.b, 9570, "pred"))
    ):
        scores = source.read(start + (7 if i == 0 else 4))[key][:, m.READERS]
        labels = source.focus.labels(source.read(start)["index"]).reshape(16, 16, 2)
        results.append(
            totals(
                scores,
                labels,
                source.read(start + 1)["truth"],
                m.read(9579)["ticks"][i],
            )
        )
    context = np.stack([r[0] for r in results])
    restored = all(r[1] for r in results)
    hooks = np.stack([m.w.read(9559)["hooks"], m.b.read(9576)["hooks"]])
    # Process panels separately so the paired bootstrap is identical for both.
    gains, intervals = zip(*(contrasts(c) for c in context), strict=True)
    gain, ci = np.stack(gains), np.stack(intervals)
    passed = (
        (gain[:, :, :, 0] >= 1)
        & (ci[:, :, :, 0, :, 0] > 0)
        & (gain[:, :, :, 1] >= -1)
        & hooks[:, :, None, None]
        & restored
    )
    return {
        "run": 9580,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9550, 9551, 9557, 9559, 9570, 9571, 9574, 9576, 9579)
        ],
        "seed": 946101,
        "rules": m.RULES,
        "readers": m.READERS,
        "layout": "Panel, model, reader, shared, rule. Primary comparison on the second panel is hard DP vs fresh hard at a fixed eight observations. Hard minus hybrid gains isolate visited and unseen contributions.",
    }, {
        "context": context,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "passed": passed,
    }


if __name__ == "__main__":
    m.io.save(m.file(9580, "score"), *report())
