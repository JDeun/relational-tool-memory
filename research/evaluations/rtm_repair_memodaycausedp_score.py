"""R9642. Test whether better global identification improves actual answers."""

import numpy as np
import rtm_repair_memodaycausedp_data as m
import rtm_repair_memodaycausesplit_data as split
import rtm_repair_memodaycausewrite_data as orig
from rtm_repair_memodaycausedp_policy import READERS
from rtm_repair_memodaytwinnative_score import contrasts


def count(scores, policy, truth, labels):
    n = len(truth)
    if any(
        v.shape != (2, n, 2, 2, 4, 32) or v.max() > 2 or v.dtype != np.uint8
        for v in policy.values()
    ):
        raise ValueError("Invalid paired direction or cause")
    tick = policy["ticks"][..., 1, :]
    bank = policy["cause"][..., 1, :]
    correct = bank[..., 0] == np.arange(2)
    conf = (correct + 0.5 * (bank[..., 0] == 2)).mean((1, 3))
    trust = ((tick == truth[:, None] + 1) + 0.5 * (tick == 1)).sum(-1).mean((1, 3))
    side = (truth[:, None] < 0).astype(int)
    ctx = np.arange(32) % 16
    out = np.empty((2, 2, 2, 2, 3, n, 16))
    for study, model, reader in np.ndindex(2, 2, 3):
        hit = ((scores[study, model, READERS[reader], ..., None] > 0) == labels).sum(
            -2, dtype=np.int8
        )
        realized = hit[bank, tick, ctx, side]
        subtotal = realized.reshape(2, n, 2, 2, 2, 16).sum(-2).mean(-2)
        out[study, model, :, :, reader] = subtotal.transpose(2, 0, 1, 3)
    restored = np.asarray(
        all(np.array_equal(v[..., :2, :], v[..., 2:, :]) for v in policy.values())
    )
    return {
        "context": out,
        "mean": out.sum(-1).mean(-1),
        "restored": restored,
        "explanation": conf,
        "sourceHits": trust,
    }


def evaluate(data, ns):
    ctx = data["context"]
    gap = ctx[:, :, :, 1] - ctx[:, :, :, 0]
    diff = np.concatenate(
        (
            np.zeros_like(gap[..., :1, :, :]),
            -gap,
            ctx[:, :, :, 1, 1:] - ctx[:, :, :, 1, :1],
        ),
        axis=-3,
    )
    gain, ci = contrasts(diff)
    gain, ci = gain[..., 1:], ci[..., 1:, :]
    valid = data["restored"] & (ci[:, :, 0, :, 0] > 0) & (gain[:, :, 1] >= -1)
    time = ns[:, :, :, 1].transpose(3, 1, 4, 0, 2)
    return {
        "gain": gain,
        "ci": ci,
        "better": valid[:, :, :3] & (gain[:, :, 0, :3] >= 1),
        "direct": (valid[:, :, 3:] & (gain[:, :, 0, 3:] >= 8)).all(-1),
        "medianNs": np.median(time, axis=(-1, -2)),
        "p95Ns": np.quantile(time, 0.95, axis=(-1, -2)),
    }


def report():
    bank = m.read(9640)
    labels = orig.focus.labels(orig.read(9617)["index"]).reshape(16, 16, 2)
    scores = np.stack([orig.read(9624)["scores"], split.read(9631)["scores"]])
    data = count(scores, m.read(9641), bank["truth"], labels)
    return {
        "run": 9642,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9617, 9624, 9631, 9640, 9641)],
        "seed": 946101,
        "arms": READERS,
        "layout": "Full/split, model, error regime, plan (direction then explanation), reader. Gains new minus previous by reader then new internal minus new X and Z. Explanation and source hits by plan/regime, half credit for ties. Timings by plan/regime/clock.",
    }, data | evaluate(data, bank["ns"])


if __name__ == "__main__":
    m.io.save(m.file(9642, "score"), *report())
