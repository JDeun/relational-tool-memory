"""R6541. Localize delayed recovery, source suppression and decision changes."""

import numpy as np
import rtm_repair_drift_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6541, "phase")
HEADS = (0, 1, score.ROUTE)
METRICS = (
    "negativeRisky",
    "zeroRisky",
    "negativeSafe",
    "errorMAE",
    "boughtRisky",
    "foundPerRequest",
)


def segments(x):
    # One 48-request pass contains every ticket exactly once.
    return x.reshape(*x.shape[:-1], 15, 48).mean(-1)


def report():
    y = io.load(score.DEST, PINS[6540])
    z = io.load(score.stream.DEST, PINS[6535])
    u = io.load(policy.trust.DEST, PINS[6536])
    v = io.load(score.stream.mass.previous.score.channel.DEST, PINS[6412])
    choices = np.take(io.load(policy.DEST, PINS[6539])["choice"], HEADS, axis=3)
    value = 0.61375 + 0.21375 * choices * y["edge"]
    phase = segments(value).mean(-2)
    np.testing.assert_allclose(
        phase.mean(-1), np.take(y["rate"], HEADS, axis=3), rtol=0, atol=1e-12
    )
    risk = (np.arange(16)[:, None] + np.arange(720) // 240) % 2
    risk = np.broadcast_to(risk, (4, 16, 720)).copy()
    risk[3] = (np.arange(16)[:, None] + np.arange(720) // 48) % 2
    marked = risk[:, None, :, :, None] == np.arange(2)
    metrics = []
    for prefix in ("", "random_"):
        p = u[prefix + "prior"]
        bad = np.where(marked, p, 0.0).sum(-1)
        safe = np.where(~marked, p, 0.0).sum(-1)
        mae = abs(p - z["rates"][:, None]).mean(-1)
        chosen = u[prefix + "selected"]
        hit = u[prefix + "reply"] == 1
        purchased = chosen == risk[:, None]
        metrics.append(
            np.stack(
                [
                    segments(t).mean(-2)
                    for t in (bad > 0.5, bad == 0.5, safe > 0.5, mae, purchased, hit)
                ],
                -1,
            )
        )
    xy = v["part"][z["observed"]].sum(-1)
    same = xy[..., 0] * xy[..., 1] < 0
    fraction = same.mean((-2, -1))
    split = np.stack(
        [(value * m).sum((-2, -1)) / m.sum((-2, -1)) for m in (~same, same)], -1
    )
    np.testing.assert_allclose(
        split[..., 0] * (1 - fraction) + split[..., 1] * fraction,
        phase.mean(-1),
        rtol=0,
        atol=1e-12,
    )
    return {
        "run": 6541,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6535, 6536, 6539, 6540)],
        "heads": HEADS,
        "metrics": METRICS,
        "layout": "Phase as rate for three readers with 15 passes of 48 tickets. Metrics by model, inspection type, scenario, group, pass, statistic. The risky index is nominal only in the stable condition. Split by conflict and agreement of the observed pre-inspection signs.",
    }, {
        "phase": phase,
        "metrics": np.stack(metrics, 1),
        "split": split,
        "agreement": fraction,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
