"""R9028. Verify measured SQL replies, lookup and matched exits before scoring."""

import numpy as np
import rtm_repair_memodayrate_data as data
from rtm_repair_memodaypacked_extra import compute
from rtm_repair_memodaypriority_sql import Service


def replay(obs):
    history = []
    observed = []
    for w, seed in enumerate(obs["seeds"]):
        with Service(seed, 1) as db:
            h, y = data.query(db, obs["actions"][w], obs["errors"][w])
            history.append(h)
            observed.append(y)
    history, observed = np.stack(history), np.stack(observed)
    reference = compute(
        {"history": history, "observed": observed, "actions": obs["actions"]},
        obs["params"],
    )
    return history, observed, reference["prob"][[1, 0, 1, 0, 0]]


def validate(raw, ep, reference):
    eq = np.testing.assert_array_equal
    h, y, p = reference
    for key in ("order", "setupOrder"):
        eq(raw[key], ep[key])
    for k in range(5):
        eq(raw["history"][k], h)
        eq(raw["observed"][k], y)
        eq(raw["tokens"][k], raw["tokens"][0])
        if k:
            eq(raw["shifts"][k], raw["shifts"][1])
    np.testing.assert_allclose(raw["prob"], p, rtol=0, atol=1e-13)
    threshold = np.array([0.6, 0.7, 0.6, 0.7, 0.7])[:, None, None]
    eligible = np.maximum(p, 1 - p) >= threshold
    eq(eligible, np.broadcast_to(eligible[0], eligible.shape))
    eq(p > 0.5, np.broadcast_to(p[0] > 0.5, p.shape))
    score = raw["score"]
    mid = raw["mid"]
    if score.shape != (5, 4, 64, 4) or not np.isfinite(score).all():
        raise ValueError("Bad decision trace")
    early = eligible[..., None] & (np.abs(mid) >= 0.75)
    eq(raw["early"], early)
    eq(score[early], mid[early])
    for k in range(1, 4):
        eq(mid[k], mid[0])
    eq(score[0], score[3])
    eq(score[2], score[0] + np.where(early[0], 0, raw["shifts"][2, None, :, None]))
    eq(raw["pred"], score > 0)
    for k in range(5):
        width = 1 if k == 4 else 8
        t = raw["latency"][k].reshape(4, -1, width)
        eq(t, np.broadcast_to(t[:, :, :1], t.shape))
        if np.any(
            t[:, :, 0].sum(1) + raw["sqlMs"][k] + raw["routeMs"][k] > raw["wallMs"][k]
        ):
            raise ValueError("Inconsistent stage timing")
    return {
        "pred": raw["pred"].astype(np.int64),
        "early": early.sum((1, 2, 3)),
        "depthChanged": np.count_nonzero(early[1] != early[4]),
        "inputTokens": raw["tokens"][0].sum(),
        "paddedTokens": 8 * raw["tokens"][0].reshape(-1, 8).max(1).sum(),
        "fullEarlyBatches": early[1].reshape(-1, 8).all(1).sum(),
    }


def report():
    ref = replay(data.read(9024))
    ep = data.read(9025)
    rows = [validate(data.read(k), ep, ref) for k in (9026, 9027)]
    return {
        "run": 9028,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9024, 9028)],
        "layout": "Check all SQL results, exact posterior, depth decisions and identical erased outputs. Count padded tokens and actual early batches. Predictions frozen before grading.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(9028, "policy"), *report())
