"""R8984. Independently replay matched queries and audit equivalent routing before grading."""

import numpy as np
import rtm_repair_memodayservice_data as data
from rtm_repair_memodaymigration_policy import posterior, priors
from rtm_repair_memodaymigration_sql import Service
from rtm_repair_memodaymigration_tree import plan


def reference(obs):
    rows = []
    for i, seed in enumerate(obs["seeds"]):
        with Service(seed, 1) as db:
            h, c = db.history()
            prior, _ = priors(h, c)
            _, trees = plan(prior, "free")
            for g in range(8):
                index = 0
                a = []
                y = []
                for t in range(3):
                    k = int(trees[0, g, index])
                    reply = db.query(
                        8 * g + k, a.count(k), obs["corrupt"][8 * i + g, t]
                    )
                    a.append(k)
                    y.append(reply)
                    index = 2 * index + 1 + int(reply[1] == reply[2])
                span = slice(8 * g, 8 * g + 8)
                rows.append(
                    {
                        "actions": a,
                        "replies": y,
                        "history": h[span],
                        "changed": c[span],
                        "prior": prior[0, g],
                    }
                )
    state = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    y = state["replies"]
    state["prob"] = posterior(
        state.pop("prior"), state["actions"], y[..., 1] == y[..., 2]
    )
    return state


def check(raw, order, ref):
    eq = np.testing.assert_array_equal
    eq(raw["order"], order)
    eq(np.sort(order, axis=1), np.tile(np.arange(4), (16, 1)))
    for key in ("history", "changed", "actions", "replies"):
        eq(raw[key], np.stack([ref[key]] * 4))
    p = raw["prob"]
    if p.shape != (4, 16, 8) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid source probability")
    np.testing.assert_allclose(p[2], ref["prob"], atol=1e-12, rtol=0)
    for key in ("prob", "pred", "early", "tokens"):
        eq(raw[key][1], raw[key][3])
    for key in ("pred", "early"):
        if raw[key].shape != (4, 16, 32) or not np.isin(raw[key], [0, 1]).all():
            raise ValueError("Invalid binary report trace")
    cost = raw["resident"]
    if (
        (cost[2] != 0).any()
        or cost[0, 0] <= 0
        or not (cost[[0, 1, 3]] == cost[0, 0]).all()
        or (raw["peakExtra"] < cost).any()
    ):
        raise ValueError("Inconsistent module allocation")
    if (raw["observeMs"] + raw["routeMs"] > raw["firstMs"]).any():
        raise ValueError("Missing routing time")
    return {
        "pred": raw["pred"].astype(np.int64),
        "choice": (p > 0.5 + 1e-12).astype(np.int64),
        "resident": cost[:, 0],
    }


def report():
    obs = data.read(8980)
    ref = reference(obs)
    rows = [check(data.read(n), obs["order"], ref) for n in (8982, 8983)]
    return {
        "run": 8984,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8980, 8984)],
        "layout": "Verified histories, selected probes and replies against full-world SQL replay and analytic marginals. Matched external and attached probabilities, early exits, token counts and decisions. No scoring labels.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8984, "policy"), *report())
