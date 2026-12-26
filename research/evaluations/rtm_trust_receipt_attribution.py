"""R1488. Retrospective two-factor decomposition with fixed observations and no new calls."""

import json

import numpy as np
import rtm_trust_receipt_trial as trial
import torch

limit = trial.extra.learner.limit
ref = trial.root / "rtm-autoresearch-1468-trial.json"


def split(cost, off, act):
    n, h, k = cost.shape
    assert k == 2 and off.shape == act.shape == (n, 2)
    assert np.isfinite(cost).all() and cost.min() >= 0 and cost.max() <= 1
    i = np.arange(n)
    u, a = off.T
    v, b = act.T
    for m in (u, v, a, b):
        assert m.min() >= 0
    assert max(u.max(), v.max()) < h and max(a.max(), b.max()) < 2
    old, new = cost[i, u, a], cost[i, v, b]
    x, y = cost[i, v, a], cost[i, u, b]
    time = (old - x + y - new) * 0.5
    record = (old - y + x - new) * 0.5
    total = old - new
    np.testing.assert_allclose(time + record, total, atol=1e-14, rtol=0)
    assert (abs(time[u == v]) < 1e-14).all() and (abs(record[a == b]) < 1e-14).all()
    upper = old - cost.min((1, 2))
    best_time = old - cost[i, :, a].min(1)
    best_record = old - cost[i, u, :].min(1)
    assert (upper >= np.maximum(best_time, best_record)).all()
    assert (upper >= total).all()
    summary = {
        "earlier": int((v < u).sum()),
        "later": int((v > u).sum()),
        "swapped": int((a != b).sum()),
        "both": int(((a != b) & (u != v)).sum()),
        "changed": int(((a != b) | (u != v)).sum()),
        "better": int((total > 1e-12).sum()),
        "worse": int((total < -1e-12).sum()),
    }
    assert summary["better"] + summary["worse"] <= summary["changed"]
    return summary, {
        "time": time,
        "record": record,
        "total": total,
        "timeLimit": best_time,
        "recordLimit": best_record,
        "jointLimit": upper,
        "recordMinusTimeLimit": best_record - best_time,
    }


def report():
    d = json.loads(ref.read_bytes())
    obs, states, pred, acts, flags, _, key = trial.load()
    assert d["commitment"] == key and len(obs) == 16
    labels = []
    for item, state in zip(obs, states, strict=True):
        v = item["version"]
        file = trial.target(v)
        assert trial.sha(file) == d["targets"][str(v)]
        arc = trial.b.fresh.read(file)
        assert arc["publication"] == d["publication"]
        labels.append(trial.decode(item, state, arc, key)[0])
    y = np.concatenate(labels)
    cost = limit.table(
        y, pred["none"], trial.data.flatten(states)["conditional"], flags
    )
    for k, m in acts.items():
        np.testing.assert_allclose(
            cost[np.arange(len(y)), m[:, 0], m[:, 1]],
            np.mean((pred[k] - y) ** 2, 1),
            atol=1e-12,
            rtol=0,
        )
    draws = trial.trial.grade.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        sl = slice(start, start + 128)
        out = {}
        for method, k in (
            ("original", trial.plan.PRIMARY),
            ("horizon", trial.extra.PRIMARY),
        ):
            r = d["panels"][name][method]
            counts, parts = split(cost[sl], acts["off"][sl], acts[k][sl])
            assert counts["changed"] == r["decisions"]["off"]["different"]
            comp = {
                a: trial.trial.grade.compare(
                    np.broadcast_to(vec.reshape(8, 16, 1), (8, 16, 64)), draws
                )
                for a, vec in parts.items()
            }
            for x in ("gain", "bounds", "families", "byCohort"):
                np.testing.assert_allclose(
                    comp["total"][x], r["vs"]["off"][x], atol=1e-12, rtol=0
                )
            out[method] = {"counts": counts, "contribution": comp}
        panels[name] = out
    return {
        "run": 1488,
        "newTargets": 0,
        "commitment": key,
        "reference": trial.sha(ref),
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
