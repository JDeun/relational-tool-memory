"""R8433. Independent world, query, live reader and family checks."""

import numpy as np
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwocross_data as data
from rtm_repair_memotwocross_recount import recount
from rtm_repair_memotwofetch_recount import _questions, _worlds


def check_queries(truth, log, policy):
    route = data.routing()
    np.testing.assert_array_equal(log["route"], route)
    np.testing.assert_array_equal(log["context"], truth["context"])
    np.testing.assert_array_equal(log["item"], truth["sku"])
    np.testing.assert_array_equal(log["korean"], truth["language"] == 1)
    m, r, c = np.where(route >= 0)
    account = 2 * truth["context"][r].astype(np.int64) + route[m, r, c]
    sku = truth["sku"][r]
    expected = np.full(route.shape, -1, dtype=np.int64)
    expected[m, r, c] = account
    for w in range(4):
        a, h, _, days = _worlds(842801 + w, 842811 + w)
        probes, replies, best = _questions(a, h, days)
        np.testing.assert_array_equal(log["access"][:, w], expected)
        np.testing.assert_array_equal(policy["access"][:, w], expected)
        records = np.stack(
            (
                np.broadcast_to(np.arange(len(a))[:, None], probes.shape),
                probes,
                replies,
            ),
            axis=-1,
        )
        for name, source in (
            ("logs", records),
            ("a", a),
            ("h", h),
            ("probes", probes),
            ("receipts", replies),
            ("best", best),
        ):
            full = log[name][:, w]
            if (full[expected < 0] != -1).any():
                raise ValueError("Records on a blocked route")
            np.testing.assert_array_equal(full[m, r, c], source[account])
        np.testing.assert_array_equal(
            policy["choice"][m, w, r, c, 5], best[account, sku - 4]
        )
        np.testing.assert_array_equal(policy["choice"][m, w, r, c, 6], h[account, sku])


def check_model(log, policy, raw, m):
    cube = policy["access"][m]
    opened = cube >= 0
    w, r, _ = np.where(opened)
    ids = raw["index"]
    if ids.shape != cube.shape or (ids[~opened] != -1).any():
        raise ValueError("Unrequested intervention")
    idx = ids[opened]
    keys = raw["keys"]
    np.testing.assert_array_equal(np.unique(idx), np.arange(len(keys)))
    np.testing.assert_array_equal(keys[idx], np.column_stack((w, r, cube[opened])))
    if len(np.unique(keys, axis=0)) != len(keys) or (raw["norm"] <= 0).any():
        raise ValueError("Duplicate key or empty edit")
    lines = np.flatnonzero(~opened[0, :, 0])
    np.testing.assert_array_equal(raw["inactive"], lines)
    np.testing.assert_array_equal(raw["rows"], np.arange(len(keys)))
    np.testing.assert_array_equal(raw["blocked"], len(keys) + np.arange(len(lines)))
    np.testing.assert_array_equal(raw["priorTop"], log[data.MODELS[m] + "Top"][lines])
    np.testing.assert_array_equal(raw["top"], raw["priorTop"])
    live = raw["live"]
    replay = raw["logits"]
    choice = policy["choice"][m][opened]
    np.testing.assert_array_equal(choice[:, :2], live[idx].argmax(-1))
    np.testing.assert_array_equal(choice[:, 2:5], replay[idx, 2:].argmax(-1))
    errors = np.r_[
        np.abs(live - replay[:, :2]).max((0, 2)),
        np.abs(raw["restore"] - replay[:, 0]).max(),
        raw["drift"].max(),
    ]
    if not np.isfinite(errors).all() or errors.max() > 0.003:
        raise ValueError("Live validation or restoration drift")
    stale = raw["stale"].argmax(-1)
    restored = raw["restore"].argmax(-1)
    np.testing.assert_array_equal(restored, replay[:, 0].argmax(-1))
    return np.r_[
        errors,
        len(keys),
        len(lines),
        (stale != restored).sum(),
        (restored != live[:, 0].argmax(-1)).sum(),
    ]


def report():
    truth = old.truth()
    log, policy, score = map(data.read, (8428, 8431, 8432))
    check_queries(truth, log, policy)
    counts = recount(truth, policy, score)
    checks = np.stack(
        [check_model(log, policy, data.read(8429 + m), m) for m in range(2)]
    )
    return {
        "run": 8433,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8398, 8401, *range(8428, 8433))],
        "layout": "Checked all active and blocked records, 32 latent hypotheses, live interventions, all score fields and clustered intervals. Columns: live internal and external logit error, restoration error, disabled drift, distinct active and inactive counts, changed by false receipt, disagreement between restored replay and live.",
    }, {**counts, "checks": checks}


if __name__ == "__main__":
    data.io.save(data.file(8433, "verify"), *report())
