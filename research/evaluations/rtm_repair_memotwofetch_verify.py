"""R8409. Rebuild addressed reads and recheck actual model actions."""

import numpy as np
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwofetch_data as data
from rtm_repair_memotwofetch_recount import recount


def check(log, raw, policy, j):
    active = log["access"][j, :, 0] >= 0
    rows = np.flatnonzero(active)
    np.testing.assert_array_equal(raw["rows"], rows)
    np.testing.assert_array_equal(raw["blocked"], np.flatnonzero(~active))
    if (raw["norm"] <= 0).any():
        raise AssertionError("Missing active writes")
    live = np.abs(raw["logits"][:, :2] - raw["live"]).max((0, 2))
    choices = policy["choice"][j, rows, :5]
    np.testing.assert_array_equal(choices[:, :2], raw["live"].argmax(-1))
    np.testing.assert_array_equal(choices[:, 2:], raw["logits"][:, 2:].argmax(-1))
    err = np.abs(raw["restore"] - raw["logits"][:, 0]).max()
    stale = (raw["stale"].argmax(-1) != choices[:, 0]).sum()
    np.testing.assert_array_equal(raw["priorTop"], log[data.MODELS[j] + "Top"][~active])
    same = (raw["priorTop"] == raw["top"]).all()
    if max(*live, err, raw["drift"].max()) > 0.003 or not same:
        raise ValueError("Request drift or incorrect restoration")
    return np.array([*live, err, raw["drift"].max(), stale, len(rows), len(raw["top"])])


def report():
    log, policy, score = map(data.read, (8404, 8407, 8408))
    counts = recount(old.truth(), old.read(8401)["route"], log, policy, score)
    checks = np.stack([check(log, data.read(8405 + j), policy, j) for j in range(2)])
    return {
        "run": 8409,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8401, *range(8404, 8409))],
        "lock": "bf7969d5946ca29983967939d093a15c45126df4",
        "layout": "Independent 32-world questions, account accesses, matched forecasts and repeated expression-family draws. Checks: maximum live errors (internal,external), restoration error, blocked drift, changed stale actions, active and blocked counts.",
    }, {**counts, "checks": checks, "passed": score["internal"]}


if __name__ == "__main__":
    data.io.save(data.file(8409, "verify"), *report())
