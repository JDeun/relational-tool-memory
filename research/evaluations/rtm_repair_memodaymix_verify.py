"""R8510. Rebuild observational probabilities, independent groups and codes."""

import numpy as np
import rtm_repair_memodayblind_data as training
import rtm_repair_memodaymix_data as data
import rtm_repair_memodaypair_data as pair
import rtm_repair_memodayveto_data as old
from rtm_repair_memodayflow_check import _filter, verify
from rtm_repair_memodaymix_live import checks
from rtm_repair_memodaymix_post import verify as verify_extra
from rtm_repair_memodaymix_recount import recount
from rtm_repair_memodaythird_slots import errors
from rtm_repair_memodayveto_verify import fits, verify_ledger


def evaluate(data, base):
    public, extra, policy, score = map(data.read, (base, base + 1, base + 4, base + 5))
    previous = old.read(8490)
    for k in ("weights", "fitCounts"):
        np.testing.assert_array_equal(public[k], previous[k], strict=True)
    panel = data.panel(public)
    truth = verify(panel, *data.TEST, forecast=policy)
    for key, value in truth.items():
        np.testing.assert_array_equal(score[key], value)
    n, length = data.TEST[1:3]
    train = _filter(panel, n, length, 1 / 32, 0.1, 0.9)
    wrong = verify_ledger(public, panel, length, train)
    stale, changed = verify_extra(public, extra, policy, truth, data.TEST)
    np.testing.assert_array_equal(score["stale"], stale, strict=True)
    np.testing.assert_array_equal(score["changed"], changed, strict=True)
    choice = policy["choice"]
    selected = public["selected"][0]
    recount(
        choice,
        truth["target"],
        truth["age"],
        selected,
        stale,
        changed,
        extra["trust"],
        extra["fixed"],
        score,
    )
    stats = []
    slots = []
    for j in range(2):
        raw = data.read(base + 2 + j)
        stats.append(
            checks(
                public,
                raw,
                choice[j],
                training.read(8453 + j),
                public["weights"][j],
                extra,
            )
        )
        err = errors(public, extra["extra"], raw, pair.read(8384 + j), methods=1)
        if err.shape != (2,) or not np.isfinite(err).all() or err.max() > 0.003:
            raise AssertionError("Slot reconstruction failed")
        slots.append(err)
    return {
        "run": base + 6,
        "registration": data.REG,
        "sources": [
            data.PINS[i]
            for i in (
                8384,
                8385,
                8453,
                8454,
                *data.HISTORICAL,
                8480,
                8487,
                8490,
                *range(base, base + 6),
            )
        ],
        "layout": "Per seed: max live internal/external, prefix, restoration, disabled, GRU, code and restored-code errors, then live, prefix and restoration mismatch counts, wrong-ledger day changes and forced general token changes. Replayed hidden sources, weights, direct predictions, all grades and intervals.",
    }, {
        "checks": np.stack(stats),
        "slotErrors": np.stack(slots),
        "gradient": fits(data, public),
        "corruptions": np.array((wrong != panel["previous"]).sum()),
        **{
            k: score[k]
            for k in (
                "delta",
                "interval",
                "brier",
                "brierGain",
                "brierInterval",
                "calibrated",
                "adaptive",
                "location",
                "useful",
                "intrinsic",
            )
        },
    }


def report():
    return evaluate(data, 8504)


if __name__ == "__main__":
    data.io.save(data.file(8510, "verify"), *report())
