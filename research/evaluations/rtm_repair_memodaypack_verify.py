"""R8599. Independently replay common inputs, paired costs and model calls."""

import numpy as np
import rtm_repair_memodaypack_cost as cost
import rtm_repair_memodaypack_data as data
import rtm_repair_memodaypack_grade as grade
from rtm_repair_memodayprofile_front import Front
from rtm_repair_memodayscope_data import cue
from rtm_repair_memodayselect_text import bank


def prior_calls(raw, old):
    # In the previous sequential paths each submission had at most eight
    # inputs. In the old grouped path use the now directly observed count.
    rows = []
    for i, block in enumerate(raw["lengths"].reshape(32, 8, 2)):
        first = len(np.unique(block[:, 0]))
        extra = [len(np.unique(block[mask, 1])) for mask in old["timedMask"][i, :2]]
        rows.append([first + extra[0], first + extra[1], raw["forwards"][i, 0], first])
    return np.array(rows)


def report():
    public, params, lock, score = [data.read(n) for n in (8593, 8594, 8597, 8598)]
    episodes = data.prior.read(8585)
    frozen = data.prior.read(8588)
    with Front(public, params) as front:
        ids = np.arange(256)
        a, b, dates = front.fetch(ids, ids % 32)
        np.testing.assert_array_equal(dates, episodes["test"][ids % 32])
        np.testing.assert_array_equal([cue(t) for t in a], public["marked"])
        np.testing.assert_array_equal([cue(t) for t in b], public["other"])
    lookup = {s: i for i, s in enumerate(bank())}
    order = np.array([lookup[t] for t in public["prompts"]])
    replay = grade.recount(frozen, episodes["test"], order)
    for k, x in replay.items():
        np.testing.assert_allclose(x, score[k], rtol=1e-11, atol=1e-11, err_msg=k)
    for j, name in enumerate(data.MODELS):
        raw = data.read(8595 + j)
        old = data.prior.read(8586 + j)
        prefix = name + "_"
        for key, oldkey in (
            ("linearF", "s0_linearF_v"),
            ("internal", "s0_internal_v"),
            ("finalMean", "finalMean"),
        ):
            np.testing.assert_array_equal(
                params[prefix + key], episodes[prefix + oldkey], strict=True
            )
        np.testing.assert_array_equal(
            params[prefix + "rank"], episodes[prefix + "learned"][0, 0], strict=True
        )
        pred = frozen["prediction"][j, 0]
        gold = np.stack(
            [
                pred[k, np.arange(256).reshape(32, 8), old["timedOrder"]]
                for k in (17, 17, 16, 16)
            ],
            1,
        )
        np.testing.assert_array_equal(gold, lock["expected"][j])
        diff = (gold != raw["timedPred"]).sum((0, 2))
        np.testing.assert_array_equal(diff, score["mismatch"][j])
        split = (raw["timedPred"][:, [0, 2]] != raw["timedPred"][:, [1, 3]]).sum((0, 2))
        np.testing.assert_array_equal(split, score["splitMismatch"][j])
        checked = cost.recount(raw, replay["target"], diff == 0)
        checked["priorCalls"] = prior_calls(raw, old)
        checked["sameLength"] = sum(a == b for a, b in raw["lengths"])
        checked["tokenCount"] = sum(a + b for a, b in raw["lengths"])
        for k, x in checked.items():
            np.testing.assert_allclose(
                x, score["cost_" + k][j], rtol=1e-11, atol=1e-10, err_msg=k
            )
    valid = score["cost_valid"]
    calls = score["cost_forwards"]
    return {
        "run": 8599,
        "registration": data.REG,
        "sources": [
            data.PINS[n]
            for n in (8585, 8586, 8587, 8588, 8593, 8594, 8595, 8596, 8597, 8598)
        ],
        "models": data.MODELS,
        "layout": "Compare split vs grouped jointly on actual call counts and paired elapsed times, separately for each reader. Accuracy is a retrospective diagnostic.",
    }, {
        "valid": valid,
        "accuracyPass": replay["passed"],
        "extraForwards": calls[:, 1::2] - calls[:, ::2],
        "priorTotals": score["cost_priorCalls"].sum(1),
        "predictedDirection": (score["cost_change"][:, :2] >= 10)
        & score["cost_clear"][:, :2]
        & (calls[:, 1::2] > calls[:, ::2]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8599, "verify"), *report())
