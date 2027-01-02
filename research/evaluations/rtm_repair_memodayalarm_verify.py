"""R8463. Independently audit likelihoods, attenuation, states and scores."""

import numpy as np
import rtm_repair_memodayalarm_data as data
import rtm_repair_memodayblind_data as training
from rtm_repair_memodayalarm_check import posterior
from rtm_repair_memodayalarm_live import checks
from rtm_repair_memodayalarm_recount import recount
from rtm_repair_memodayflow_check import _filter, verify


def attenuation(p, length, captured):
    c = posterior(p, length)
    odds = 31 * c / (1 - c)
    expected = np.maximum(0, (odds - 1) / (odds + 1))
    np.testing.assert_allclose(expected, captured, atol=1e-12, rtol=0)
    return c


def report():
    public, policy, score = map(data.read, (8458, 8461, 8462))
    choice = policy["choice"]
    p = data.panel(public)
    truth = verify(p, *data.TEST, forecast=policy)
    for k, v in truth.items():
        np.testing.assert_array_equal(score[k], v)
    streams, length = data.TEST[1:3]
    train = _filter(p, streams, length, 1 / 32, 0.1, 0.9)
    np.testing.assert_allclose(
        train["filter"], policy["trainBayes"], atol=1e-12, rtol=0
    )
    c = attenuation(p, length, public["gate"])
    np.testing.assert_allclose(c, public["posterior"], atol=1e-12, rtol=0)
    wrong = public["wrongPrevious"]
    support = train["static"] > 0
    for i in range(len(wrong)):
        if i % length == 0:
            if wrong[i] != -1:
                raise AssertionError("Cross-stream record")
            continue
        expected = next(
            (p["previous"][i] + k) % 4
            for k in range(1, 5)
            if support[i - 1, (p["previous"][i] + k) % 4]
        )
        if expected != wrong[i]:
            raise AssertionError("Unexpected feedback alteration")
    attenuation({**p, "previous": wrong}, length, public["wrongGate"])
    ref = np.column_stack(
        [policy[k].argmax(1) for k in ("static", "trainBayes", "filter")]
    )
    np.testing.assert_array_equal(
        choice[:, :, :, 13:], np.broadcast_to(ref, (2, 3, *ref.shape))
    )
    recount(choice, truth["target"], truth["age"], score)
    stats = np.stack(
        [
            checks(public, data.read(8459 + j), choice[j], training.read(8453 + j))
            for j in range(2)
        ]
    )
    age = truth["age"]
    t = np.arange(len(c)) % length
    activity = np.stack(
        [
            [(public["gate"][mask] > 1e-12).mean(), public["gate"][mask].mean()]
            for mask in (t >= 0, (age < 4) & (age < t), age >= 4, (age == 0) & (t > 0))
        ]
    )
    return {
        "run": 8463,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8453, 8454, *range(8458, 8463))],
        "layout": "For each seed: maximum live internal, live external, prefix, correction, disabled, GRU and code errors, live, prefix and restoration mismatches, flips on feasible corruption and forced ordinary top-token changes. Activity columns are share attenuated and mean attenuation, in score subset order.",
    }, {
        "checks": stats,
        "activity": activity,
        "corruptions": np.array((wrong != p["previous"]).sum()),
        **{k: score[k] for k in ("interval", "delta", "adaptation", "intrinsic")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8463, "verify"), *report())
