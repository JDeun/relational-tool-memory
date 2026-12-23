"""R8482. Independently audit likelihoods, attenuation, states and scores."""

import numpy as np
import rtm_repair_memodayblind_data as training
import rtm_repair_memodaypair_data as pair
import rtm_repair_memodaythird_data as data
from rtm_repair_memodayalarm_check import posterior
from rtm_repair_memodayflow_check import _filter, verify
from rtm_repair_memodaythird_live import checks
from rtm_repair_memodaythird_post import verify as verify_extra
from rtm_repair_memodaythird_recount import recount
from rtm_repair_memodaythird_slots import errors


def attenuation(p, length, captured):
    c = posterior(p, length)
    odds = 31 * c / (1 - c)
    expected = np.maximum(0, (odds - 1) / (odds + 1))
    np.testing.assert_allclose(expected, captured, atol=1e-12, rtol=0)
    return c


def report():
    public, policy, score = map(data.read, (8476, 8480, 8481))
    choice = policy["choice"]
    p = data.panel(public)
    truth = verify(p, *data.TEST, forecast=policy)
    for k, v in truth.items():
        np.testing.assert_array_equal(score[k], v)
    streams, length = data.TEST[1:3]
    train = _filter(p, streams, length, 1 / 32, 0.1, 0.9)
    extra = data.read(8477)["extra"]
    verify_extra(public, extra, policy, truth)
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
    recount(choice, truth["target"], truth["age"], score)
    stats = []
    slot_checks = []
    for j in range(2):
        capture = data.read(8478 + j)
        if not np.all(public["selected"][0, capture["sample"]]):
            raise AssertionError("Missing live third-probe check")
        stats.append(checks(public, capture, choice[j], training.read(8453 + j)))
        err = errors(public, extra, capture, pair.read(8384 + j))
        if err.shape != (4,) or not np.isfinite(err).all() or err.max() > 0.003:
            raise AssertionError(f"Unexpected memory reconstruction error {err}")
        slot_checks.append(err)
        for k, mask in enumerate(public["selected"]):
            for i in (0, 4, 8):
                np.testing.assert_array_equal(
                    choice[j][:, ~mask, i + k], choice[j][:, ~mask, i + 3]
                )
    selected = public["selected"].astype(np.int64)
    return {
        "run": 8482,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8384, 8385, 8453, 8454, *range(8476, 8482))],
        "layout": "For each seed: maximum live internal, live external, prefix, correction, disabled, GRU and code errors, live, prefix and restoration mismatches, flips on feasible corruption and forced ordinary top-token changes. Overlap matrix counts orders selected by each pair of allocation methods. Slot errors include every two and three diagnostic update.",
    }, {
        "checks": np.stack(stats),
        "slotErrors": np.stack(slot_checks),
        "overlap": selected @ selected.T,
        "corruptions": np.array((wrong != p["previous"]).sum()),
        **{
            k: score[k]
            for k in ("interval", "delta", "useful", "allocation", "intrinsic")
        },
    }


if __name__ == "__main__":
    data.io.save(data.file(8482, "verify"), *report())
