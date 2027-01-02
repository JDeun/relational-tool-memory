"""R8517. Reconstruct all three routes, common histories and paired estimates."""

import numpy as np
import rtm_repair_memodayblind_data as training
import rtm_repair_memodaypair_data as pair
import rtm_repair_memodayroute_data as data
import rtm_repair_memodayveto_data as old
from rtm_repair_memodayflow_check import _filter, verify
from rtm_repair_memodaymix_live import checks
from rtm_repair_memodaymix_recount import recount as recount_branch
from rtm_repair_memodayroute_pack import unpack
from rtm_repair_memodayroute_post import verify as verify_extra
from rtm_repair_memodayroute_recount import recount
from rtm_repair_memodaythird_slots import errors
from rtm_repair_memodayveto_verify import fits, verify_ledger


def _branches(record):
    if any(v.shape[:1] != (3,) for v in record.values()):
        raise ValueError("Expected three branches for each field")
    return [{k: v[i] for k, v in record.items()} for i in range(3)]


def _common(raw):
    # Forced ordinary-prompt writes depend on the observed reply. Only the
    # disabled drift and unmodified token are common across routes.
    return {
        "sample": raw["sample"],
        "states": raw["states"],
        "control": raw["control"][..., ::2],
        "slots": raw["slots"][1],
        "codes": raw["codes"][:, 2::4],
        "twoAndOff": raw["logits"][:, :, [2, 10, 18, 24, 27]],
    }


def _identical(reference, current):
    for key, value in reference.items():
        np.testing.assert_array_equal(current[key], value, strict=True, err_msg=key)


def _baseline(policy):
    return {
        **{k: policy[k] for k in ("filter", "prior", "static", "noFeedback")},
        "trainTwo": policy["trainExtra"][0],
        "testTwo": policy["testExtra"][0],
        "twoAndOff": policy["choice"][..., [2, 10, 18, 24, 25, 26, 29, 35]],
    }


def evaluate(data, base):
    public, observations, predictions, score = map(
        data.read, (base, base + 1, base + 4, base + 5)
    )
    previous = old.read(8490)
    _identical({k: previous[k] for k in ("weights", "fitCounts")}, public)
    extra = _branches(observations)
    policy = _branches(predictions)
    grades = _branches(
        {
            k.removeprefix("branch_"): v
            for k, v in score.items()
            if k.startswith("branch_")
        }
    )
    # Recreate the common panel once. Exactly the same two-probe forecasts
    # are required in every branch before branch-specific receipts enter.
    panel = data.panel(public)
    truth = verify(panel, *data.TEST, forecast=policy[0])
    _identical(truth, score)
    streams, length = data.TEST[1:3]
    train = _filter(panel, streams, length, 1 / 32, 0.1, 0.9)
    wrong = verify_ledger(public, panel, length, train)
    selected = public["selected"][0]
    choice = predictions["choice"]
    baseline = _baseline(policy[0])
    flags = []
    for i in range(3):
        _identical(baseline, _baseline(policy[i]))
        stale, changed = verify_extra(public, extra[i], policy[i], truth, data.TEST, i)
        flags.append((stale, changed))
        recount_branch(
            choice[i],
            truth["target"],
            truth["age"],
            selected,
            stale,
            changed,
            extra[i]["trust"],
            extra[i]["fixed"],
            grades[i],
        )
    stale, changed = np.stack(flags, axis=1)
    _identical({"stale": stale, "changed": changed}, score)
    comparison = recount(choice, truth["target"], selected, stale, changed, score)

    stats = np.empty((3, 2, 3, 13))
    slots = np.empty((3, 2, 2))
    for j in range(2):
        packed = data.read(base + 2 + j)
        archive, frozen = training.read(8453 + j), pair.read(8384 + j)
        for i in range(3):
            raw = unpack(packed, i)
            if i == 0:
                anchor = _common(raw)
            else:
                _identical(anchor, _common(raw))
            stats[i, j] = checks(
                public, raw, choice[i, j], archive, public["weights"][j], extra[i]
            )
            err = errors(public, extra[i]["extra"], raw, frozen, methods=1)
            if err.shape != (2,) or not np.isfinite(err).all() or err.max() > 0.003:
                raise AssertionError("Slot reconstruction failed")
            slots[i, j] = err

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
        "layout": (
            "Route, backbone, seed and the 13 live checks of R8510. Slot errors "
            "use route, backbone and three- then two-probe memory. The three "
            "routes share two-probe inputs, states, codes and logits. Rebuilt "
            "sources, choices, paired comparisons and individual route grades."
        ),
    }, {
        "checks": stats,
        "slotErrors": slots,
        "gradient": fits(data, public),
        "corruptions": np.array((wrong != panel["previous"]).sum()),
        **{k: score[k] for k in comparison},
        **{
            "branch_" + k: score["branch_" + k]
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
    return evaluate(data, 8511)


if __name__ == "__main__":
    data.io.save(data.file(8517, "verify"), *report())
