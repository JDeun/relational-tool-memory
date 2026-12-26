"""R8457. Reconstruct delayed histories, recurrent updates and paired statistics."""

import numpy as np
import rtm_repair_memodayblind_data as data
from rtm_repair_memodayblind_gru import check
from rtm_repair_memodayblind_policy import ARMS
from rtm_repair_memodayblind_recount import recount
from rtm_repair_memodayflow_check import verify


def checks(p, raw, pred):
    y = raw["logits"]
    sample = raw["sample"]
    expected = y[:, sample][:, :, [0, 4]]
    control = raw["control"]
    streams, length = data.TEST[1:3]
    half = y[:, :, 0].reshape(3, streams, length, 4)[:, :, : length // 2]
    if (
        control.shape != (3, 120, 4)
        or raw["params"].shape != (3, 6)
        or np.unique(raw["params"]).size != 1
        or raw["loss"].shape != (3, 6, 512)
        or (raw["norm"] <= 0).any()
        or len(np.unique(sample)) != 120
    ):
        raise AssertionError(
            "Unequal capacity, missing live edits or truncated training"
        )
    np.testing.assert_array_equal(pred[:, :, :9], y.argmax(-1))
    np.testing.assert_array_equal(
        raw["slots"][..., 0].argmax(-1).ravel(), pred[0, :, 9]
    )
    series = []
    for j in range(3):
        weights = []
        for arm in ARMS[:6]:
            prefix = f"s{j}_{arm}_gru_"
            weights.append(
                {
                    "gru." + k[len(prefix) :]: v
                    for k, v in raw.items()
                    if k.startswith(prefix)
                }
            )
        err = check(
            raw["slots"],
            p["previous"].reshape(streams, length),
            raw["states"][j],
            weights,
        )
        errs = np.r_[
            np.abs(expected[j] - raw["live"][j]).max((0, 2)),
            np.abs(half[j] - raw["prefix"][j]).max(),
            np.abs(raw["restored"][j] - y[j, :, 0]).max(),
            control[j, :, 0].max(),
            err,
        ]
        if not np.isfinite(errs).all() or errs.max() > 0.003:
            raise AssertionError(
                "Live, prefix, recurrent state, correction or bypass mismatch"
            )
        changes = np.r_[
            (expected[j].argmax(-1) != raw["live"][j].argmax(-1)).sum(),
            (half[j].argmax(-1) != raw["prefix"][j].argmax(-1)).sum(),
            (raw["restored"][j].argmax(-1) != pred[j, :, 0]).sum(),
            (pred[j, :, 7] != pred[j, :, 0]).sum(),
            (control[j, :, 2] != control[j, :, 3]).sum(),
        ]
        if changes[2]:
            raise AssertionError("Correction missed an original prediction")
        series.append(np.r_[errs, changes])
    return np.stack(series)


def report():
    d, policy, score = map(data.read, (8452, 8455, 8456))
    verify(data.panel(d, True), *data.TRAIN)
    p = data.panel(d)
    truth = verify(p, *data.TEST, forecast=policy)
    for k, v in truth.items():
        np.testing.assert_array_equal(score[k], v)
    choice = policy["choice"]
    ref = np.column_stack(
        [
            p["h"][np.arange(len(p["item"])), p["item"]],
            *[policy[k].argmax(1) for k in ("static", "noFeedback", "filter")],
        ]
    )
    np.testing.assert_array_equal(
        choice[:, :, :, 9:], np.broadcast_to(ref, (2, 3, *ref.shape))
    )
    recount(choice, truth["target"], truth["age"], score)
    stats = np.stack([checks(p, data.read(8453 + j), choice[j]) for j in range(2)])
    return {
        "run": 8457,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8452, 8457)],
        "layout": "Reconstruction of SQL histories, delayed results, Bayesian probabilities, all eight recurrent states and paired statistics. Per backbone and training seed: live internal/external, truncated prefix, replay, disabled, maximum GRU error, live/prefix/replay argmax mismatch, corrupt flips, forced top changes.",
    }, {
        "checks": stats,
        **{
            k: score[k]
            for k in (
                "counts",
                "interval",
                "delta",
                "feedback",
                "redundancy",
                "internal",
            )
        },
    }


if __name__ == "__main__":
    data.io.save(data.file(8457, "verify"), *report())
