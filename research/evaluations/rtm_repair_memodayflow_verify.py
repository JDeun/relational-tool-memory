"""R8451. Independent streams, likelihoods, recurrent states and clustered grades."""

import numpy as np
import rtm_repair_memodayflow_data as data
from rtm_repair_memodayflow_check import verify
from rtm_repair_memodayflow_gru import verify_gru
from rtm_repair_memodayflow_recount import recount


def checks(p, raw, pred):
    y = raw["logits"]
    sample = raw["sample"]
    expected = y[sample, :2]
    control = raw["control"]
    streams, length = data.TEST[1:3]
    half = y[:, 0].reshape(streams, length, 4)[:, : length // 2]
    if (
        control.shape != (120, 4)
        or len(set(raw["params"])) != 1
        or raw["loss"].shape != (3, 512)
        or (raw["norm"] <= 0).any()
        or len(sample) != 120
    ):
        raise AssertionError(
            "Unequal capacity, missing live edits or truncated training"
        )
    np.testing.assert_array_equal(pred[:, :10], y.argmax(-1))
    np.testing.assert_array_equal(raw["slots"][..., 0].argmax(-1).ravel(), pred[:, 10])
    errs = np.r_[
        np.abs(expected - raw["live"]).max((0, 2)),
        np.abs(half - raw["prefix"]).max(),
        np.abs(raw["restored"] - y[:, 0]).max(),
        control[:, 0].max(),
        verify_gru(raw, p["previous"]),
    ]
    if not np.isfinite(errs).all() or errs.max() > 0.003:
        raise AssertionError(
            "Live, prefix, recurrent state, correction or bypass mismatch"
        )
    changes = np.r_[
        (expected.argmax(-1) != raw["live"].argmax(-1)).sum(),
        (half.argmax(-1) != raw["prefix"].argmax(-1)).sum(),
        (raw["restored"].argmax(-1) != pred[:, 0]).sum(),
        (pred[:, 5] != pred[:, 0]).sum(),
        (control[:, 2] != control[:, 3]).sum(),
    ]
    return np.r_[errs, changes]


def report():
    d, policy, score = map(data.read, (8446, 8449, 8450))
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
    for j in range(2):
        np.testing.assert_array_equal(choice[j, :, 10:], ref)
    recount(choice, truth["target"], truth["exception"], truth["age"], score)
    stats = np.stack([checks(p, data.read(8447 + j), choice[j]) for j in range(2)])
    age = truth["age"]
    after = (age < 4) & (age < np.arange(len(age)) % data.TEST[2])
    masks = [
        after,
        age >= 4,
        truth["exception"] & (truth["state"] == 0),
        truth["exception"] & (truth["state"] == 1),
    ]
    counts = np.stack([score["wins"][:, mask].sum(1) for mask in masks], axis=1)
    return {
        "run": 8451,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8446, 8451)],
        "layout": "Independent reconstruction of SQL histories, delayed results, Bayesian probabilities and recurrent states. Check columns: live internal/external, truncated prefix, replay, disabled, three GRU errors, live/prefix/replay argmax mismatch, corrupt flips, forced top changes. Subgroups: age below 4 after actual switch, age 4+, exceptional target in low/high state.",
    }, {
        "checks": stats,
        "counts": score["counts"],
        "interval": score["interval"],
        "subgroups": counts,
        "denominators": np.array([m.sum() for m in masks]),
        "adapted": score["adapted"],
        "feedback": score["feedback"],
        "internal": score["internal"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8451, "verify"), *report())
