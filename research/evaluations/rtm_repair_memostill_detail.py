"""Descriptive panel slices. No fitting or policy changes after grading."""

import json

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillbudget_policy as budget
import rtm_repair_memostillhint_policy as hint
import rtm_repair_memostillprobe_data as extra
import rtm_repair_memostillscale_policy as correction
import rtm_repair_memostilltrust_policy as trust


def read(p, n, tag="score"):
    return h.io.load(p.file(n, tag), h.PINS[n])


def disaggregate(pass_mask, groups):
    return np.stack([pass_mask[groups == i].sum(0) for i in np.unique(groups)])


def summary(z, gate, prior, probing, calibration, trusting, scales, hints, j):
    eq = np.testing.assert_array_equal
    success = z["success"][j]
    hard = success[:, 0]
    hidden = success[:, 4]
    char = success[:, 8]
    soft = success[:, 5]
    cases = np.arange(256)
    choice = gate["actions"][j, cases, z["reply"]]
    broad = z["group"] % 16 // 8
    lang = z["group"] // 16
    main_cols = [0, 4, 5, 7, 8, 9]
    eq(
        calibration["success"][j][..., [1, 2, 3, 4, 8]],
        trusting["success"][j][..., [0, 1, 2, 3, 4]],
    )
    correct = z["target"]
    # Pair matched controls. For the recovered count allow beneficial and
    # harmful changes at the same time, even if this panel has no losses.
    verified = prior["two"][j, :, 0]

    def gains(cond):
        return [
            int((cond & verified & ~hard).sum()),
            int((cond & ~verified & hard).sum()),
        ]

    def pairs(rival):
        return [int((hard & ~rival).sum()), int((~hard & rival).sum())]

    right = gate["actions"][j, cases, z["reply"]][..., 0]
    wrong = gate["actions"][j, cases, 1 - z["reply"]][..., 0]

    def complete(v):
        return ((v == correct) | ~z["keep"]).all(1)

    eq(complete(right), hard)
    audit = probing["asked"][j, :, :, 0]
    correct_arms = (choice == correct[..., None]) & z["keep"][..., None]
    return {
        "strata": disaggregate(success[:, main_cols], broad).tolist(),
        "languages": disaggregate(success[:, main_cols], lang).tolist(),
        "perAction": correct_arms.sum((0, 1)).tolist(),
        "hardVsChar": pairs(char),
        "hardVsHidden": pairs(hidden),
        "hardVsSoft": pairs(soft),
        "wrong": int(complete(wrong).sum()),
        "right": int(hard.sum()),
        "altered": int(((wrong != right) & z["keep"]).any(1).sum()),
        "two": int(verified.sum()),
        "gainBudget": gains(prior["selected"][j, :, 0]),
        "gainSoft": gains(hints["selected"][j, :, 0]),
        "audit": audit[:, [0, 6, 7]].tolist(),
        "trainBestLoss": scales["loss"][j].min(-1).tolist(),
        "trainFixedLoss": scales["loss"][j, :, 15].tolist(),
    }


def report():
    z = read(h.p, 8354)
    gate = read(h.p, 8353, "policy")
    old = read(budget, 8360)
    branch = read(extra, 8366)
    calibration = read(correction, 8369)
    valid = read(trust, 8357)
    scales = read(correction, 8368, "policy")
    hints = read(hint, 8375)
    return [
        summary(z, gate, old, branch, calibration, valid, scales, hints, j)
        for j in range(2)
    ]


if __name__ == "__main__":
    print(json.dumps(report()))
