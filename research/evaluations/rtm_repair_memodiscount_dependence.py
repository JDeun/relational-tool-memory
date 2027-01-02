"""Post-score diagnostics on effective sample size and exact prediction agreement."""

import json

import numpy as np
import rtm_repair_memoauditwhich_policy as which
import rtm_repair_memohardpass_policy as hard


def report():
    p = which.p
    io, PINS = p.io, p.PINS
    h = io.load(which.DEST, PINS[8266])
    a = io.load(hard.DEST, PINS[8263])["actions"]
    z = io.load(p.file(8258, "score"), PINS[8258])
    ref = io.load(which.file(8267, "score"), PINS[8267])
    ix = np.arange(2)[:, None], np.arange(128), z["reply"]
    held = np.stack([x[ix] for x in a])
    disagree = ((held[..., 0] != held[..., 5]) & z["keep"][None]).sum((2, 3))
    all_branches = (a[..., 0] != a[..., 5]).sum((2, 3, 4))
    curr = np.stack([v[ix][..., 0] for v in h["current"]])
    prior = h["past"][0, ..., 0]

    def win(x):
        return ((x == z["target"]) | ~z["keep"]).all(-1).astype(int)

    effects = h["audit"][None] * (win(prior)[None] - win(curr))
    np.testing.assert_array_equal(
        effects.sum(2), ref["counts"][:, :, 0, 0] - ref["counts"][:, :, 1, 0]
    )
    benefit = effects[1] > 0
    rows = []
    for j in (0, 1):
        gains = effects[:, j].mean(0)
        cuts = []
        for ids in (z["group"], z["kind"], h["index"][j]):
            values = [gains[ids != k].mean() for k in np.unique(ids)]
            cuts.append([float(min(values)), float(max(values))])
        rows.append(
            {
                "benefitingSentences": int(benefit[j].sum()),
                "gainsByLanguage": np.bincount(
                    z["group"][benefit[j]] // 8, minlength=2
                ).tolist(),
                "selectedByLanguage": np.bincount(
                    z["group"][h["audit"][j]] // 8, minlength=2
                ).tolist(),
                "records": int(np.unique(h["index"][j, benefit[j]]).size),
                "families": int(np.unique(z["group"][benefit[j]]).size),
                "rules": np.bincount(z["kind"][benefit[j]], minlength=8).tolist(),
                "dropOneFamilyRuleRecord": cuts,
            }
        )
    return {
        "forcedVsNearestHeld": disagree.tolist(),
        "forcedVsNearestAll": all_branches.tolist(),
        "wordingsGainingInBothModels": int(benefit.all(0).sum()),
        "routingAtHalfCorruption": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report()))
