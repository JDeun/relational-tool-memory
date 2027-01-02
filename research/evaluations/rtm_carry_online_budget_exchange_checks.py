"""Cross-check late exchanges with R3312 scoring and a common comparator prefix."""

import json

import numpy as np
import rtm_carry_online_budget_exchange as study


def check():
    doc = json.loads(
        (study.data.root / "rtm-autoresearch-3436-exchange.json").read_text()
    )
    assert doc["source"] == study.data.sha(study.REF)
    assert doc["eligible"] == 203
    errors = []
    for k, _, d, pairs in study.prior.panel():
        allow = (d["nextStep"][5:] > d["arrival"][5:])[:, None, :, None]
        values = []
        for first, last in pairs:
            # Preserve the earlier prediction on every non-eligible history.
            baseline, _ = study.joint.score.trial.evaluate(d, first, last)
            swapped = last.copy()
            indices = study.prior.IDX[1:]
            swapped[indices] = np.where(allow, last[0], last[indices])
            mixed, _ = study.joint.score.trial.evaluate(d, first, swapped)
            values.append(
                {
                    s[:-4]: (mixed[s] - row)[indices]
                    for s, row in baseline.items()
                    if s.endswith("/all")
                }
            )
        means = {s: np.mean([v[s] for v in values], 0) for s in values[0]}
        means["average"] = np.mean(list(means.values()), 0)
        for s, v in means.items():
            for name, x in zip(study.NAMES, v, strict=True):
                est = doc["contrasts"][f"{k}/{s}/{name}"]
                errors.append(abs(x - est["mean"]))
    assert len(errors) == 108 and max(errors) < 1e-15
    print("Verified", len(errors), "switched effects, max error", max(errors))


if __name__ == "__main__":
    check()
