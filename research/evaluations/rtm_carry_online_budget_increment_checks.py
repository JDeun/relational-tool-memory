"""Verify the registered contrasts by direct prediction with each reader held fixed."""

import json

import numpy as np
import rtm_carry_online_budget_increment as study


def audit():
    doc = json.loads(
        (study.data.root / "rtm-autoresearch-3428-increment.json").read_text()
    )
    assert doc["run"] == 3428 and doc["critical"] > 0 and doc["draws"] == 20000
    assert list(study.SEEDS) == doc["seeds"]
    checked = {}
    for key, _, d, pairs in study.panel():
        per_seed = []
        for first, last in pairs:
            new, _ = study.joint.score.trial.evaluate(d, first, last)
            held, _ = study.joint.score.trial.evaluate(d, first, first)
            per_seed.append(
                {
                    tag[:-4]: (new[tag] - held[tag])[study.IDX]
                    for tag in held
                    if tag.endswith("/all")
                }
            )
        assert len(per_seed) == 5
        means = {tag: np.mean([r[tag] for r in per_seed], 0) for tag in per_seed[0]}
        assert len(means) == 8
        means["average"] = np.mean(list(means.values()), 0)
        for tag, g in means.items():
            for name, x in zip(study.COLUMNS, [*g, *(g[0] - g[1:])], strict=True):
                checked[f"{key}/{tag}/{name}"] = float(x)
    got = doc["contrasts"]
    assert len(got) == 252 and got.keys() == checked.keys()
    err = max(abs(got[k]["mean"] - x) for k, x in checked.items())
    assert err < 1e-15
    for v in got.values():
        assert (
            0 < v["se"]
            and abs(v["lower"] - (v["mean"] - doc["critical"] * v["se"])) < 1e-15
        )
    print("Verified", len(checked), "means and lower bounds, max mean error", err)


if __name__ == "__main__":
    audit()
