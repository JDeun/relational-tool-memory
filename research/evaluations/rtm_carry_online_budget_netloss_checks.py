"""Audit R3420 from predictions and path-wise interval effects."""

import json

import numpy as np
import rtm_carry_online_budget_netloss_score as score

study = score.study
base = study.training


def audit():
    study.contracts()
    base.base.checks.audit(
        score.PATH,
        study.output,
        base.study.paths(base.data.root),
        base.REF,
        fewer_losses=True,
    )
    result = json.loads(score.PATH.read_text())
    assert result["run"] == 3420
    rates = result["rates"]["weights"]["netloss"]
    d, docs = base.base.validate()
    w = d["weight"][5:, :, 0]
    values = []
    for seed in base.SEEDS:
        with np.load(study.output(seed)) as z:
            a = z["initial_internal"][docs[0]["index"]]
            values.append(float((w / (1 + 0.25 * np.exp(-2 * a))).sum() / w.sum()))
    np.testing.assert_allclose(
        values, np.array(rates["trials"])[:, 0, 0], atol=1e-15, rtol=0
    )
    assert abs(np.mean(values) - rates["mean"][0][0]) < 1e-15
    assert max(result["zeroPenalty"]) < 1e-14
    print("Verified initial reliance and zero-penalty equivalence")


if __name__ == "__main__":
    audit()
