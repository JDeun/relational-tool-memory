"""R3416–3420. Score history-level penalties under the unchanged R3392 gate."""

import json
from unittest.mock import patch

import rtm_carry_online_budget_downside_score as baseline
import rtm_carry_online_budget_netloss as study
import rtm_carry_online_budget_rate as rates

data = baseline.data
PRIOR = data.root / "rtm-autoresearch-3392-downside-score.json"
PREV_RATES = data.root / "rtm-autoresearch-3392-rates.json"
PATH = data.root / "rtm-autoresearch-3420-netloss-score.json"


def run():
    study.contracts()
    assert (
        data.sha(PRIOR)
        == "000817a20d3366b3a3f0915b81b5fc3225b5d43b8a5087c1aef4bc9f5cdc5036"
    )
    assert rates.experiment is baseline.study is study.training
    with (
        patch.object(study.training, "output", study.output),
        patch.object(study.training, "loss", study.loss),
    ):
        doc = baseline.run()
        info = rates.report()
    previous = json.loads(PREV_RATES.read_text())
    assert info["weights"]["cause"] == previous["weights"]["cause"]
    assert info["methods"] == previous["methods"] and info["methods"][0] == "internal"
    assert info["metrics"] == previous["metrics"] and info["metrics"][0] == "initial"
    w = previous["weights"]
    w["netloss"] = info["weights"]["downside"]
    new = doc["average"]["mean"][0]
    old = json.loads(PRIOR.read_text())["average"]["mean"][0]
    plain = json.loads(study.training.REF.read_text())["average"]["mean"][0]
    doc.update(
        run=3420,
        rates={k: previous[k] for k in ("weights", "methods", "metrics")},
        priorPenalty=data.sha(PRIOR),
        priorRates=data.sha(PREV_RATES),
        forecast={
            "higherReliance": w["netloss"]["mean"][0][0] > w["downside"]["mean"][0][0],
            "higherGain": new > old,
            "belowPlain": new < plain,
        },
    )
    return doc


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
