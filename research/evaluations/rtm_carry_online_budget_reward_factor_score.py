"""R4184, R4192. Paired development checks for each single training change."""

import argparse
import json
from unittest.mock import patch

import rtm_carry_online_budget_exposure_score as exposure
import rtm_carry_online_budget_reward_factor as factor
import torch

RUNS = {"10": 4184, "01": 4192}


def report(arm, check):
    candidate = factor.candidate(arm)
    old = exposure.old
    prior = exposure.prior
    assert old.swap.sha(prior.PATH) == prior.LOCK
    saved = json.loads(prior.PATH.read_text())
    with patch.object(old.base, "training", old.training):
        _, _, _, centered, hashes = old.base.load(False)
    assert hashes == saved["weights"]
    run = RUNS[arm]

    def annotate(doc, features, raw, table):
        assert doc["names"][14] == "R3944" and len(doc["contrasts"]) == 72
        doc["arm"] = arm

    old.report(
        check,
        candidate=candidate,
        run=run,
        registration=factor.REGISTER,
        seeds=tuple(range(run * 100 + 1, run * 100 + 7)),
        extra=(saved, centered, prior.LOCK, exposure.validate),
        annotate=annotate,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=RUNS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    report(a.arm, a.check)
