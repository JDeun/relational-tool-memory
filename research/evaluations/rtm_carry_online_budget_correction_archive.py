"""Retain all named secondary comparisons from the R4940 disclosed replay."""

import json
from unittest.mock import patch

import rtm_carry_online_budget_correction_only as trial
import torch


def report():
    retained = []
    run = trial.compare

    def record(*args):
        base, supplement = run(*args)
        retained.append({"primary": base, "secondary": supplement})
        return base, supplement

    with patch.object(trial, "compare", record):
        summary = trial.replay()
    ref = trial.f.ROOT / "rtm-autoresearch-4940-archive-check.json"
    assert json.loads(ref.read_text()) == json.loads(json.dumps(summary))
    assert len(retained) == 1
    scores = retained[0]
    positive = {
        k: v
        for k, v in scores["secondary"]["tests"].items()
        if v["lower"] is not None and v["lower"] > 0
    }
    assert len(positive) == sum(x["positive"] for x in summary["decisions"].values())
    return {
        "archive": trial.CHECK,
        "summary": trial.seal.sha(ref),
        "positive": positive,
        "candidates": trial.f.CANDIDATES,
        "primaryMethods": trial.f.METHODS,
        "secondaryMethods": trial.MODES,
        **scores,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
