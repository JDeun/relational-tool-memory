"""R2026. Learn tool residuals without multiplying the training gradient by z(1-z)."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_regression as direct
import torch

study = direct.study
model = direct.model
PATH = model.PATH.with_name("rtm-autoresearch-2026-reliability-residual.npz")
TIMES = PATH.with_name("rtm-autoresearch-2026-times.json")
BASE_FIT = model.fit


def unconstrained(state, score, keep):
    return keep + score


def fit(*args):
    with patch.object(model, "apply_score", unconstrained):
        return BASE_FIT(*args)


def prepare(path):
    with (
        patch.object(model, "fit", fit),
        patch.object(model, "apply_score", direct.project),
    ):
        doc, times = study.prepare(path, "current")
    doc["arm"] = np.array("residual")
    with np.load(model.source.PATH, allow_pickle=False) as f:
        state = torch.from_numpy(f["test_state"])
        keep = torch.from_numpy(f["test_keep"])
    pred = direct.project(state, torch.from_numpy(doc["scores"]), keep)
    np.testing.assert_array_equal(pred.numpy(), doc["forecast"])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]))
    model.source.data.data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"], doc["divisors"])
