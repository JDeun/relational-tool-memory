"""R4150-4164. Compare exposure-weighted learning against the original centered reader."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_both_writes_score as prior
import rtm_carry_online_budget_exposure as training
import torch

old = prior.old
AUDIT = prior.PATH.with_name("rtm-autoresearch-4145-exposure-audit.json")


def validate(data, features, check):
    assert set(data) == set(features)
    for key in data:
        np.testing.assert_array_equal(data[key], features[key])


def report(check):
    assert old.swap.sha(prior.PATH) == prior.LOCK
    saved = json.loads(prior.PATH.read_text())
    with patch.object(old.base, "training", old.training):
        _, _, _, centered, hashes = old.base.load(False)
    assert hashes == saved["weights"]
    audit = json.loads(AUDIT.read_text())
    # Match the four-thread reduction used to serialize the diagnostic ratio.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        assert training.material()[1] == audit
    finally:
        torch.set_num_threads(threads)

    def attach(doc, features, raw, table):
        doc["exposure"] = audit
        doc["exposureSource"] = old.swap.sha(AUDIT)
        assert doc["names"][14] == "R3944" and len(doc["contrasts"]) == 72

    old.report(
        check,
        candidate=training,
        run=4164,
        registration="e54354a9",
        seeds=tuple(range(416401, 416407)),
        extra=(saved, centered, prior.LOCK, validate),
        annotate=attach,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
