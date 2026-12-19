"""R4038-4052. Compare a direction objective and audit its oracle sign ceiling."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_both_writes_score as previous
import rtm_carry_online_budget_learn_sign as training
import rtm_carry_online_budget_sign_bound as oracle
import torch

old = previous.old
score = old.score
PATH = previous.PATH.with_name("rtm-autoresearch-4004-both-writes.json")
LOCK = "a42920c9da9c25537e518cad21ef2b793b1c8da01b9d19a5ae0dc49bba405612"


def validate(data, features, check):
    with patch.object(previous, "training", training):
        previous.check_inputs(data, features, check)


def annotate(doc, features, raw, table):
    rows = {}
    errors = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            effects, _ = oracle.bound(panel, i, t, features, raw, table)
            for j, env in enumerate(("usual", "shifted")):
                for part, flag in meta[2].items():
                    mask = flag & (np.arange(256)[:, None] // 128 == j)
                    key = f"{env}/{schedule}/{part}"
                    row = effects[:, :, mask].mean(-1)
                    original = doc["trials"][n]["rows"][key]
                    errors.append(abs(row[6] - original[:2]).max())
                    rows[f"{n}/{key}"] = row[3].tolist()
    assert len(rows) == 72 and max(errors) < 2e-15
    doc["oracleSameSign"] = {
        "methods": ["internal", "direct"],
        "rows": rows,
        "maxError": float(max(errors)),
    }


def report(check):
    assert old.swap.sha(previous.PATH) == previous.LOCK and old.swap.sha(PATH) == LOCK
    saved = json.loads(previous.PATH.read_text())
    with patch.object(old.base, "training", old.training):
        _, _, _, centered, hashes = old.base.load(False)
    assert hashes == saved["weights"]
    prior = json.loads(PATH.read_text())
    with (
        patch.object(old.base.train, "output", previous.training.output),
        patch.object(old.base.train, "prepare", previous.training.prepare),
    ):
        _, data, rates, hashes = old.base.previous.load(False)
    assert hashes == prior["weights"]
    if check:
        raw = oracle.prior.signals(previous.training, prior)
        table = np.array(
            json.loads(old.TABLE.read_text())["development"]["direction"]["beta"]
        )
        held = {"trials": {int(n): row for n, row in prior["trials"].items()}}
        annotate(held, data, raw, table)
        source = oracle.ROOT / "rtm-autoresearch-4032-sign-bound.json"
        assert (
            old.swap.sha(source)
            == "7c1e9b18d509c680f7b3ebb89ba5d6a02be372e7f8d916ec458049be0ec091ef"
        )
        saved_rows = json.loads(source.read_text())["families"]["4004"]["rows"]
        for key, value in held["oracleSameSign"]["rows"].items():
            np.testing.assert_array_equal(value, saved_rows[key][3])
    old.report(
        check,
        candidate=training,
        run=4052,
        registration="6e9bbb96",
        seeds=tuple(range(405201, 405207)),
        extra=(saved, centered, previous.LOCK, validate),
        additional=[(prior, rates, LOCK)],
        annotate=annotate,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
