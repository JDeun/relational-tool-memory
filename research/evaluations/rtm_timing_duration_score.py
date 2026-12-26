"""R1132. Score check-based recovery learning against fixed and estimated onset."""

import argparse
from pathlib import Path

import rtm_timing_duration as trial
import rtm_timing_veto_score as previous
import torch

b, digest = trial.b, trial.digest
budget = previous.trial.previous
score = budget.score
LOCK = "37c5cf6ebbf5cac91984bbb6050ec7ba86d7d2fe8072cdb2bdc1bbb244500e8c"


def archive(folder):
    veto = b.fresh.read(previous.trial.PATH)
    assert digest(veto) == previous.LOCK
    doc = b.fresh.read(trial.PATH)
    assert digest(doc) == LOCK and doc == trial.prepare(folder)
    return (*budget.archive(), veto, doc)


def report(folder):
    extras = archive(folder)
    docs, shared, carried, individual, _, items = score.inputs(folder)
    _, y, t, phase, _ = items
    arms = score.controls_for(shared, carried, individual, docs, 1113, None)
    for extra in extras:
        score.include(arms, score.select(extra["predictions"], None))
    rows = {}
    for k in extras[-1]["predictions"]:
        result = score.compare(arms, k, *items)
        baseline = (
            "removed" if k in ("length_only", "length_cross") else "shape_prior_timing"
        )
        effect = budget.old.summary(
            (arms[baseline] - y) ** 2 - (arms[k] - y) ** 2, t, phase
        )
        rows[k] = result | {"reference": baseline, "paired": effect}
    return {
        "runs": [1131, 1132],
        "newTargets": 0,
        "heldTargets": y.size,
        "forecasts": LOCK,
        "rows": rows,
        "pass": rows["length_timed"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
