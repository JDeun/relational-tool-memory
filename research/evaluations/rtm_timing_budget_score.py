"""R1129. Score prefix-constrained trust against timing and the single-event guard."""

import argparse
from pathlib import Path

import rtm_timing_budget as trial
import rtm_timing_swap_score as old
import torch

score, b, digest = trial.score, trial.b, trial.digest
LOCK = "f1cce6db064d7ff2faa3b3f14f8bcfcb188e451e6ed1e1896d573d5ea16d270d"


def archive():
    doc = b.fresh.read(trial.PATH)
    assert digest(doc) == LOCK and doc == trial.prepare()
    guard = b.fresh.read(trial.study.PATH)
    assert digest(guard) == trial.swap.LIMIT
    swap = b.fresh.read(trial.swap.PATH)
    assert digest(swap) == old.LOCK
    return guard, swap, doc


def evaluate(folder, extras, doc, primary, reference):
    docs, shared, carried, individual, _, items = score.inputs(folder)
    _, y, t, phase, _ = items
    rows = {}
    for m in [None, *trial.swap.models]:
        arms = score.controls_for(shared, carried, individual, docs, 1113, m)
        for extra in extras:
            score.include(arms, score.select(extra["predictions"], m))
        for k in doc["costs"]:
            if k not in arms or (m is not None and m not in k):
                continue
            result = score.compare(arms, k, *items)
            ref = k.rsplit("_", 1)[0] + "_" + reference
            effect = old.summary((arms[ref] - y) ** 2 - (arms[k] - y) ** 2, t, phase)
            rows[k] = result | doc["costs"][k] | {"reference": ref, "paired": effect}
    assert rows.keys() == doc["predictions"].keys()
    return {
        "runs": doc["runs"],
        "newTargets": 0,
        "heldTargets": y.size,
        "forecasts": digest(doc),
        "relaxation": doc.get("relaxation"),
        "rows": rows,
        "pass": all(
            rows[trial.swap.key(m) + "_" + primary]["pass"]
            and docs[1112]["proofs"][m]["valid"]
            for m in trial.swap.models
        ),
    }


def report(folder):
    extras = archive()
    return evaluate(folder, extras, extras[-1], "roll", "direction")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
