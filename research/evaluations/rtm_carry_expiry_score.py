"""R1569. Verify frozen forecasts and compare against the full R1105 panel."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_expiry as trial
import torch

prior, b, root = trial.prior, trial.b, trial.root
direct = prior.previous.direct
LOCK = "299c4d1ad36317a52b70ab30e083361d2e089d149f792f3347c25397abd0f3b1"
OLD = "a920dc676df184a7b3096c7097cb604dad88746fa962973f38a2c9f06ebaa188"


def evaluate(p, other, removed, t, y, phase, novel, references):
    assert p.shape == y.shape and all(a.shape == y.shape for a in other.values())
    extra = {k: ((a - y) ** 2).mean((1, 2)) for k, a in other.items()}
    row = direct.compare(p, removed, y, t, phase, novel, extra)
    for panel in row["panels"].values():
        panel["best"] = min(panel["margins"], key=panel["margins"].get)
    return row | {
        "controls": len(other),
        "phaseComparisons": {
            k: direct.phases.gain_groups(
                (p - y) ** 2, (other[k] - y) ** 2, t, direct.phases.phase_masks(phase)
            )
            for k in references
        },
    }


def load(folder, proofs):
    doc = b.fresh.read(trial.PATH)
    assert prior.digest(doc) == LOCK and doc == trial.run(folder)
    path = root / "rtm-autoresearch-1105-internal.json"
    assert b.decoder.sha256_file(path) == OLD
    old = json.loads(path.read_bytes())
    snapshots = {}
    assert (
        old["internal"] == trial.LOCK
        and prior.report(folder, proofs, trial.LOCK, snapshots=snapshots) == old
    )
    for m, (controls, primary, *_) in snapshots.items():
        assert old["models"][m]["valid"] and old["models"][m]["ordinary"]
        assert len(controls) == 95 and primary in controls
        additions = {
            "expiry_" + k: np.asarray(v)
            for k, v in doc["predictions"].items()
            if k.startswith((m + "_", "linear_", "bilinear_"))
        }
        assert len(additions) == 9 and not controls.keys() & additions.keys()
        controls.update(additions)
    return snapshots


def report(folder, proofs, snapshots=None):
    records = load(folder, proofs)
    rows = {}
    for m, (controls, primary, *args) in records.items():
        key = "expiry_" + m + "_4"
        rows[m] = evaluate(
            controls[key],
            {k: v for k, v in controls.items() if k != key},
            *args,
            [primary],
        )
    if snapshots is not None:
        snapshots.update(records)
    return {
        "run": 1569,
        "parent": OLD,
        "forecasts": LOCK,
        "heldTargets": 24576,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


def main(fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--proofs", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fn(args.folder, args.proofs)
    b.decoder.print_report(result)


if __name__ == "__main__":
    main(report)
