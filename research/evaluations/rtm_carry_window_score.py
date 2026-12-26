"""R1571. Score exact four-step replay with paired direct and internal controls."""

import json

import numpy as np
import rtm_carry_expiry_score as prior
import rtm_carry_window as trial

b, root = prior.b, prior.root
OLD = "116c86b122f2dd35f8977a68a7f4f48940d4ea2d586833ada6d1fb0ce8a66292"
LOCK = "5d79f444aa4a8421f4626803000641714e74e92bf6bb97c677a448bcaf8385ca"


def report(folder, proofs, snapshots=None):
    doc = b.fresh.read(trial.PATH)
    assert trial.prior.digest(doc) == LOCK and doc == trial.run(folder)
    path = root / "rtm-autoresearch-1569-expiry.json"
    assert b.decoder.sha256_file(path) == OLD
    records = {}
    assert prior.report(folder, proofs, snapshots=records) == json.loads(
        path.read_bytes()
    )
    rows = {}
    for m, (controls, primary, *args) in records.items():
        assert len(controls) == 104
        for name in ("linear", "bilinear"):
            controls["window_" + name] = np.asarray(doc["predictions"][name])
        assert len(controls) == 106
        p = np.asarray(doc["predictions"][m])
        rows[m] = prior.evaluate(
            p,
            controls,
            *args,
            [primary, "expiry_" + m + "_4", "window_linear", "window_bilinear"],
        )
        controls["window_" + m] = p
    if snapshots is not None:
        snapshots.update(records)
    return {
        "run": 1571,
        "parent": OLD,
        "forecasts": LOCK,
        "heldTargets": 24576,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    prior.main(report)
