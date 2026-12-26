"""R1544. Compare a slot exchange to all original predictions and audit the gradient ratio."""

import argparse
import json

import numpy as np
import rtm_age_audit_placement as exp
import rtm_age_audit_write_score as prior
import torch

seal = exp.w.seal


def gradients(doc):
    trace = np.asarray(doc["weights"]["internal"]["trace"])
    a, b = map(float, np.median(trace[:, 1:], axis=0))
    assert a > 0 and b > 0
    return {
        "episode": a,
        "relation": b,
        "ratio": a / b,
        "gap": max(a / b, b / a),
        "meanSignal": {
            k: float(np.abs(doc["signals"][k]).mean()) for k in ("episode", "relation")
        },
    }


def run(lock):
    doc = prior.read(exp.PATH, lock)
    assert doc["parent"] == exp.ORIGINAL and doc["slots"] == [7, 3]
    original = prior.read(exp.w.PATH, exp.ORIGINAL)
    items, models, ref, saved, labels = prior.score.verify(False)
    shared = (
        saved,
        prior.read(prior.r.PATH, prior.contrasts.c.previous.LOCK),
        prior.read(prior.contrasts.c.PATH, prior.contrasts.LOCK),
    )
    assert all(d["source"] == ref["commitment"] for d in shared)
    disabled = prior.verify(doc, items, saved, expected_run=1543)
    np.testing.assert_array_equal(disabled, prior.verify(original, items, saved))
    old = json.loads((seal.root / "rtm-autoresearch-1540-write.json").read_bytes())
    counts = prior.score.old.draws()
    panels = {}
    for name, sl in (("usual", slice(4)), ("shifted", slice(4, 8))):
        prev = prior.panel(
            items, labels, shared, original, models, disabled, counts, sl
        )
        assert prev == old["panels"][name]
        z = prior.panel(
            items, labels, shared, doc, models, disabled, counts, sl, original=original
        )
        assert (
            abs(z["vs"]["original_internal"]["gain"] - (prev["brier"] - z["brier"]))
            < 1e-14
        )
        panels[name] = z
    return {
        "run": 1544,
        "newTargets": 0,
        "forecasts": lock,
        "parent": exp.ORIGINAL,
        "panels": panels,
        "before": gradients(original),
        "after": gradients(doc),
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
