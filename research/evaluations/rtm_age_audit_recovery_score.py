"""R1536. Compare decaying-peak recovery to current-only and frozen readouts."""

import argparse
import json

import numpy as np
import rtm_age_audit_ceiling as bound
import rtm_age_audit_recovery as r
import torch

seal = r.seal
LOCK = "fe4f6c586e4366dbba48c6bf6bcf30b7cfed7e3af173704d3ba0033aa0c4a682"


def run(retrain=False):
    assert seal.sha(r.PATH) == LOCK
    archive = r.j.b.fresh.read(r.PATH)
    assert len(archive["predictions"]) == 24 and archive["parent"] == r.prior.LOCK
    if retrain:
        assert archive == r.run()
    items, models, ref, saved, labels = r.prior.verify(False)
    assert archive["source"] == ref["commitment"]
    previous = json.loads((seal.root / "rtm-autoresearch-1534-joint.json").read_bytes())
    counts = r.prior.old.draws()
    panels = {}
    for k, sl in (("usual", slice(4)), ("shifted", slice(4, 8))):
        args = (items, models, ref["panels"][k], saved, labels, sl, counts)
        prior = r.prior.panel(*args)
        assert prior == previous["panels"][k]
        results = r.prior.panel(
            *args, additional=archive["predictions"], candidate="peak"
        )
        matched = np.asarray([e["matched"] for e in items[sl]], bool)
        y = np.stack([label[0] for label in labels[sl]])[matched]
        times = [c["step"] for e in items[sl] for c in e["choices"]]
        post = np.arange(64)[None, :] >= np.asarray(times)[:, None]
        for m, record in results.items():
            assert len(record["vs"]) == 70
            p = np.asarray(saved["predictions"][m + "_joint"])[sl][matched]
            off = np.asarray(models[m]["predictions"]["disabled"])[sl][matched]
            record["previousRouting"] = bound.ceilings(y, np.stack([off, p]), post)
            g = record["vs"]["disabled"]["gain"] - record["vs"]["joint"]["gain"]
            assert abs(g - prior[m]["vs"]["disabled"]["gain"]) < 1e-14
            record["phaseGainVsPrevious"] = {
                phase: v["gain"] - prior[m]["phases"][phase]["gain"]
                for phase, v in record["phases"].items()
            }
        panels[k] = results
    passed = {m: all(p[m]["pass"] for p in panels.values()) for m in models}
    return {
        "run": 1536,
        "newTargets": 0,
        "forecasts": LOCK,
        "source": archive["source"],
        "panels": panels,
        "passed": passed,
        "pass": all(passed.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    torch.set_num_threads(1)
    r.j.b.decoder.print_report(run(parser.parse_args().retrain))
