"""R1538. Paired transfer and simultaneous removals for the intervention contrast."""

import argparse
import json

import numpy as np
import rtm_age_audit_contrast as c
import torch

r = c.previous.r
seal = c.seal
LOCK = "f95d861de5e5d42a090eafbea183dcb38359642a66bbb9d1dc87248f6efeb63d"


def run(retrain=False):
    assert seal.sha(c.PATH) == LOCK and seal.sha(r.PATH) == c.previous.LOCK
    doc = c.j.b.fresh.read(c.PATH)
    recent = c.j.b.fresh.read(r.PATH)
    if retrain:
        assert doc == c.run()
    items, models, ref, saved, labels = r.prior.verify(False)
    assert doc["source"] == recent["source"] == ref["commitment"]
    assert doc["targetDigest"] == saved["targetDigest"]
    assert doc["training"] == saved["training"]
    joined = recent["predictions"] | doc["predictions"]
    assert len(joined) == 48
    last = json.loads((seal.root / "rtm-autoresearch-1536-recovery.json").read_bytes())
    counts = r.prior.old.draws()
    panels = {}
    for k, sl in (("usual", slice(4)), ("shifted", slice(4, 8))):
        args = (items, models, ref["panels"][k], saved, labels, sl, counts)
        old = r.prior.panel(*args, additional=recent["predictions"], candidate="peak")
        results = r.prior.panel(*args, additional=joined, candidate="contrast")
        valid = np.asarray([e["matched"] for e in items[sl]], bool)
        y = np.stack([v[0] for v in labels[sl]])[valid]
        for m, record in results.items():
            prior = last["panels"][k][m]
            assert old[m] == {name: prior[name] for name in old[m]}
            assert len(record["vs"]) == 88
            p = np.asarray(doc["predictions"][m + "_contrast"])[sl][valid]
            masks = {}
            for name, all_masked in doc["masks"][m].items():
                masked = np.asarray(all_masked).reshape(8, 16, 64)[sl].reshape(64, 64)
                assert masked.min() >= 0 and masked.max() <= 1
                gain = (masked - y) ** 2 - (p - y) ** 2
                masks[name] = r.prior.old.compare(
                    gain.reshape(4, 2, 8, 64), np.ones((4, 2, 8, 64), bool), counts
                )
            assert set(masks) == {"removeBefore", "removeAfter"}
            record["vsMasked"] = masks
        panels[k] = results
    passed = {m: all(p[m]["pass"] for p in panels.values()) for m in models}
    return {
        "run": 1538,
        "forecasts": LOCK,
        "newTargets": 0,
        "panels": panels,
        "source": doc["source"],
        "passed": passed,
        "pass": all(passed.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    torch.set_num_threads(1)
    c.j.b.decoder.print_report(run(parser.parse_args().retrain))
