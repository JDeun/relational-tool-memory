"""R1534. Paired timing transfer of the registered four-state readout."""

import argparse
import json

import numpy as np
import rtm_age_audit_joint as joint
import rtm_age_audit_trial as trial
import torch

seal = joint.seal
old = trial.score.previous
LOCK = "1b981bfe30148ee0c16fdbb6a223e30969fda081b4f17379ef93b9d16baacc29"


def verify(retrain):
    assert seal.sha(joint.PATH) == LOCK
    saved = joint.b.fresh.read(joint.PATH)
    if retrain:
        replay = joint.run()
        for k in ("source", "targetDigest", "weights", "predictions", "training"):
            assert saved[k] == replay[k]
    items, models, key = seal.load()
    ref = json.loads((seal.root / "rtm-autoresearch-1085-trial.json").read_bytes())
    assert ref["commitment"] == key == saved["source"]
    assert len(saved["predictions"]) == 24
    labels = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["outcomes"][str(v)]["sha256"]
        labels.append(trial.decode(v, item, joint.b.fresh.read(path), key))
    return items, models, ref, saved, labels


def adopted(vs, phases):
    return bool(
        all(
            r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
            for r in vs.values()
        )
        and all(r["n"] > 0 and r["gain"] >= 0 for r in phases.values())
    )


def panel(
    items, models, ref, saved, labels, sl, counts, *, additional=None, candidate="joint"
):
    part = items[sl]
    y, phase = [np.stack(v) for v in zip(*labels[sl], strict=True)]
    valid = np.array([e["matched"] for e in part], bool)
    assert y.shape == (4, 32, 64) and valid.sum() == 64

    def take(x):
        return x[valid].reshape(4, 2, 8, 64)

    targets = take(y)
    direct = {
        k: np.asarray([e["predictions"][k] for e in part])
        for k in part[0]["predictions"]
    }
    shared = {k: take(v) for k, v in direct.items()}
    assert len(shared) == 33
    extra = {}
    predictions = saved["predictions"]
    if additional is not None:
        assert not predictions.keys() & additional.keys()
        predictions = predictions | additional
    for k, v in predictions.items():
        p = np.asarray(v)[sl]
        np.testing.assert_array_equal(p[~valid], direct["ignore"][~valid])
        assert p.min() >= 0 and p.max() <= 1
        extra[k] = take(p)
        if not any(k.startswith(m + "_") for m in models):
            shared[k] = extra[k]
    expected = {"joint": 48, "peak": 63, "contrast": 78}
    assert len(shared) == expected[candidate]
    steps = take(phase)
    full = np.ones_like(steps, bool)
    masks = {k: steps == i for i, k in enumerate(old.NAMES) if i}
    novel = np.asarray([e["data"]["novel"] for e in part], bool).reshape(4, 32)
    masks["novel"] = np.broadcast_to(novel[valid].reshape(4, 2, 8, 1), steps.shape)
    masks["stable"] = np.broadcast_to(
        (np.arange(2) == 1)[None, :, None, None], steps.shape
    )
    result = {}
    for m, rec in models.items():
        assert rec["valid"] and rec["ordinary"]
        disabled, prior = [
            take(np.asarray(rec["predictions"][k])[sl]) for k in ("disabled", "after")
        ]
        controls = shared | {"disabled": disabled, "original": prior}
        own = {
            k.removeprefix(m + "_"): v
            for k, v in extra.items()
            if k.startswith(m + "_")
        }
        p = own.pop(candidate)
        assert not own.keys() & controls.keys()
        controls.update(own)
        loss = (p - targets) ** 2
        err = {k: (v - targets) ** 2 for k, v in controls.items()}
        assert (
            old.compare(err["disabled"] - err["original"], full, counts)
            == ref["tests"][m]["vs"][m + "_disabled"]
        )
        vs = {k: old.compare(v - loss, full, counts) for k, v in err.items()}
        phases = {
            k: old.compare(err["disabled"] - loss, mask, counts)
            for k, mask in masks.items()
        }
        result[m] = {
            "pass": adopted(vs, phases),
            "vs": vs,
            "phases": phases,
            "bestDirect": min(shared, key=lambda k: vs[k]["gain"]),
            "brier": float(loss.mean()),
            "movement": {
                k: float(abs(v - disabled).mean())
                for k, v in ((candidate, p), ("original", prior))
            },
        }
    return result


def run(retrain=False):
    items, models, ref, saved, labels = verify(retrain)
    counts = old.draws()
    panels = {
        k: panel(items, models, ref["panels"][k], saved, labels, sl, counts)
        for k, sl in (("usual", slice(4)), ("shifted", slice(4, 8)))
    }
    passed = {m: all(p[m]["pass"] for p in panels.values()) for m in models}
    return {
        "run": 1534,
        "newTargets": 0,
        "forecasts": LOCK,
        "source": saved["source"],
        "panels": panels,
        "passed": passed,
        "pass": all(passed.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    torch.set_num_threads(1)
    joint.b.decoder.print_report(run(parser.parse_args().retrain))
