"""R1380. Score teaching with provenance on previously verified blind histories."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_trust_local_teacher as learn
import rtm_trust_share_score as share
import torch

fit, prev, b, digest = learn.fit, learn.previous, learn.b, learn.digest
prior = prev.prior
LOCK = "d1a50d3a04c56cfe85af509726fcf2f19d0d04f6da56e71c1faae28cb011c43d"
HEAD = "4ee08e82640bc33d9bf537fa36fcfcbba06650c7"
TEACHER = "b291e52f637332333a85322b034cfd435b209800ff71ffd44f70939fdfbf0557"
MAIN = "teacher_interaction"


def predictions():
    files = [
        learn.INPUT,
        learn.PATH,
        Path(learn.__file__),
        Path(learn.run.__file__),
        Path(fit.__file__),
        Path(fit.qwen.__file__),
        fit.data.PATH,
    ]
    prior.trial.verify.publication(files, HEAD)
    doc = b.fresh.read(learn.PATH)
    assert digest(doc) == LOCK and doc["inputs"] == fit.LOCK
    label = b.fresh.read(learn.INPUT)
    assert digest(label) == doc["teacher"] == doc["network"]["teacher"] == TEACHER
    assert label == learn.prepare()
    features = fit.inputs()
    old, valid = prior.check(features)
    original = b.fresh.read(learn.run.PATH)
    assert digest(original) == prev.LOCK
    last, ok, _ = prev.compare(original, old)
    assert valid and ok
    net = doc["network"]
    for k in ("basis", "scrambledBasis"):
        assert net[k]["basis"] == original[k]["basis"]
    new, clean, diag = prev.compare(net, old)
    for k, arm in doc["arithmetic"].items():

        def read(x, w, kind=k):
            return fit.direct(kind, x, w)

        with redirect_stdout(sys.stderr):
            learned, _ = learn.arm_fit(learn.replace(features, label), read)
        assert all(arm[q] == learned[q] for q in ("loss", "matrix", "pred", "s"))
        new[k] = np.asarray(arm["pred"]).reshape(8, 32, 64)
    assert len(new) == 6
    return old | last | {"teacher_" + k: v for k, v in new.items()}, clean, diag


def robust(arms, y, groups, selection, start, counts):
    ids = share.design(
        [[a - start, b - start] for a, b in groups if start <= a < start + 128]
    )
    chosen = np.asarray(selection).ravel() - start
    assert len(set(chosen)) == 64 and set(chosen) <= set(range(128))
    assert np.isin(ids, chosen).sum(-1).min() == np.isin(ids, chosen).sum(-1).max() == 1
    delta = {}
    candidate = (arms[MAIN] - y) ** 2
    for k, a in arms.items():
        if k == MAIN:
            continue
        gain = (a - y) ** 2 - candidate
        row = share.audit(gain, ids, counts)
        row["fixed"] = float(gain.reshape(128, 64)[chosen].mean())
        delta[k] = row
    return delta


def report():
    learned, valid, diag = predictions()
    refs, y, phase, match = prior.targets()
    arms = learned | refs
    assert len(arms) == 35
    a = json.loads(share.SHARE.read_bytes())
    old = json.loads((fit.data.root / "rtm-autoresearch-1375-share.json").read_bytes())
    sel = json.loads(
        (fit.data.root / "rtm-autoresearch-1376-disjoint.json").read_bytes()
    )
    assert sel["source"] == digest(old) and old["links"] == digest(a)
    groups = a["trials"]["1347"]["components"]
    counts = prior.archive.old.draws()
    pairs = share.draws()
    result = {}
    for k, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        z = {j: p[sl] for j, p in arms.items()}
        row = prior.evaluate(z, y[sl], phase[sl], match[sl], counts, MAIN)
        extra = robust(z, y[sl], groups, sel["panels"][k]["chosen"], start * 32, pairs)
        assert all(
            abs(row["vs"][r]["gain"] - v["gain"]) < 1e-12 for r, v in extra.items()
        )
        result[k] = row | {"sensitivity": extra}
    return {
        "run": 1380,
        "publication": HEAD,
        "predictions": LOCK,
        "newTargets": 0,
        "heldTargets": 16384,
        "valid": valid,
        "approximation": diag,
        "panels": result,
        "pass": valid and all(v["pass"] for v in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(report())
