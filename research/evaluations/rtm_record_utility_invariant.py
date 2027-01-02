"""R1033. Invariance of a learned trust decision under binary outcome reversal."""

import argparse
import json

import numpy as np
import rtm_record_utility as task
import torch

b, digest, early, pairs = task.b, task.digest, task.early, task.pairs
PATH = pairs.root / "rtm-autoresearch-1033-forecasts.json.gz"
SOURCE = "f8d0f6fdd8fc892a4a329b29b4d49a082a523a01c86956edd5d12a3011522d83"


def invariant(x):
    z = x.clone()
    z[..., 1:4] = 0
    return z


def reverse(x):
    z = x.clone()
    z[..., 1:4] *= -1
    return z


def prepare():
    doc = b.fresh.read(task.PATH)
    assert digest(doc) == SOURCE
    old = b.fresh.read(early.episode.PATH)
    assert digest(old) == pairs.SOURCE
    row = old["outputs"]["conditional"]
    train, mixed = early.episode.hist.states()
    data = b.fresh.read(pairs.cal.task.data.PATH)
    assert digest(data) == pairs.cal.task.DIGEST
    held = (
        torch.tensor(data["held"]["x"], dtype=torch.float64).reshape(
            2, 4, 8, 2, 64, 2, 4, 2
        )
        * 2
    )
    labels = torch.tensor(data["train"]["y"], dtype=torch.float64).reshape(128, 64)
    lock = b.fresh.read(pairs.cal.PATH)
    assert digest(lock) == task.prior.study.CALIBRATION
    h = torch.tensor(lock["h"], dtype=torch.float64)
    x, u, v, _ = task.features(train, h, row)
    gain = task.benefit(u, v, labels)
    w, loss = task.fit(invariant(x), gain, "utility")
    assert not w[1:4].count_nonzero()
    prior = torch.tensor(doc["controls"]["utility"]["coef"], dtype=torch.float64)
    out, checks = {}, {}
    for k, state in (("pairs", held), ("mixed", mixed)):
        z, _, _, a = task.features(state, h, row)
        p = (invariant(z) @ w).sigmoid()
        alternate = (invariant(reverse(z)) @ w).sigmoid()
        assert torch.equal(p, alternate) and torch.equal(p > 0.5, alternate > 0.5)
        projection = (invariant(z) @ prior).sigmoid()
        original = (z @ prior).sigmoid()
        np.testing.assert_array_equal(
            (a * (original > 0.5)).numpy(), doc["outputs"][k]["utility"]
        )
        checks[k] = {
            "maxDifference": float((p - alternate).abs().max()),
            "priorSwitches": int(
                ((original > 0.5) != ((reverse(z) @ prior).sigmoid() > 0.5)).sum()
            ),
            "changed": int(((original > 0.5) != (p > 0.5)).sum()),
        }
        out[k] = {
            "invariant": (a * (p > 0.5)).tolist(),
            "projected": (a * (projection > 0.5)).tolist(),
            "blend": (a * p).tolist(),
        }
    return {
        "run": 1033,
        "source": SOURCE,
        "outputs": out,
        "checks": checks,
        "coef": w.tolist(),
        "loss": loss,
    }


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    old = b.fresh.read(task.PATH)
    raw = b.fresh.read(early.PATH)
    assert digest(old) == SOURCE and digest(raw) == task.bound.SOURCE
    ref = json.loads((pairs.root / "rtm-autoresearch-1032-utility.json").read_bytes())
    assert ref["forecasts"] == SOURCE
    _, p, w, _, _, y, phase, key = pairs.inputs()
    assert key == early.task.PRIOR
    _, visible = pairs.cal.reuse.paired.gap.visibility(phase)
    decisions = {
        k: raw[k] | old["outputs"][k] | doc["outputs"][k] for k in ("pairs", "mixed")
    }
    early.expand(p, decisions["pairs"])
    for k, v in decisions["pairs"].items():
        w[k] = np.array(v)
        for t in (w[k], p[k]):
            np.testing.assert_allclose(
                t[..., 0, :][~visible], t[..., 1, :][~visible], atol=1e-12, rtol=0
            )
    one = pairs.cal.score.evaluate(p, w, y, phase, "invariant")
    _, mixed = early.episode.existing()
    for k, v in b.fresh.read(early.episode.PATH)["outputs"].items():
        if k != "single":
            mixed[k] = np.asarray(v["tool"])
            mixed[k + "_reuse"] = np.asarray(v["reuse"])
    early.expand(mixed, decisions["mixed"])
    target, state = task.prior.targets()
    two = task.prior.outcome(mixed, target, state, "invariant")
    for name, item in (("pairs", one), ("mixed", two)):
        assert all(item["brier"][k] == v for k, v in ref[name]["brier"].items())
    return {
        "run": 1033,
        "newTargets": 0,
        "heldTargets": 12288,
        "forecasts": digest(doc),
        "checks": doc["checks"],
        "pairs": one,
        "mixed": two,
        "pass": one["pass"] and two["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["checks"])
    else:
        b.decoder.print_report(report())
