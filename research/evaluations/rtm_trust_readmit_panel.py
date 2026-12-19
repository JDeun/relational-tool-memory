"""R1347–54. Build blinded decisions from unlabelled observation streams."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_readmit as run
import rtm_trust_readmit_fresh as fresh
import torch

blind = run.study
source = blind.tx.trial
panel, b, digest, root = source.panel, source.b, source.digest, source.root
OBS = root / "rtm-autoresearch-1347-observations.json.gz"
PRED = root / "rtm-autoresearch-1347-predictions.json.gz"


def history():
    prev = source.history()
    orig = b.fresh.read(source.PATH)
    assert digest(orig) == blind.LOCK and orig["prior"] == digest(sorted(prev))
    ids = [x for e in orig["entries"] for x in panel.attempts(e)]
    assert len(set(ids)) == len(ids) == 16384 and orig["ids"] == digest(sorted(ids))
    assert prev.isdisjoint(ids) and len(prev) == 160000
    return prev.union(ids)


def predict(data, i, weights, h):
    # The scorer computes the actual provenance stratum only after prediction.
    rows = blind.history(data, i, h, weights)
    x, drift = zip(*rows, strict=True)
    use, ignore, delta = np.moveaxis(np.stack(x), 1, 0)
    use, ignore = use.clip(0, 1), ignore.clip(0, 1)
    assert delta.shape == (32, 64)
    rules = blind.policies(delta)
    q = rules[blind.PRIMARY]
    events = {}
    for k in run.MODES:
        w, e = zip(
            *(run.schedule(row, d, k) for row, d in zip(q, delta, strict=True)),
            strict=True,
        )
        rules[k] = np.stack(w)
        events[k] = list(e)
    assert len(rules) == 13
    pred = {k: (w * use + (1 - w) * ignore).tolist() for k, w in rules.items()}
    return {
        "predictions": pred,
        "events": events,
        "weight": q.tolist(),
        "delta": delta.tolist(),
        "error": max(drift),
    }


def cohort(v, data):
    i = fresh.VERSIONS.index(v)
    entry = {"version": v, "data": data}
    assert len(panel.attempts(entry)) == 2048
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, training = panel.source.learn()
    with fresh.active(v):
        pred = predict(data, i, weights, h[3:4])
        rebuilt = fresh.rep.base.study.collect(weights, data["groups"])
        assert (
            rebuilt["attempts"] == data["attempts"]
            and rebuilt["novel"] == data["novel"]
        )
        np.testing.assert_allclose(
            rebuilt["traces"], data["traces"], rtol=0, atol=1e-10
        )
    return {"version": v, "observations": digest(entry), "training": training, **pred}


def validate(items, prior):
    assert len(prior) == 176384
    assert tuple(x["version"] for x in items) == fresh.VERSIONS
    ids = [x for item in items for x in panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and prior.isdisjoint(ids)
    return digest(sorted(ids))


def gather(folder):
    items = []
    outputs = []
    for v in fresh.VERSIONS:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        item = {"version": v, "data": data}
        pred = b.fresh.read(folder / f"r{v}-blind.json.gz")
        assert pred["version"] == v and pred["observations"] == digest(item)
        items.append(item)
        outputs.append(pred)
    prior = history()
    ids = validate(items, prior)
    obs = {"run": 1347, "prior": digest(sorted(prior)), "ids": ids, "entries": items}
    doc = {
        "run": 1347,
        "observations": digest(obs),
        "primary": run.PRIMARY,
        "entries": outputs,
    }
    return obs, doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=fresh.VERSIONS)
    args = parser.parse_args()
    folder, v = args.folder, args.cohort
    if v:
        doc = cohort(v, b.fresh.read(folder / f"r{v}-unlabelled.json.gz"))
        files = [(folder / f"r{v}-blind.json.gz", doc)]
    else:
        files = list(zip((OBS, PRED), gather(folder), strict=True))
    for path, obj in files:
        if not path.exists():
            b.fresh.write(path, obj)
        assert b.fresh.read(path) == obj
        print(path.name, digest(obj), obj.get("error", ""), flush=True)
