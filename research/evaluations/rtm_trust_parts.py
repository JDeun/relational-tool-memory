"""R1261. Separate state belief from within-state forecasts after confirming."""

import json

import numpy as np
import rtm_trust_stage_holdout as hold
import torch

stage = hold.stage
trial, score, b, digest, root = (
    stage.trial,
    stage.score,
    stage.b,
    stage.digest,
    stage.root,
)
PATH = root / "rtm-autoresearch-1261-parts.json.gz"
SOURCE = "9caeb1a0e0226492dd3f796af37a0993c5f4b932e2f02d02209fbb0bf6f06a45"
PRIMARY = "sequence_state_back"


def load():
    doc = b.fresh.read(trial.choice.PATH)
    original = b.fresh.read(trial.plan.PATH)
    raw = b.fresh.read(trial.signed.PATH)
    paths = b.fresh.read(trial.PATH)
    plan = json.loads(hold.PATH.read_bytes())
    assert digest(doc) == paths["choices"] == trial.signed.LOCK == raw["choices"]
    assert digest(original) == doc["source"] == trial.choice.old.LOCK
    assert digest(paths) == score.LOCK == plan["source"]
    assert digest(raw) == paths["observations"] == trial.LOCK
    assert digest(plan) == SOURCE
    return doc, original, raw, paths, plan


def choices(doc, plan):
    x = {k: np.array([r[k] for r in doc["entries"]]) for k in ("risk", "value")}
    idx = {
        k: np.array([r["pick"][k] for r in doc["entries"]])
        for k in ("conflict", "risk_25")
    }
    for key in ("sequence", "switch"):
        ix = np.full(128, -1)
        for k, block in enumerate(plan["folds"]):
            mask = hold.FAMILY == k
            rules = block[key]["rules"]
            chosen = hold.choose(hold.subset(x, mask), rules)
            assert chosen == block[key]["held"]
            ix[mask] = chosen
        assert 0 <= ix.min() and ix.max() < 8
        idx[key] = ix
    return idx


def joint(j):
    assert np.isfinite(j).all() and j.min() >= 0
    mass = j.sum(-1, keepdims=True)
    np.testing.assert_allclose(mass.sum(-2), 1, rtol=0, atol=1e-12)
    return mass, np.divide(j, mass, out=np.zeros_like(j), where=mass > 0)


def split(old, new, steps):
    # Within each path the confirmation is observed at 'steps'.
    assert old.shape == new.shape and old.shape[-2:] == (4, 2)
    time = np.arange(old.shape[1])[None, :]
    before = time < steps[:, None]
    np.testing.assert_array_equal(old[before], new[before])
    p, a = joint(old)
    q, c = joint(new)
    np.testing.assert_array_equal(p > 0, q > 0)
    w = (q[..., 3, 0] * (time > steps[:, None]))[..., None, None]
    arms = {
        "state": q * a,
        "within": p * c,
        "state_back": ((1 - w) * q + w * p) * c,
        "within_back": q * ((1 - w) * c + w * a),
        "both_back": (1 - w) * new + w * old,
    }
    for key, v in arms.items():
        np.testing.assert_allclose(v[before], old[before], atol=1e-12, rtol=0)
        v[before] = old[before]
        if key.endswith("_back"):
            at = time == steps[:, None]
            np.testing.assert_allclose(v[at], new[at], atol=1e-12, rtol=0)
            v[at] = new[at]
        joint(v)
    return arms


def common(t, steps, answers):
    assert len(steps) == len(answers) == 2
    if min(steps) < t:
        assert steps[0] == steps[1]
        if answers[0] != answers[1]:
            return steps[0]
    return t


def pack(z):
    c, f = np.moveaxis(z[..., 1:3, :].sum(-1), -1, 0)
    r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    return np.stack([z[..., 1].sum(-1), r], -1)


def prepare():
    doc, original, raw, paths, plan = load()
    ix = choices(doc, plan)
    old = np.array([p["active"]["joint"] for p in original["paths"]])
    records = paths["entries"]
    arms = {}
    trace = {}
    for name, idx in ix.items():
        steps = np.array(
            [e["steps"][j] for e, j in zip(doc["entries"], idx, strict=True)]
        )
        answers = np.array(
            [e["answers"][j] for e, j in zip(raw["entries"], idx, strict=True)]
        )
        changed = [e["changed"][j] for e, j in zip(records, idx, strict=True)]
        post = np.array([e["post"][j] for e, j in zip(records, idx, strict=True)])
        variants = {"persist": post}
        if name != "switch":
            variants.update(split(old, post, steps))
        for i, t in enumerate(original["firstDifference"]["active"]):
            sl = slice(2 * i, 2 * i + 2)
            end = common(t, steps[sl], answers[sl])
            for v in variants.values():
                np.testing.assert_allclose(
                    v[2 * i, :end], v[2 * i + 1, :end], rtol=0, atol=1e-10
                )
        for k, v in variants.items():
            arms[name + "_" + k] = pack(v).tolist()
        trace[name] = {
            "indices": idx.tolist(),
            "steps": steps.tolist(),
            "changed": changed,
        }
    return {
        "run": 1261,
        "source": SOURCE,
        "paths": score.LOCK,
        "primary": PRIMARY,
        "trace": trace,
        "arms": arms,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    data = prepare()
    b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(digest(data))
