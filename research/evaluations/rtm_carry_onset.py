"""R1582. Change onset priors in the filter without changing any learned scores."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_review as review
import rtm_timing_inputs as timing
import torch

b, root = review.b, review.root
PATH = root / "rtm-autoresearch-1582-onset.json.gz"
LOCK = "4818474969cb35befc61797d78620fbc4b902d20dc405c436463223c3507cf4c"
NAMES = ("review", "transfer", "current", "full", "recent")


def ratios(mix):
    base, schedule = timing.prior.components()
    assert mix.shape == base.shape and (mix >= 0).all() and abs(mix.sum() - 1) < 1e-12
    prior, after = np.einsum("ij,jtc->itc", np.stack((base, mix)), schedule)
    old, new = (
        1 - np.r_[0.0, prior.sum(-1)].cumsum(),
        1 - np.r_[0.0, after.sum(-1)].cumsum(),
    )
    assert old.min() > 0 and new.min() > 0
    return new / old, np.column_stack((np.ones(2), (after / prior).T))


def adjust(none, paths, weights):
    rest, rate = weights
    idle = none * rest[:, None]
    live = paths * rate[None, :, :, None, None]
    mass = idle.sum(-1) + live.sum((1, 2, 3, 4))
    assert mass.min() > 0
    idle /= mass[:, None]
    live /= mass[:, None, None, None, None]
    sizes = live.sum(-1)
    p = sizes.sum(-1).cumsum(-1)
    p[:, :, 1:] -= sizes.sum(-2).cumsum(-1)[:, :, :-1]
    assert p.min() >= -1e-12 and p.sum(1).max() <= 1 + 1e-12
    return idle, live, p.clip(0, 1)


def policies(s, p, old):
    vals, keep = review.policy(p, s)
    transferred = review.policy(old, s)[0][:, 0]
    t = np.arange(len(p))
    diff = (s[..., 1:] - s[..., :1]).transpose(0, 2, 1)
    full = diff[:, None] * (t[:, None] >= t)[:, None, :]
    current = diff[:, None] * (t[:, None] == t)[:, None, :]
    out = np.stack((vals[:, 0], transferred, current, full, vals[:, 1]), axis=1)
    return out, keep


def apply(parts, s):
    none, paths, p, old = parts
    values, keep = policies(s, p, old)
    return review.predict(none, paths, values), keep


def reference(row, mix, s):
    onset = timing.prior.hazards(np.broadcast_to(mix, (len(s), 9)))
    return timing.state.kernel(row, s, onset=onset)[2][..., 1].sum(-1)


def inputs():
    doc = b.fresh.read(timing.timing.PATH)
    assert review.prior.digest(doc) == timing.TIMING
    mix = np.array(doc["fit"]["mixtures"]["prior_timing"])
    return mix, np.array(doc["predictions"]["prior_timing"])


def prepare(folder):
    data, manifest, _, signals, _, hashes = review.trial.raw.inputs()
    mix, baseline = inputs()
    weights = ratios(mix)
    before = b.fresh.read(review.PATH)
    assert review.prior.digest(before) == LOCK
    shape = review.trial.raw.replay.shape
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    ref = np.stack(
        [before["models"][k]["predictions"]["review"] for k in signals]
    ).reshape(s.shape[:-1])
    base = baseline.reshape(12, 32, 64)
    out = np.empty((*s.shape[:-2], len(NAMES), 64))
    errors = np.zeros(5)
    affected = np.zeros(len(s), dtype=int)
    changed = np.zeros((len(s), 2), dtype=int)
    start = perf_counter()
    for i, item in enumerate(data["sets"][4:]):
        v = item["version"]
        factors = timing.state.factors.load(folder, v)
        assert (
            timing.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            none, paths, old = review.spans(row)
            idle, live, p = adjust(none, paths, weights)
            raw = s[:, i, g]
            values, keep = policies(raw, p, old)
            old_v, old_keep = review.policy(old, raw)
            changed += (old_keep ^ keep).sum((1, 3))
            frozen = review.predict(none, paths, old_v[:, 0])
            empty = idle[:, 1] + live[..., 1].sum((1, 2, 3))
            pred = review.predict(idle, live, values)
            out[:, i, g] = pred
            undo = raw.copy()
            undo[:, 31] = 0
            withdrawn = review.predict(idle, live, review.policy(p, undo)[0][:, 0])
            undo[:, 31] = raw[:, 31]
            restored = review.predict(idle, live, review.policy(p, undo)[0][:, 0])
            affected += (abs(withdrawn - pred[:, 0]) > 1e-12).sum(-1)
            errors = np.maximum(
                errors,
                [
                    abs(frozen - ref[:, i, g]).max(),
                    abs(empty - base[i, g]).max(),
                    abs(pred[:, 3] - reference(row, mix, raw)).max(),
                    abs(withdrawn[:, :31] - pred[:, 0, :31]).max(),
                    abs(restored - pred[:, 0]).max(),
                ],
            )
        print(v, perf_counter() - start, errors, flush=True)
    assert (
        errors.max() <= 1e-12
        and affected.min() > 0
        and 0 <= out.min() <= out.max() <= 1
    )
    models = {
        m: {
            "changed": changed[j].tolist(),
            "affected": int(affected[j]),
            "predictions": {
                name: out[j, :, :, h, :].reshape(shape).tolist()
                for h, name in enumerate(NAMES)
            },
        }
        for j, m in enumerate(signals)
    }
    return {
        "run": 1582,
        "models": models,
        "proofs": hashes,
        "timing": timing.TIMING,
        "parent": LOCK,
        "errors": errors.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(
        review.prior.digest(doc),
        {m: (d["changed"], d["affected"]) for m, d in doc["models"].items()},
    )
