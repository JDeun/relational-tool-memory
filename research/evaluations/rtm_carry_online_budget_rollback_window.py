"""R4939. Bound the benefit of allowing rollback under each observable condition."""

import json

import numpy as np
import rtm_carry_online_budget_trust_envelope as prev
import torch

REG = "5254462429a988867b8d88bdf15d833b95ef7bf5"
LOCK = "fad112b3f7c79330ddf360daab6bfb750aa0a03649161620b36f642957300beb"
old = prev.old
FLAGS = (
    "initial",
    "later",
    "corrected",
    "confirmed",
    "surprising",
    "expected",
    "weakened",
    "remaining",
)
NAMES = ("never", "always", *FLAGS)


def events(doc, t, prob, clock, initial):
    bit = ((doc["flips"] >> 5) & 1).astype(bool)
    e = doc["error"][t]
    a = np.where(bit, e, 1 - e)
    p = np.take_along_axis(prob, clock[:, None, None], axis=-1)[..., 0]
    b = np.where(bit, p, 1 - p)
    return np.stack([np.full_like(bit, initial), bit, a < 0.5, b < a])


def integrate(g, mask):
    return (
        (g.transpose(1, 0, 2, 3).reshape(256, -1, 64) @ mask)
        .reshape(256, 4, 9, -1)
        .transpose(1, 0, 2, 3)
    )


def alternatives(minimum, maximum, rule, conditions, w):
    # Each eligibility condition and its complement partition read decisions.
    allowance = maximum - minimum
    assert allowance.min() > -1e-14
    result = []
    for fixed, change in ((minimum, allowance), (rule, -rule)):
        start = np.einsum("ahpk,hp->ak", fixed, w)
        full = np.einsum("ahpk,hp->ak", fixed + change, w)
        delta = np.einsum("ahpk,bhp->bak", change, conditions * w)
        out = np.concatenate(
            (
                np.stack((start, full)),
                np.stack((start + delta, full - delta), axis=1).reshape(8, 4, -1),
            )
        )
        np.testing.assert_allclose(
            out[2::2] + out[3::2],
            np.broadcast_to(start + full, out[2::2].shape),
            rtol=0,
            atol=1e-14,
        )
        result.append(out)
    return np.stack(result)


def analyze(doc, t, prob, y, masks):
    r, _, _, a, live = prev.study.weights(doc, t, prob)
    u, v = doc["steps"][:, 5] + 2, doc["steps"][:, 6]
    late = (v > u)[:, None, None] & (np.arange(64) >= v[:, None, None])
    keys = []
    cs = []
    for j, env in enumerate(old.ENVS):
        for phase, mask in masks.items():
            area = mask & ((np.arange(256) // 128) == j)[:, None]
            assert area.any()
            cs.append(area / area.sum())
            keys.append(f"{env}/{old.forecast.SCHEDULES[t]}/{phase}")
    cs = np.stack(cs).transpose(1, 2, 0)
    w = doc["prob"][t]
    p = doc["one"][t]
    output = np.zeros((2, len(NAMES), 4, len(keys)))
    stages = []
    for first, area, clock in ((True, live & ~late, u), (False, late, v)):
        fa, fr = [np.take_along_axis(g, clock[:, None, None], axis=-1) for g in (a, r)]
        cond = events(doc, t, prob, clock, first)
        stages.append((cs * area[:, 0, :, None], fa, fr, cond))
    for seed in range(5):
        raw = prev.study.strict.raw.forecasts(doc, t, seed)
        d = np.where(live, np.concatenate((raw[:, 0], raw[0, 6][None])) - p, 0.0)
        for area, fa, fr, cond in stages:
            cross = integrate((y[:, None] - p) * d, area)
            sq = integrate(d * d, area)
            upper = np.maximum(fa, fr)
            bounded = prev.best(cross, sq, np.minimum(fa, fr), upper)
            relaxed = prev.best(cross, sq, np.zeros_like(fa), upper)
            current = prev.gain(cross, sq, fa)
            output += alternatives(bounded, relaxed, current, cond, w) / 5
    return {k: output[..., i].tolist() for i, k in enumerate(keys)}


def report():
    path = prev.study.strict.ROOT / "rtm-autoresearch-4938-trust-envelope.json"
    assert prev.study.strict.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    origin = json.loads(old.value.TRIAL.read_text())
    assert key == origin["seal"] and head == origin["publication"]
    assert {str(k): v for k, v in files.items()} == origin["sources"]
    panels = []
    errors = []
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        prob, _ = old.inputs(i, doc)
        rows = {}
        for t in range(2):
            rows.update(analyze(doc, t, prob[t], y, masks))
        assert len(rows) == 24
        for k, row in rows.items():
            z = np.asarray(row)
            known = np.asarray(ref["panels"][i][k])
            errors.append(float(abs(z[:, 0, :] - known[:, [2, 0]].T).max()))
            assert (z[0, 1] >= -1e-14).all() and (z[0, 1] <= known[:, 4] + 1e-14).all()
            assert abs(z[1, 1]).max() < 1e-14
            assert (z[0] >= z[1] - 1e-14).all()
        panels.append(rows)
    assert max(errors) < 1e-14
    avg = {k: np.mean([p[k] for p in panels], axis=0) for k in panels[0]}
    decision = {}
    for mode, name in enumerate(("upper", "rule")):
        guards = np.stack([z[mode] for k, z in avg.items() if not k.endswith("/all")])
        whole = np.stack([z[mode] for k, z in avg.items() if k.endswith("/all")])
        assert guards.shape == (20, 10, 4) and whole.shape == (4, 10, 4)
        decision[name] = {
            "negative": (guards < (-1e-12 if mode == 0 else 0)).sum(0).tolist(),
            "positive": (whole > 0).sum(0).tolist(),
        }
    return {
        "registration": REG,
        "source": LOCK,
        "run": 4939,
        "arms": prev.ARMS,
        "names": NAMES,
        "order": ["upper", "rule"],
        "maxError": max(errors),
        "panels": panels,
        "means": {k: x.tolist() for k, x in avg.items()},
        "decisions": decision,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
