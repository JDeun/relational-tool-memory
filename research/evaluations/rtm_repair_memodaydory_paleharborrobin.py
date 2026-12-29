"""Check a calibrated fused layer against an unrestricted output correction."""

import json

import numpy as np
import rtm_repair_memodaydory_ashbayowl as layer
import rtm_repair_memodaydory_beechridgegull as boundary
from rtm_repair_memodaydory_onyxbridgejay import (
    a,
    adjust,
    c,
    calibrate,
    e,
    f,
    g,
    h,
    q,
    s,
)

SEEDS = range(175901001, 175901005)


def shift(raw, parts, change):
    return raw + (parts[0] - parts[1]) * change[:, None]


def trial(seed, k, trained, params, n=2048):
    coef, model = trained
    w, u, _, act, y, x = s.observe(g.job(seed, k, n), model[0])
    idx = np.minimum(act, 2)
    v = f.view(x, model, u)
    adj = adjust(v, params[1])
    line = layer.src.coefficients(w, coef, idx, y)
    o = layer.src.updated(w, w.z.old.sum(0))
    score = layer.fuse(f.channels(adj, model[2]), line)(o)
    result = f.vote(adj.labels, score)
    full = e.channels(x, model, 1)
    r, ref, err = c.validate(full, w, idx, y, coef)
    controls = c.controls(w, idx, y, coef)
    controls["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    pub = e.g.general(x.x)
    base = c.mix(full, controls["independent"])
    output = shift(base, full, r[0] - controls["independent"][0])
    names = np.broadcast_to(np.arange(x.size), ref.shape)

    def answer(raw, boost=params[1]):
        return g.winner(names, q.norm(raw, u, pub, boost))

    direct = q.norm(ref, u, pub, params[1])
    independent = q.norm(base, u, pub, params[3])
    alt = g.winner(names, independent)
    pred, other = boundary.rank(direct, pub, alt)
    _, simple = boundary.rank(independent, pub, pred)
    p = {
        "memory": result,
        "direct": pred,
        "independent": alt,
        "fixed": boundary.gate(pub, alt, other),
        "cross": boundary.gate(pub, pred, simple),
        "output": answer(output),
        "raw": answer(ref, 0),
        "plain": answer(base, 0),
    }
    for key in ("recent", "none", "erase", "reverse"):
        p[key] = answer(c.mix(full, controls[key]))
    masks = boundary.decompose(alt, pred, pub)
    for name, mask in zip(("depart", "return", "rerank"), masks):
        p[name] = np.where(mask, pred, alt)
    err = max(
        err,
        float(np.abs(output - ref).max()),
        float(
            np.abs(f.b.d.norm(score) - np.take_along_axis(direct, v.labels, 1)).max()
        ),
    )
    np.testing.assert_array_equal(result, p["output"])
    assert np.array_equal(alt == pub, p["fixed"] == pub)
    return c.report(
        x,
        p,
        err,
        {
            "route": a.counts(act),
            "split": [int(mask.sum()) for mask in masks]
            + [int((alt != p["fixed"]).sum())],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    params = calibrate(seed, trained, 4096)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
