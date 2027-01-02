"""Causal, query-orthogonal relation writes that keep ordinary attention reads."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnoriole as a
import torch

b, w, z = a.b, a.w, a.z
SEEDS = range(96101001, 96101005)


def null(x, q):
    norm = q.square().sum(-1, keepdim=True)
    return x - w.outer(q, w.project(x, q) / torch.where(norm > 0, norm, 1.0))


def early(p, x):
    return p.normal + null(x - p.normal, p.q[:, 2])


def late(p, state, normal):
    s, preds, _ = w.tail(p, state)
    return normal + null(s - normal, p.q[:, 3]), preds


def projected(p):
    g = p.beta[:, 2, 2]
    amp = (w.EPS * g * (1 - g))[..., None] * p.innovation
    d = null(w.outer(p.k[:, 2, 2], amp), p.q[:, 2])
    return null(a.transport(p, d), p.q[:, 3])


def assess(system, rng, u, m):
    net, v, obs, event, weights, r, x, y, cue, p = a.inputs(system, rng, u, m)
    base, head = system[:2]
    tables = z.reference(weights, obs, cue, r, system[5])
    source = w.write(p, r)
    standard = w.tail(p, source)[0]
    normal, baseline, _ = w.tail(p, p.normal)
    tables["long"] = b.probs(
        z.evidence(
            standard, normal, cue[..., None] * p.q[:, 3], z.unit_response(p)
        ).numpy()
    )
    write = early(p, source)
    J = projected(p)
    norm = J.square().sum((-2, -1))

    def replay(s):
        final, preds = late(p, s, normal)
        logits = w.patch(base, x, p, s, final) @ head
        score = cue * ((final - normal) * J).sum((-2, -1)) / (norm + 1.0e-12)
        return final, preds, logits, score

    state, pred, logits, score = replay(write)
    for left, right in zip(
        (state, pred, logits, score), replay(write.clone()), strict=True
    ):
        assert torch.equal(left, right)
    off, _, plain, zero = replay(p.normal.clone())
    assert not zero.any() and torch.equal(off, normal)
    errors = [
        float((logits - p.full @ head).abs().max()),
        float((plain - p.full @ head).abs().max()),
        float((score - cue * r * norm / (norm + 1.0e-12)).abs().max()),
    ]
    assert max(errors) < 1e-10
    flips = int((logits.sign() != (p.full @ head).sign()).sum())
    assert not flips
    tables.update(
        orthogonal=b.probs(score.numpy()),
        clone=b.probs(replay(write.clone())[-1].numpy()),
        off=b.probs(zero.numpy()),
        expanded=b.probs((cue * r * norm / (norm + 1.0e-12)).numpy()),
    )
    acts, _logs, out = z.decisions(net, v, event, tables)

    def signs(k):
        return b.c.take(out[k], v.task) >= 0

    for name, ref in (
        ("clone", "orthogonal"),
        ("expanded", "orthogonal"),
        ("off", "remove"),
    ):
        assert np.array_equal(acts[name], acts[ref]) and np.array_equal(
            signs(name), signs(ref)
        )

    def changes(k):
        return int((acts[k] != acts["orthogonal"]).sum())

    counts = [
        flips,
        int((logits[:, -1].sign() == y).sum()),
        changes("off"),
        changes("long"),
        int((norm < 1.0e-12).sum()),
    ]
    counts.extend(
        int(((pred - baseline)[:, j].abs().amax((1, 2)) > 1e-12).sum())
        for j in range(3)
    )
    return {"scores": z.h.grade(v, out, "adapter"), "errors": errors, "counts": counts}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return z.h.report(
        [z.trial(seed, assess) for seed in seeds], seeds, "orthogonal", z.N
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
