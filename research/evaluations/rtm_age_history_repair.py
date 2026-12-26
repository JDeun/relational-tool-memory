"""R1160. An audited original distinguishes swap repair from a one-sided overwrite."""

import numpy as np
import rtm_age_history_bit_score as prev
import torch

test = prev.test
swap = prev.bit.swap
audit = swap.audit
I, J = swap.I, swap.J
K = np.arange(len(I))


def repair(observed, idx, original):
    match = (observed == original[:, None]).all(-1)
    assert np.all(match.sum(1) == 1)
    partner = match.argmax(1)
    single = observed.copy()
    single[K, idx] = original
    fixed = single.copy()
    fixed[K, partner] = observed[K, idx]
    return fixed, single


def update(w, x):
    a, b = x[..., 0], x[..., 1]
    likelihood = a[..., None] * (1 - audit.NODES) + b[..., None] * audit.NODES
    weights = w * likelihood.prod(-2)
    return weights / weights.sum(-1, keepdims=True)


def effects(w, first):
    obs = first[swap.INDEX]
    assert len(np.unique(first, axis=0)) == 16
    ref = update(w, first)
    err = float(abs(update(w, obs) - ref).max())
    assert err < 1e-12
    originals = [first[None], obs]
    for position in (I, J):
        corrected, single = repair(obs, position, first[position])
        np.testing.assert_array_equal(corrected, np.broadcast_to(first, obs.shape))
        originals.extend([corrected, single])
    state = audit.replay(w, np.concatenate(originals))[0]
    clean = state[0]
    damaged, left, one, right, two = np.split(state[1:], 5)
    restored = max(float(abs(a - clean).max()) for a in (left, right))
    assert restored < 1e-12
    diffs = [abs(((a - clean) * audit.NODES).sum(1)) for a in (damaged, one, two)]
    return (
        {
            "commute": err,
            "restore": restored,
            "density": float(abs(damaged - clean).max()),
        },
        diffs,
        np.vstack([clean, damaged, left[:1], right[:1]]),
    )


def impact(p, values):
    before, s, t = values
    left, right = p[K, I], p[K, J]
    hit = left + right
    remain = (1 - hit) * before
    return {
        "hit": float(hit.mean()),
        "before": float(before.mean()),
        "single": float((remain + left * s + right * t).mean()),
        "both": float(remain.mean()),
    }


def report():
    plans = test.b.fresh.read(audit.study.archive(None))
    assert test.digest(plans) == audit.stream.DIRECT
    direct = prev.read(None, prev.DIRECT)
    stats = {"pairs": [], "mixed": []}
    checks = []
    for j, (_, _, w, x, _, idx) in enumerate(audit.blocks(plans)):
        check, values, _ = effects(w, x)
        checks.append(check)
        k = "pairs" if idx[0] < 64 else "mixed"
        choices = {n: np.asarray(v["blocks"][j]["table"]) for n, v in direct.items()}
        choices["uniform"] = np.full((120, 16), 1 / 16)
        stats[k].append({n: impact(p, values) for n, p in choices.items()})
    result = {}
    for k, rows in stats.items():
        assert len(rows) == 64
        result[k] = {
            name: {m: float(np.mean([r[name][m] for r in rows])) for m in v}
            for name, v in rows[0].items()
        }
    return {
        "run": 1160,
        "direct": prev.DIRECT,
        "newTargets": 0,
        "trials": 15360,
        "max": {k: max(v[k] for v in checks) for k in checks[0]},
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.b.decoder.print_report(report())
