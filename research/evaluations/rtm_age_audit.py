"""R1076. One authenticated repair after four replies on intervention copies."""

import numpy as np
import rtm_age_compact as compact
import torch

full = compact.full
b, root, digest = full.b, full.ROOT, full.score.digest
PATH = root / "rtm-autoresearch-1076-choices.json.gz"


def ties(v):
    eligible = v >= np.max(v) - 1e-12
    return eligible / eligible.sum()


def choose(p, w, conflict):
    # Only four arrived positions are competing. p[0] uses all four.
    assert p.shape == w.shape == (5,) and conflict.shape == (4,)
    impact = np.abs(p[0] - p[1:])
    scores = {
        "posterior": w[1:],
        "disagreement": conflict.astype(float),
        "impact": impact,
        "product": w[1:] * impact**2,
        "uniform": np.ones(4),
    }
    return {k: ties(v) for k, v in scores.items()}


def decide(args):
    first, prior, rows, ledger, h = args
    steps = sorted(ledger)[:4]
    t = steps[-1]
    mismatch = np.array([rows[i][3] != ledger[i] for i in steps])
    _, p, w = full.paths(args)
    pick = choose(p[:5, t], w[:5, t], mismatch)
    # All future reply slots share the no-omission likelihood at the cut.
    local = (first, prior, rows[: t + 1], {k: ledger[k] for k in steps}, h)
    _, q, v = full.paths(local)
    np.testing.assert_array_equal(q, p[:5, : t + 1])
    np.testing.assert_allclose(v[1:], w[1:5, : t + 1], rtol=0, atol=1e-12)
    replay = choose(q[:, -1], v[:, -1], mismatch)
    for k in pick:
        np.testing.assert_array_equal(pick[k], replay[k])
    return (p * w).sum(0).clip(0, 1), pick


def intervention(args, ref):
    first, prior, rows, ledger, h = args
    original = ledger.copy()
    steps = sorted(original)[:4]
    t = steps[-1]
    damaged = []
    ballot = []
    gap = 0.0
    for i in steps:
        changed = original.copy()
        changed[i] = 1 - original[i]
        p, a = decide((first, prior, rows, changed, h))
        damaged.append(p)
        ballot.append(a)
        np.testing.assert_allclose(p[:i], ref[:i], atol=1e-12, rtol=0)
        changed[i] = original[i]
        restored = compact.compact((first, prior, rows, changed, h))[0]
        gap = max(gap, float(abs(restored - ref).max()))
        assert gap <= 1e-10 and ledger == original
    return {
        "time": t,
        "steps": steps,
        "gap": gap,
        "damaged": np.stack(damaged).tolist(),
        "decisions": {k: np.stack([d[k] for d in ballot]).tolist() for k in ballot[0]},
    }


def prepare():
    saved = b.fresh.read(full.PATH)
    assert digest(saved) == full.LOCK
    ref = np.asarray(saved["forecasts"]["reassess"])
    out = []
    for j, ((i, g), args) in enumerate(full.cases(range(20))):
        np.testing.assert_array_equal(sorted(args[3]), saved["steps"][j])
        out.append(intervention(args, ref[j]))
        if g == 0:
            print(i, j, flush=True)
    assert len(out) == 192
    return {"run": 1076, "source": full.LOCK, "entries": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
