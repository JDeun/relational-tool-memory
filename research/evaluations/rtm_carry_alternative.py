"""R1631. Compute one-step information before buying a non-target confirmation."""

import numpy as np
import rtm_carry_factors as factors
import rtm_timing_forecast as timing
import torch

b = timing.b
PATH = timing.root / "rtm-autoresearch-1631-alternative.npz"
POINTS = (1, 2, 3)
NAMES = ("same", "otherFirst", "otherSecond", "uniform", "separate", "causes", "tool")
METRICS = ("normalVsChangeBits", "causeBits", "brierReduction")
MASK = np.arange(16)
REPLY = np.stack(
    [
        np.where(((MASK >> point) & 1) == reply, 0.99, 0.01)
        for point in POINTS
        for reply in (0, 1)
    ]
).reshape(3, 2, 16)


def information(joint):
    total = joint.sum()
    if total <= 0:
        return 0.0
    p = joint / total
    indep = p.sum(0)[None, :] * p.sum(1)[:, None]
    use = p > 0
    return max(0.0, float((p[use] * np.log2(p[use] / indep[use])).sum()))


def value(joint):
    # axes are reply, cause, outcome. No actual reply or actual outcome is used.
    cause = joint.sum(-1)
    pair = joint.sum(1)
    p = pair.sum(-1)
    y = pair[:, 1] / p
    return np.array(
        [information(cause[:, :2]), information(cause), p.prod() * (y[1] - y[0]) ** 2]
    )


def options(mass, point):
    assert point in POINTS and mass.shape == (3, 16)
    replies = (REPLY[:, :, None, :] * mass).reshape(3, 2, 3, 8, 2).sum(-2)
    metrics = np.stack([value(v) for v in replies])
    order = [point - 1] + [p - 1 for p in POINTS if p != point]
    metrics = metrics[order]
    assert metrics[0, 0] <= 1e-12
    win = (metrics >= metrics.max(0) - 1e-12).T
    weights = np.vstack((np.eye(3), np.full(3, 1 / 3), win / win.sum(1, keepdims=True)))
    return replies[order], metrics, weights


def trace(first, prior, rows, ledger, hazards, law):
    """Replay time-varying onsets while retaining all four outcome bits."""
    n = len(rows)
    waiting = first.copy()
    fixed = np.zeros_like(first)
    active = np.zeros((2, n, len(first)))
    temp = np.zeros_like(active[0])
    end = factors.age.hazard(factors.age.baseline(n)[1])
    records = []
    for t, (table, blank, point, reported) in enumerate(rows):
        obs = table.numpy()
        base = blank.numpy()
        span = active[:, :t]
        pred = temp[:t] @ obs
        change = span[0].sum(-1) @ pred
        span *= pred.sum(-1)[None, :, None]
        masses = np.stack(((fixed + waiting) @ obs, change, span[1].sum(0) @ base))
        norm = masses.sum()
        s = 1.0
        fault = base
        if t in ledger:
            assert reported in (0, 1)
            assert not obs[:, ((MASK >> point) & 1) != reported].any()
            replies, metrics, weights = options(masses / norm, point)
            # Only after pricing the three options is the original reply revealed.
            actual = ledger[t]
            s = 0.99 if actual == reported else 0.01
            channel = REPLY[point - 1, actual]
            fault = base * channel
            masses *= channel
            records.append((t, point, replies, metrics, weights))
        total = masses.sum()
        post = masses.reshape(3, 8, 2).sum(1) / total
        np.testing.assert_allclose(post, law[t], rtol=0, atol=1e-11)
        if t in ledger:
            matched = replies[0, actual]
            np.testing.assert_allclose(
                matched / matched.sum(), post, rtol=0, atol=1e-12
            )
        like = obs.sum(-1)
        waiting *= like * s / total
        fixed *= like * s / total
        span[0] *= s / total
        span[1] *= fault.sum(-1) / total
        temp[:t] *= like
        denom = temp[:t].sum(-1, keepdims=True)
        np.divide(temp[:t], denom, out=temp[:t], where=denom > 0)
        move = end[:t][::-1, None]
        fixed += (span * move).sum((0, 1))
        span *= 1 - move
        if t < n - 1:
            active[:, t] = hazards[t, :, None] * waiting
            waiting *= 1 - hazards[t].sum()
            temp[t] = prior
    assert len(records) == 8
    return tuple(map(np.stack, zip(*records, strict=True)))


def prepare():
    data, x = timing.read()
    law = x.numpy().reshape(384, 64, 3, 2)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    hazard = timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    results = []
    for i, v, entry, flags in factors.history.entries(4, 16):
        assert data["sets"][i]["version"] == v
        for initial, rows, ledger in factors.history.states.initial_states(
            weights, entry, i, flags, 2
        ):
            model = factors.history.states.state(initial)
            first = (model.fixed + model.waiting).numpy()
            prior = model.entry.sum(0)[0].numpy()
            results.append(trace(first, prior, rows, ledger, hazard, law[len(results)]))
        assert len(results) == (i - 3) * 32
        print(i, v, len(results), flush=True)
    assert len(results) == 384
    steps, points, replies, metrics, actions = map(np.stack, zip(*results, strict=True))
    expected = actions @ metrics
    return {
        "steps": steps,
        "points": points,
        "replies": replies,
        "metrics": metrics,
        "actions": actions,
        "expected": expected,
        "names": np.array(NAMES),
        "labels": np.array(METRICS),
        "timing": np.array(timing.TRAIN),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    values = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **values)
    with np.load(PATH, allow_pickle=False) as f:
        for key, v in values.items():
            np.testing.assert_array_equal(v, f[key])
    print(b.decoder.sha256_file(PATH))
    e = values["expected"]
    print(e.mean((0, 1)), (e[:, :, 4, 0] > 1e-12).sum(), e[:, :, 0, 0].max())
