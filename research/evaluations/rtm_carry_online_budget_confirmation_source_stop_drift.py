"""R5701. Is past reliability useful if its magnitude can also change?"""

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_drift_audit as reverse
import rtm_carry_online_budget_confirmation_source_stop_strength as frozen
import torch

source, check, trial, old = frozen.source, frozen.check, frozen.trial, frozen.old
fit, pop = frozen.fit, frozen.pop
REG = "a68c89cc83f0cb541c8d1a7f996aea29790a9d35"
LOCK = "c506b74c6067b4f1ddf9b1b61ef7f61c594d70d7992f074197a38e997d2e49b7"
DEST = check.ROOT / "rtm-autoresearch-5701-confirmation-source-stop_drift.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*frozen.ARMS, "sameTeacherRecent")
MODES = ("same", "independent", "inverted")
GATES = ("misuse", "beatsRecent", "beatsVote", "sameTeacherStop")
RATES = frozen.RATES
LAWS = frozen.LAWS
TOL = 0.0001


def histories(q):
    """P(old hits | current rate) with fair sign and a fixed marginal."""
    q = np.asarray(q)
    if (
        q.ndim != 1
        or len(q) < 2
        or len(q) % 2
        or not (np.diff(q) > 0).all()
        or not ((q > 0) & (q < 1)).all()
        or not np.allclose(q + q[::-1], 1, rtol=0, atol=1e-14)
    ):
        raise ValueError("Expected sorted, symmetric paired rates")
    # Arrange distinct magnitudes in ascending order and pair mirrored signs.
    r = np.sort(abs(q[: len(q) // 2] - 0.5))
    h = (trial.binomial(8, 0.5 + r) + trial.binomial(8, 0.5 - r)) / 2
    rank = abs(q[:, None] - 0.5)
    idx = np.argmin(abs(rank - r), axis=1)
    np.testing.assert_allclose(r[idx], rank[:, 0], rtol=0, atol=1e-14)
    m = np.stack((h[idx], np.broadcast_to(h.mean(0), h[idx].shape), h[::-1][idx]))
    np.testing.assert_allclose(m.sum(-1), 1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        m.mean(1), np.broadcast_to(h.mean(0), (3, 9)), rtol=0, atol=1e-13
    )
    return m


def forward(policy, losses, q):
    # Carry the joint distribution over old and current hits along each
    # policy's own path. Pay once when continuing, never at the horizon.
    q = np.asarray(q)
    h = histories(q)
    if (
        policy.shape != (len(policy), 4, 9, 9, 13)
        or policy.dtype != np.bool_
        or policy[:, :, 8].any()
        or losses.shape != (len(policy), 9, 9, 13, len(q))
        or not np.isfinite(losses).all()
    ):
        raise ValueError("Malformed policy, terminal losses or horizon")
    start = h[..., None] * trial.binomial(4, q)[None, :, None]
    shape = (len(policy), 4, len(MODES), len(q))
    live = np.broadcast_to(start, (*shape, 9, 5))
    total = np.zeros(shape)
    count = np.zeros(shape)
    halted = np.zeros(shape)
    hit = q[:, None, None]
    for d in range(9):
        take = policy[:, :, None, None, d, :, : 5 + d]
        pay = live * take
        done = live - pay
        total += np.einsum(
            "almqij,aijq->almq", done, losses[:, d, :, : 5 + d], optimize=True
        )
        halted += done.sum((-1, -2))
        if d == 8:
            break
        count += pay.sum((-1, -2))
        live = np.zeros((*shape, 9, 6 + d))
        live[..., 1:] += pay * hit
        live[..., :-1] += pay * (1 - hit)
    np.testing.assert_allclose(halted, 1, rtol=0, atol=1e-12)
    return total + count * old.COST[None, :, None, None], count


def terminal(table, vote, recent_vote):
    common = frozen.neutral(table)
    other = pop.utility(table, RATES, ("recent", "mix"))
    v = np.broadcast_to(common, (len(ARMS), *common.shape)).copy()
    for name, x in (
        ("bothRecent", other["recent"]),
        ("vote", vote),
        ("recentVote", recent_vote),
        ("original", other["mix"]),
    ):
        v[ARMS.index(name)] = x
    out = np.zeros((len(ARMS), *trial.MASK.shape, len(RATES)))
    out[:, trial.MASK] = v
    return out


def controls():
    # Change the inputs alone. Remove all old-derived features from the
    # stopping head, preserving labels and train split of the primary.
    with np.load(frozen.RAW) as f:
        policy = f["policy"]
        target = f["targets"][0]
        np.testing.assert_array_equal(target, frozen.teaching(True)[0])
        np.testing.assert_array_equal(f["train"], fit.TRAIN)
        np.testing.assert_array_equal(f["rows"], frozen.ROWS)
    models = []
    for b in range(2):
        x = fit.read(b)[0][5]
        rows = frozen.ROWS
        # All old hit counts must give identical available features.
        index = {tuple(row): i for i, row in enumerate(rows)}
        mask = [index[l, d, 0, j] for l, d, i, j in rows]
        np.testing.assert_array_equal(x, x[mask])
        for seed in frozen.SEEDS:
            m = fit.head.fit(x, target, fit.TRAIN, seed)
            np.testing.assert_allclose(
                m["prediction"], m["prediction"][mask], rtol=0, atol=1e-12
            )
            models.append(m)
    raw = {
        k: np.stack([m[k] for m in models]).reshape(2, 3, *np.shape(models[0][k]))
        for k in models[0]
    }
    actions = fit.policies(raw["prediction"].reshape(6, -1)).reshape(
        2, 3, 1, *policy.shape[3:]
    )
    raw["policy"] = np.concatenate((policy, actions), axis=2)
    raw["agreement"] = ((raw["prediction"] > 0) == (target > 0))[..., ~fit.TRAIN].mean(
        -1
    )
    return raw


def summary(scores):
    # backbone seed law mode arm. Positive gains favor the strength arm.
    mean = frozen.grouped(scores).mean(4).swapaxes(3, 4)
    delta = mean - mean[..., :1]
    recent = delta[..., ARMS.index("bothRecent")]
    direct = delta[..., ARMS.index("recentVote")]
    point = np.stack(
        (
            recent <= -TOL,
            (recent >= TOL) & (direct >= TOL),
            delta[..., ARMS.index("vote")] >= TOL,
            delta[..., -1] >= TOL,
        ),
        axis=-1,
    )
    pairs = np.stack(
        (np.broadcast_to(recent[..., :1], recent[..., 1:].shape), recent[..., 1:]), -1
    )
    cross = pop.crossover(pairs)
    return mean, point, cross


def report():
    torch.set_num_threads(1)
    source.prev.verify(frozen.DEST, LOCK)
    source.prev.verify(frozen.frozen.DEST, pop.local.LOCK)
    _, read = frozen.frozen.load()
    raw = controls()
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = frozen.neutral(direct)
    recent_vote = pop.utility(direct, RATES, ("recent",))["recent"]
    scores = np.empty((2, 3, len(ARMS), 4, len(MODES), len(RATES)))
    depth = np.empty_like(scores)
    audits = np.empty((2, 3, len(LAWS)))
    for b, s in np.ndindex(2, 3):
        cost = terminal(read[b, s, 0], vote, recent_vote)
        policy = raw["policy"][b, s]
        start = 0
        for j, q in enumerate(LAWS):
            end = start + len(q)
            losses = cost[..., start:end]
            x, d = forward(policy, losses, q)
            ref = reverse.audit(policy, losses, q)
            np.testing.assert_allclose(x, ref, rtol=0, atol=1e-10)
            audits[b, s, j] = abs(x - ref).max()
            scores[b, s, ..., start:end] = x
            depth[b, s, ..., start:end] = d
            start = end
        print(old.NAMES[b], s, "audit", audits[b, s].max(), flush=True)
    for i in (3, 7):
        x = scores[:, :, i]
        np.testing.assert_allclose(
            x, np.broadcast_to(x[..., :1, :], x.shape), rtol=0, atol=1e-12
        )
    with np.load(frozen.RAW) as f:
        residual = scores[:, :, :-1, :, 0] - f["scores"].mean(-2)
        np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            depth[:, :, :-1, :, 0], f["depth"].mean(-2), rtol=0, atol=1e-10
        )
    mean, point, cross = summary(scores)
    raw.update(
        scores=scores,
        depth=depth,
        mean=mean,
        point=point,
        crossover=cross,
        audit=audits,
        residual=residual,
        history=np.concatenate([histories(q) for q in LAWS], axis=1),
    )
    doc = {
        "run": 5701,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "gates": GATES,
        "modes": MODES,
        "names": old.NAMES,
        "seeds": frozen.SEEDS,
        "length": frozen.cohort.tool.LENGTH,
        "rates": RATES.tolist(),
        "lawSizes": list(map(len, LAWS)),
        "maxAudit": float(audits.max()),
        "maxResidual": float(abs(residual).max()),
        "mean": mean.tolist(),
        "point": point.tolist(),
        "crossover": cross.tolist(),
        "agreement": raw["agreement"].tolist(),
        "axes": {
            "scores": "backbone seed arm length mode currentRate",
            "depth": "as scores, expected extra checks",
            "history": "mode rate oldHits",
            "mean": "backbone seed law mode arm",
            "point": "backbone seed law mode gate",
            "crossover": "backbone seed law changed mode, fraction changed at tie with bothRecent, -1 if no unique tie",
            "policy": "backbone seed arm length depth oldHits recentHits",
            "prediction": "backbone seed row of R5700, sameTeacherRecent only",
            "agreement": "sameTeacherRecent versus primary teacher, odd depths",
            "residual": "mode same minus R5700 regime average, original nine arms",
            "audit": "maximum forward-backward error by backbone seed law",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "arms",
            "gates",
            "modes",
            "names",
            "seeds",
            "length",
            "rates",
            "lawSizes",
        ),
    )
