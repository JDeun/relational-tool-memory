"""R7601. Rebuild selective reads from execution features and paired displays."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofeedback_verify import _contrast, _vote
from rtm_repair_memorenew_verify import _MASS, _joint, _plan


def _features(d):
    phi = np.asarray(d["testPhi"], dtype=np.float64)
    if (
        phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[-1]
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid feature layout")
    difference = phi[:, 2, 0] - phi[:, 2, 1]
    return (phi[:, :2] * difference[:, None, None, :]).sum(-1, dtype=np.float64)


def _gate(fit, joint):
    # Marginalize the two future error flags from the full joint law.
    prior = (3 * joint[..., 0, :, :] + joint[..., 1, :, :]).reshape(81, 2, 2)
    faults = np.column_stack((prior[:, 1].sum(-1), prior[:, :, 1].sum(-1)))
    reliability = 1 - 2 * (faults / prior.sum((1, 2))[:, None])
    fallback = _plan(joint)[2][..., 0].reshape(81, 1)
    gate = np.empty((81, 32, 2, 2, 3), np.int8)
    weighted = np.empty(gate.shape[:-1], np.int8)

    def choose(a, b):
        return np.where(
            abs(a) > 2 * abs(b), 3, np.where(abs(b) > 2 * abs(a), 4, fallback)
        )

    for a, b in np.ndindex(2, 2):
        left, right = fit[:, 0, a], fit[:, 1, b]
        first = reliability[:, 0, None] * left
        second = reliability[:, 1, None] * right
        gate[:, :, a, b, 0] = choose(first, second)
        gate[:, :, a, b, 1] = fallback
        gate[:, :, a, b, 2] = choose(left, right)
        weighted[:, :, a, b] = _vote(first + second)
    return gate, weighted


def _actions(fit, raw):
    if len(raw) != 2:
        raise ValueError("Need two readers")
    # Each index selects an adjacent display pair. The request names the
    # function on either mapping, giving eight conditions for each item.
    rows = np.array(
        [
            16 * i + 8 * lang + 6 * alias + slip
            for i, lang, alias, slip in np.ndindex(32, 2, 2, 2)
        ]
    ).reshape(32, 8)
    actions = np.empty((2, 32, 8, 2, 2, 5, 6), np.int8)
    for model, r in enumerate(raw):
        edited = _contrast(r, "logits", (7, 3, 7, 2, 1024, 2))
        base = _contrast(r, "off", (1024, 2))
        pair = edited[..., ::2] - edited[..., 1::2]
        off = base[::2] - base[1::2]
        # Index only the four readers and the unadjusted feedback preference.
        read = _vote(pair[:, :, :4] - off)
        read[:, :, 3] = _vote(pair[:, :, 3])
        full = _vote(pair[:, :, 0])
        for v in (read, full):
            np.testing.assert_array_equal(v[3], v[0])
            np.testing.assert_array_equal(v[0], v[5, ..., ::-1, :])
            np.testing.assert_array_equal(v[1], v[4, ..., ::-1, :])
        for a, b in np.ndindex(2, 2):
            state = 0 if a == b else 1
            left, right = fit[:, 0, a], fit[:, 1, b]
            routes = (
                (state, 0, b, (left + right) / 2),
                (state, 1, b, left),
                (state, 2, b, right),
                (6, 0, a, left),
                (2, 0, b, right),
            )
            for action, (condition, sign, world, direct) in enumerate(routes):
                dest = actions[model, :, :, a, b, action]
                scores = read[condition, sign, :, world]
                dest[..., :4] = scores[:, rows].transpose(1, 2, 0)
                dest[..., 4] = _vote(direct)[:, None]
                dest[..., 5] = full[condition, sign, world][rows]
    return actions


def _integrate(joint, actions, gate, weighted):
    # The eight folds exclude four items each. Count each of the seven
    # held-out appearances of an item before integrating the error flags.
    pooled = actions.sum(axis=2, dtype=np.int64)
    folds = np.arange(32).reshape(4, 8).T
    multiplicity = 8 - np.bincount(folds.ravel(), minlength=32)
    n = int(8 * multiplicity.sum())
    total = np.zeros((2, 2, 14), dtype=np.int64)
    conflict = np.zeros_like(total)
    for a, b in np.ndindex(2, 2):
        values = pooled[:, :, a, b].transpose(1, 2, 3, 0)
        main, audit, fit = np.moveaxis(gate[:, :, a, b], -1, 0)
        columns = (
            (main, 0),
            (audit, 0),
            (fit, 0),
            (3, 0),
            (4, 0),
            (0, 0),
            (main, 1),
            (main, 2),
            (main, 3),
            (main, 4),
            (audit, 4),
            (None, 4),
            (main, 5),
            (audit, 5),
        )
        votes = np.empty((81, 2, 14), dtype=np.int64)
        for index, (choice, method) in enumerate(columns):
            if choice is None:
                selected = 8 * weighted[:, :, a, b, None].astype(np.int64)
            else:
                selected = values[np.arange(32), choice, method]
            votes[:, :, index] = (selected * multiplicity[:, None]).sum(-2)
        for t in (0, 1):
            mass = joint[..., t ^ a, t ^ b].reshape(81, 2)
            points = np.einsum("hs,hmk->msk", mass, n + (1 - 2 * t) * votes)
            total += points
            if a != b:
                conflict += points
    expected = total / (4 * n * _MASS)
    return {
        "expected": expected,
        "conflict": conflict / (4 * n * (_MASS // 100 * 33)),
        "mix": (3 * expected[:, 0] + expected[:, 1]) / 4,
    }


def rebuild(d, raw):
    joint = _joint()
    fit = _features(d)
    gate, weighted = _gate(fit, joint)
    actions = _actions(fit, raw)
    return {"gate": gate, "actions": actions}, _integrate(
        joint, actions, gate, weighted
    )


def verify(d, raw, z, y):
    policy, result = rebuild(d, raw)
    _check({k: z[k] for k in policy}, policy)
    _check({k: y[k] for k in result}, result)
    return result


def statistics(z, y):
    # Rebuild style-level paired scores by summing over observations using
    # the signed probability difference between the two possible truths.
    joint = _joint().reshape(81, 2, 2, 2)
    counts = np.zeros((2, 32, 8, 11), np.int64)
    near = np.zeros((2, 2), np.int64)
    usage = np.zeros((2, 5), np.int64)
    for a, b in np.ndindex(2, 2):
        mass = joint[:, :, a, b]
        other = joint[:, :, 1 - a, 1 - b]
        common = mass + other
        mix = (mass - other) @ np.array([3, 1])
        g = z["gate"][:, :, a, b]
        val = z["values"]
        tiny = (abs(val[:, 0, a]) <= 1e-12) & (abs(val[:, 1, b]) <= 1e-12)
        solo = g[..., 0] >= 3
        near[:, 0] += common.T @ np.broadcast_to(tiny, solo.shape).sum(1)
        near[:, 1] += common.T @ (solo & tiny).sum(1)
        usage += common.T @ (g[..., 0, None] == np.arange(5)).sum(1)

        # Aggregate the five action masses first and project the fixed votes.
        def single(method, arm, g=g, mix=mix, a=a, b=b):
            n = np.einsum("h,hik->ik", mix, g[..., arm, None] == np.arange(5))
            return np.einsum("ik,mijk->mij", n, z["actions"][:, :, :, a, b, :, method])

        base = single(0, 0)
        fixed = [
            mix.sum() * z["actions"][:, :, :, a, b, i, 0].astype(np.int64)
            for i in (3, 4, 0)
        ]
        weighted = (mix @ z["weighted"][:, :, a, b])[None, :, None]
        controls = [
            single(0, 1),
            single(0, 2),
            *fixed,
            *[single(i, 0) for i in (1, 2, 3, 4)],
            single(4, 1),
            weighted,
        ]
        counts += np.stack([base - v for v in controls], axis=-1)
    np.testing.assert_allclose(usage / (64 * _MASS), y["usage"], atol=1e-12, rtol=0)
    denom = 4 * 4 * 256 * _MASS
    np.testing.assert_allclose(
        counts.sum((1, 2)) / denom,
        y["mix"][:, :1] - y["mix"][:, 1:12],
        atol=1e-12,
        rtol=0,
    )
    lang = np.stack([counts[:, :, i : i + 4].sum((1, 2)) for i in (0, 4)], 1)
    np.testing.assert_allclose(lang / (denom // 2), y["language"], atol=1e-12, rtol=0)
    from rtm_repair_memoupdate_score import exact

    style = (counts[:, :16] + counts[:, 16:]).sum(2)
    u = np.apply_along_axis(exact, 1, style)
    ranks = np.argsort(u.ravel())
    pv = np.zeros(22)
    pv[ranks] = np.minimum(
        1, np.maximum.accumulate(u.ravel()[ranks] * np.arange(22, 0, -1))
    )
    adj = pv.reshape(u.shape)
    np.testing.assert_array_equal(adj, y["adjusted"])
    passed = (
        (adj <= 0.05)
        & (lang > 0).all(1)
        & (counts.sum((1, 2)) >= (denom // 200) * np.array([1] * 5 + [4] * 6))
    )
    safe = y["expected"][:, 1, 0] - y["expected"][:, 1, 5] >= -0.005 - 1e-12
    final = y["mix"][:, 12] - y["mix"][:, 13] >= -0.005 - 1e-12
    np.testing.assert_array_equal(y["passed"], passed & (safe & final)[:, None])
    return {"nearZero": near / (64 * _MASS), "recountAdjusted": adj}


def report():
    import rtm_repair_memofit_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7596])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7597)]
    z = io.load(src.file(7599, "policy"), pins[7599])
    y = io.load(src.file(7600, "score"), pins[7600])
    return {
        "run": 7601,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7596, 7601)],
        "layout": "Rebuild the reliability and relevance gates and six readouts for five actions. Recount fourteen methods in both time regimes and conditional on one record error. Verify the family-wise tests and tiny comparisons.",
    }, dict(verify(d, raw, z, y), **statistics(z, y))


if __name__ == "__main__":
    import rtm_repair_memofit_data as src

    src.io.save(src.file(7601, "verify"), *report())
