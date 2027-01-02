"""R7962. Reconstruct corrected observation and trust distributions jointly."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparate_verify import _scores as _without_check
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _profiles(x):
    def level(i, j):
        return 1 + int(j > i + 1) - int(i > j + 1)

    before = np.empty(169, np.int8)
    after = np.empty((169, 13, 2), np.int8)
    use = np.empty((169, 13), bool)
    for n in range(169):
        i, j = divmod(n, 13)
        before[n] = level(i, j)
        for k in range(13):
            after[n, k] = level(k, j), level(i, k)
            use[n, k] = i > k or j > k
    expected = {
        "profile": before,
        "use": use,
        "rates": np.array(_RATES) / 20,
        "error": np.array(_ERRORS) / 20,
    }
    _check({k: x[k] for k in expected}, expected)
    return {"before": before, "after": after, "use": use}


def _scores(vote, x, a):
    source = np.array(
        [[i * j for i in _audit(e, 20) for j in _audit(f, 20)] for e, f in _RATES],
        float,
    ) / float(20**24)
    check = np.array([_audit(q, 20) for q in _ERRORS], float) / float(20**12)
    joint = source[:, None, :, None] * check[None, :, None, :]
    mix = source @ (a["before"][:, None] == np.arange(3))
    groups = np.zeros((2, 16, 5, 4, 17, 6))
    groups[..., 5] = _without_check(vote, mix)["groups"][:, :, :, None, :]
    calls = joint[:, :, a["use"]].sum(-1)
    tickets = x["choice"].transpose(1, 2, 0, 3, 4, 5, 6, 7)
    votes = vote.reshape(2, 3, 16, 8, 2, 2, 17).astype(float)
    e, f = x["rates"].T
    q = x["error"]
    mass = np.zeros((2, 5, 4, 2, 16, 8, 5))
    for p in range(3):
        # For a given output profile, the two sides usually integrate
        # different sets of audit triples. Route using the original tickets.
        routed = []
        for slot in (0, 1):
            mask = a["use"] & (a["after"][..., slot] == p)
            weight = joint[:, :, mask].reshape(20, -1)
            alloc = tickets[mask].reshape(mask.sum(), -1)
            side = alloc if slot == 0 else 2 - alloc
            w = (weight @ side).reshape(5, 4, 2, 16, 8, 2, 2, 4) / 2
            random = np.broadcast_to(
                weight.sum(1).reshape(5, 4, 1, 1, 1, 1, 1, 1) / 2, w[..., :1].shape
            )
            routed.append(np.concatenate((w, random), axis=-1))
        skip = joint[:, :, ~a["use"] & (a["before"][:, None] == p)].sum(-1)
        for t in (0, 1):

            def law(error, t=t):
                return np.where(np.arange(2) == t, 1 - error[:, None], error[:, None])

            original = law(e)[:, :, None] * law(f)[:, None, :]
            # Sum out the overwritten label, then insert the fresh label.
            retain_b = np.einsum("shb,srmfdhbk->srmfdbk", original, routed[0])
            retain_h = np.einsum("shb,srmfdhbk->srmfdhk", original, routed[1])
            final = np.einsum("rh,srmfdbk->srmfdhbk", law(q), retain_b)
            final += np.einsum("rb,srmfdhk->srmfdhbk", law(q), retain_h)
            final += np.einsum("shb,sr->srhb", original, skip)[
                :, :, None, None, None, :, :, None
            ]
            mass[t] += final.sum((5, 6))
            credit = (1 + (1 - 2 * t) * votes[:, p]) / 2
            groups[..., :5] += np.einsum("srmfdhbp,mfdhbk->mfsrkp", final, credit) / 16
    np.testing.assert_allclose(mass, 1, atol=1e-12, rtol=0)
    return groups, calls


def _test(delta, threshold):
    # Absolute sums pair every sign assignment with its negation.
    rows = delta.transpose(0, 2, 1).reshape(-1, 16)
    sums = rows[:, :1]
    for d in rows[:, 1:].T:
        sums = np.concatenate([sums + d[:, None], sums - d[:, None]], axis=1)
    raw = (abs(sums) >= abs(rows.sum(1, keepdims=True)) - 1e-12).mean(1)
    holm = [
        min(1, max(p * np.count_nonzero(raw >= p) for p in raw if p <= v)) for v in raw
    ]
    mean = delta.mean(1)
    adjusted = np.asarray(holm, dtype=float).reshape(mean.shape)
    passed = ((mean >= threshold - 1e-12) & (adjusted <= 0.05)).all(1)
    return mean, adjusted, passed


def verify(z, x, b, a, y):
    _check(a, _profiles(x))
    g, calls = _scores(z["vote"], x, a)
    np.testing.assert_allclose(calls, b["calls"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(g[..., 5], b["groups"][..., 5], atol=1e-12, rtol=0)
    main = g[..., 0, 0, None]
    update, af, refresh = _test((main - b["groups"][..., 0, :1]).mean((2, 3)), 0.005)
    gain, ag, keep = _test((main - g[..., 0, 1:5]).mean((2, 3)), 0.005)
    alternatives = np.stack(
        [g[..., r, s] for r, s in ((1, 0), (2, 0), (6, 0), (8, 0), (8, 3))], -1
    )
    lead, ad, direct = _test((main - alternatives).mean((2, 3)), 0.02)
    guard = (g[:, :, :, -1, 0, 0] - g[:, :, :, -1, 0, 5]).mean((1, 2))
    refresh &= guard >= -0.01 - 1e-12
    summary = g.mean((1, 2, 3))
    result = {
        "groups": g,
        "summary": summary,
        "overall": g.mean(1),
        "byError": g.mean((1, 2)),
        "calls": calls,
        "guard": guard,
        "vsNone": summary[..., :5] - summary[..., 5:6],
        "update": update,
        "againstFixed": af,
        "refreshPass": refresh,
        "gain": gain,
        "lead": lead,
        "adjusted": ag,
        "againstDirect": ad,
        "keep": keep,
        "directPass": direct,
        "superior": refresh & keep & direct,
    }
    _check(y, result)
    return result


def report(*, save=False):
    import rtm_repair_memoseparaterefresh_policy as p

    sources = (7948, 7954, 7955, 7960, 7961)
    paths = (
        p.src.file(7948, "policy"),
        p.parent.file(7954, "policy"),
        p.parent.file(7955, "score"),
        p.file(7960, "policy"),
        p.file(7961, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7962,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reconstruct corrected slot and trust distributions, check shared calls, all reader scores and three separate families of Holm tests.",
    }
    if save:
        p.io.save(p.file(7962, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
