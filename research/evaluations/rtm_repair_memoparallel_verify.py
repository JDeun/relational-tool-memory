"""R7923. Replay rotating trust weights, profile selection and paired answers."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalc_verify import _individual, _support
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoprecise_verify import _close
from rtm_repair_memorevise_verify import _paired, _vote
from rtm_repair_memorevisebound_verify import _audit, _tails
from rtm_repair_memoreviseorder_verify import _RATES

_PROFILES = np.array([[0.35, 0.10], [0.20, 0.20], [0.10, 0.35]])


def _mix():
    # Counts use a common denominator 20**24 for both sets of 12 audits.
    rows = []
    denom = 20**24
    for a, b in _RATES:
        old, new = _audit(a, 20), _audit(b, 20)
        penalize_old = _tails(new, old)[2]
        penalize_new = _tails(old, new)[2]
        rows.append((penalize_old, denom - penalize_old - penalize_new, penalize_new))
    return np.asarray(rows, dtype=float) / float(denom)


def _training():
    # Build a 16-row block per tool. Reverse the answer masses for each
    # second display, keeping the same source reliabilities for both.
    profiles = np.array([[5, 2], [2, 5], [2, 2], [5, 5]])
    trust = np.empty((4, 64, 16, 2), dtype=int)
    mass = np.empty_like(trust)
    for step, tool in np.ndindex(4, 64):
        e, f = profiles[(tool + step) % 4]
        trust[step, tool] = [e, f]
        for row, (_, h, b, display) in enumerate(np.ndindex(2, 2, 2, 2)):
            for truth in (0, 1):
                u = e if h != truth else 20 - e
                v = f if b != truth else 20 - f
                mass[step, tool, row, truth ^ display] = u * v
    return trust.reshape(4, 1024, 2) / 20, mass.reshape(4, 1024, 2) / 800


def _keys(d):
    runs = np.asarray(d["runs"])
    if runs.shape != (64, 3, 3):
        raise ValueError("Expected two observations and one query")
    key = np.empty((64, 2, 2, 2, 3, 19))
    for i, rows in enumerate(runs):
        old = _individual(rows)
        a, b = np.moveaxis(_support(rows)[:, :, 0], -1, 0)
        parts = np.stack(
            (
                (a - b) / np.maximum(1, a + b),
                np.log1p(a) - np.log1p(b),
                np.sign(a) - np.sign(b),
            ),
            axis=-1,
        )
        channels = np.concatenate((old, parts.reshape(2, 4, 9)), axis=-1)
        for h, k in np.ndindex(2, 2):
            first = channels[h, 0]
            second = channels[k, 1]
            both = channels[k, 2 + int(h != k)]
            key[i, 0, h, k] = [first, second, both]
            key[i, 1, k, h] = [second, first, both]
    paired = np.stack((key, -key), axis=4)
    _close(d["testKey"], paired, "testKey")
    for name in ("Key", "Text"):
        original = d.get("test" + name)
        for slot in ("repaired", "repairedCheck"):
            if slot + name in d:
                clean = np.stack((original[:, :, 0, 0], original[:, :, 1, 1]), axis=2)
                np.testing.assert_array_equal(
                    d[slot + name], clean.reshape(512, *clean.shape[4:])
                )
    return key


def _ridge(d):
    trust, mass = _training()
    _check(
        {k: d[k] for k in ("trainTrust", "trainMass")},
        {"trainTrust": trust, "trainMass": mass},
    )
    train = _values(d["trainKey"], (1024, 3, 19)).reshape(1024, 57)
    # Scale each observation block by the two signed reliabilities in
    # addition to its unscaled copy. The penalty applies to all 171 columns.
    scale = np.concatenate((np.ones((4, 1024, 1)), 1 - 2 * trust), axis=2)
    design = (scale[..., None] * train[:, None, :]).reshape(-1, 171)
    w = mass.reshape(-1, 2)
    factor = np.sqrt(4 * w.sum(1))
    lhs = np.vstack((design * factor[:, None], np.eye(171)))
    rhs = np.r_[4 * (w[:, 0] - w[:, 1]) / factor, np.zeros(171)]
    q, r = np.linalg.qr(lhs, mode="reduced")
    coef = np.linalg.solve(r, q.T @ rhs)
    base, earlier, later = coef.reshape(3, 57)
    folds = np.stack(
        [base + (1 - 2 * e) * earlier + (1 - 2 * f) * later for e, f in _PROFILES]
    )
    key = _keys(d).reshape(64, 2, 2, 2, 57)
    return coef, np.moveaxis(key @ folds.T, -1, 0)


def _trace(r):
    raw = _values(r["logits"], (3, 64, 2, 2, 2, 2, 8, 2))
    primary = raw[..., 0, :]
    clean = np.stack((primary[:, :, :, 0, 0], primary[:, :, :, 1, 1]), axis=3)
    for k, expected in (
        ("live", primary),
        ("restored", clean),
        ("restoredCheck", clean),
    ):
        shape = expected.shape if k == "live" else (3, 512, 2)
        value = _values(r[k], shape).reshape(expected.shape)
        np.testing.assert_allclose(value, expected, atol=0.003, rtol=0, err_msg=k)
        np.testing.assert_array_equal(
            _vote(_paired(value[..., None, :])),
            _vote(_paired(expected[..., None, :])),
            err_msg=k,
        )
    return _paired(raw)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    if "profiles" in d:
        np.testing.assert_array_equal(d["profiles"], _PROFILES)
    coef, ridge = _ridge(d)
    margins = np.empty((2, 3, 64, 2, 2, 2, 9))
    margins[..., :8] = np.stack([_trace(r) for r in raw])
    margins[..., 8] = ridge
    _close(z["margins"], margins, "margins")
    _close(z["coef"], coef, "coef")
    vote = _vote(margins)
    mix = _mix()
    expected = {"vote": vote, "mix": mix, "rates": np.array(_RATES) / 20}
    _check({k: z[k] for k in expected}, expected)
    return vote, mix


def _scores(vote, mix):
    # Signed counts over both true versions. Current errors are independent
    # of which profile the prior audits supply.
    signed = np.zeros((5, 2, 2), dtype=int)
    for i, (e, f) in enumerate(_RATES):
        for t, h, b in np.ndindex(2, 2, 2):
            signed[i, h, b] += (
                (1 - 2 * t) * (e if t != h else 20 - e) * (f if t != b else 20 - f)
            )
    total = vote.reshape(2, 3, 16, 8, 2, 2, 9).sum(3)
    per_profile = 0.5 + np.einsum("mpfhbk,rhb->mpfrk", total, signed) / 12800
    audits = np.einsum("mpfrk,rp->mfrk", per_profile, mix)
    neutral = per_profile[:, 1, :, :, 0:1]
    groups = np.concatenate((audits, neutral), axis=-1)
    return {"groups": groups, "summary": groups.mean((1, 2))}


def _general(raw):
    control = np.stack([_values(r["control"], (3, 2, 120, 4)) for r in raw])
    disabled, divergence, original, forced = np.moveaxis(control, -1, 0)
    kl = divergence.mean(-1)
    changed = np.count_nonzero(original != forced, axis=-1) / 120
    ok = (disabled == 0).all(-1) & (kl <= 0.02) & (changed <= 0.05)
    return {"kl": kl, "changed": changed, "preserved": ok.all((1, 2))}


def verify(d, raw, z, y):
    vote, mix = decisions(d, raw, z)
    result = {**_scores(vote, mix), **_general(raw)}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoparallel_data as src

    sources = (7918, 7919, 7920, 7921, 7922)
    paths = (
        src.DEST,
        src.file(7919, "qwen"),
        src.file(7920, "gemma"),
        src.file(7921, "policy"),
        src.file(7922, "score"),
    )
    d, q, g, z, y = (
        src.io.load(path, src.PINS[n]) for path, n in zip(paths, sources, strict=True)
    )
    result = verify(d, (q, g), z, y)
    meta = {
        "run": 7923,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Recreate training profile rotations and answer masses. Refit the interaction ridge, count audit outcomes, compare live and restored logits, and replay all readers, the neutral profile and general prompts.",
    }
    if save:
        src.io.save(src.file(7923, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
