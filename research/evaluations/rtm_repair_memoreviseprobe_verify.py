"""R7869. Check dev-only informativeness and replay one source refresh."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes


def _distinguishes(data):
    records = np.asarray(data["runs"])
    if records.shape != (64, 3, 3):
        raise ValueError("Expected two records and one query")
    return records[:, :2, 1] != records[:, :2, 2]


def _ability(dev, train, test):
    # Each development input is seen as the first record once in each
    # implementation. No test output is used to determine the targets.
    features = _values(train, (1024, 3, 19)).reshape(64, 2, 2, 2, 2, 3, 19)
    design = np.ones((256, 20))
    design[:, 1:] = np.abs(features[:, :, :, 0, 0, 0, :].reshape(256, 19))
    response = np.repeat(_distinguishes(dev).ravel(), 2)
    coef = np.linalg.lstsq(
        np.vstack((design, np.eye(20))),
        np.r_[response, np.zeros(20)],
        rcond=None,
    )[0]
    records = _values(test, (64, 2, 2, 2, 2, 3, 19))[..., 0, :2, :]
    return coef, np.clip(coef[0] + np.abs(records) @ coef[1:], 0, 1)


def _prefer(a, b):
    return 0.5 + 0.5 * (a > b + 1e-10) - 0.5 * (b > a + 1e-10)


def _audit(rate):
    # Coefficients of ((20-rate)+rate*t)^12 count audit histories.
    counts = np.array([1], dtype=np.int64)
    for _ in range(12):
        counts = np.convolve(counts, [20 - rate, rate])
    return counts / 20**12


def _older(ability):
    a, b = ability.reshape(-1, 2).T
    old, new = np.indices((13, 13)).reshape(2, -1) + 1
    mass = np.stack([np.outer(_audit(l), _audit(r)).ravel() for l, r in _RATES])
    estimates = _prefer(np.outer(a, old), np.outer(b, new)) @ mass.T
    rates = np.asarray(_RATES) / 20
    out = np.empty((*estimates.shape, 7))
    out[..., 0] = estimates
    out[..., 1] = mass @ _prefer(old, new)
    out[..., 2] = _prefer(a, b)[:, None]
    out[..., 3] = 0.5
    out[..., 4] = 1 - estimates
    out[..., 5] = _prefer(np.outer(a, rates[:, 0]), np.outer(b, rates[:, 1]))
    out[..., 6] = _prefer(rates[:, 0], rates[:, 1])
    return out.reshape(64, 2, 2, 2, 5, 7)


def _scores(d, z, older):
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 15))
    separates = _distinguishes(d)
    rates = np.asarray(_RATES)
    signed = np.zeros((64, 2, 2, 2, 5, 8))
    changed = np.zeros((64, 2, 5, 7))
    # Send each observation's signed probability mass to its state AFTER
    # refreshing the selected slot. The no-check arm retains the original.
    for t, h, b in np.ndindex(2, 2, 2):
        left, right = np.where(np.array([t != h, t != b]), rates, 20 - rates).T
        weight = (left * right)[:, None]
        first = older[:, :, h, b] * weight
        last = weight - first
        sign = 1 - 2 * t
        signed[:, :, t, b, :, :7] += sign * first
        signed[:, :, h, t, :, :7] += sign * last
        signed[:, :, h, b, :, 7] += sign * weight[:, 0]
        if t != h:
            changed += first * separates[:, :, None, None]
        if t != b:
            changed += last * separates[:, ::-1, None, None]
    # 400 observation tickets per truth and order, four tools per family.
    points = np.einsum("mtjhbz,tjhbep->mtezp", v, signed, optimize=True)
    groups = 0.5 + points.reshape(2, 16, 4, 5, 15, 8).sum(2) / 12800
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "changed": changed.reshape(16, 8, 5, 7).sum(1) / 6400,
    }


def verify(dev, d, z, x, y):
    coef, ability = _ability(dev, d["trainKey"], d["testKey"])
    older = _older(ability)
    policy = {"coef": coef, "ability": ability, "older": older}
    _check({k: x[k] for k in policy}, policy)
    result = _scores(d, z, older)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoreviseprobe_policy as p

    sources = (7822, 7858, 7861, 7867, 7868)
    paths = (
        p.dev.DEST,
        p.src.DEST,
        p.src.file(7861, "policy"),
        p.DEST,
        p.file(7868, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7869,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Refit an augmented least-squares model with dev labels only. Recount independent audit histories and route signed observation counts to refreshed states. Check changes of actual values separately.",
    }
    if save:
        p.io.save(p.file(7869, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
