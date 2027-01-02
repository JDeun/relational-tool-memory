"""R7986. Check held-out write choices, interventions and all forced controls."""

import numpy as np
import rtm_repair_memogatehold_policy as p
from rtm_repair_apimemo_verify import _check
from rtm_repair_memogatelearn_refit import verify_actions
from rtm_repair_memogatelearn_verify import verify as check_groups
from rtm_repair_memoseparaterefresh_verify import _test
from rtm_repair_memotransfercheck_verify import _decisions


def controls(raw):
    kl = np.empty((2, 3, 3, 2))
    top = np.empty_like(kl)
    upper = np.empty((2, 3, 2, 2))
    passed = np.ones(2, dtype=bool)
    for model, r in enumerate(raw):
        for profile, display in np.ndindex(3, 2):
            rows = np.stack(
                [
                    block[profile, display]
                    for block in (r["control"], *r["maskedControl"])
                ]
            )
            if rows.shape != (3, 120, 4):
                raise ValueError("Expected three controls")
            wrong = rows[..., 2] != rows[..., 3]
            divergence = rows[..., 1]
            kl[model, :, profile, display] = divergence.sum(-1) / 120
            top[model, :, profile, display] = wrong.sum(-1) / 120
            upper[model, profile, display] = [
                np.max(divergence, 0).sum() / 120,
                np.count_nonzero(wrong.any(0)) / 120,
            ]
            if (
                np.any(rows[..., 0] != 0)
                or (wrong.sum(-1) > 6).any()
                or (divergence.mean(-1) > 0.02).any()
            ):
                passed[model] = False
    return {
        "kl": kl,
        "changed": top,
        "preserved": passed,
        "maxKL": upper[..., 0],
        "maxChanged": upper[..., 1],
    }


def metrics(g, passed):
    base = g[:, :, :, 0, :1]
    delta = base - g[:, :, :, 0, :]
    full, a, signal = _test(delta[..., 1:2].mean(2), 0.005)
    gain, b, keep = _test(delta[..., 2:7].mean(2), 0.005)
    lead, c, direct = _test(delta[..., 7:].mean(2), 0.02)
    checked = g[:, :, :, 1, :1] - g[:, :, :, 1, 1:2]
    guard, e, _ = _test(checked.mean(2), 0.0)
    keep &= signal & (guard[:, 0] >= -0.01 - 1e-12)
    return {
        "vsFull": full,
        "againstFull": a,
        "signal": signal,
        "gain": gain,
        "adjusted": b,
        "keep": keep,
        "lead": lead,
        "againstDirect": c,
        "directPass": direct,
        "guard": guard,
        "againstChecked": e,
        "superior": keep & direct & passed,
    }


def verify(fitted, d, q, r, x, y):
    np.testing.assert_array_equal(d["gateWeights"], fitted["weights"])
    raw = (q, r)
    _decisions(d, raw, x)
    verify_actions(d, x, fitted["weights"], x["actions"])
    common = check_groups(x, x, y)
    general = controls(raw)
    expected = {
        **common,
        **general,
        **metrics(common["groups"], general["preserved"]),
        "returns": d["runs"][:, :2, 1:].astype(np.int64),
    }
    _check(y, expected)
    return expected


def report(*, save=False):
    s = p.src
    sources = (7978, 7981, 7982, 7983, 7984, 7985)
    paths = (
        p.gate.DEST,
        s.DEST,
        s.file(7982, "qwen"),
        s.file(7983, "gemma"),
        p.DEST,
        s.file(7985, "score"),
    )
    result = verify(
        *(s.io.load(f, s.PINS[n]) for f, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7986,
        "registration": s.REG,
        "sources": [s.PINS[n] for n in sources],
        "layout": "Verify frozen gate weights, masks, interventions, action rates, field comparisons and Holm decisions. Test full, old and recent forced controls and per-prompt bounds.",
    }
    if save:
        s.io.save(s.file(7986, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
