"""R7974. Replay accepted tickets as transitions of the two original observations."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterefresh_verify import _test
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _validate(x, b, a):
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = 1 + np.sign(j - i) * (abs(j - i) > 1)
    np.testing.assert_array_equal(x["rates"], np.array(_RATES) / 20)
    np.testing.assert_array_equal(x["profile"], profile)
    np.testing.assert_array_equal(a["error"], np.array(_ERRORS) / 20)
    c, t = x["choice"], a["tickets"]
    if (
        c.shape != (2, 169, 64, 2, 2, 2, 6)
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or c.max() > 2
    ):
        raise ValueError("Invalid original allocation")
    if (
        t.shape != (2, 169, 13, 64, 2, 2, 2, 7, 2)
        or t.dtype != np.int8
        or t.min() < 0
        or t.max() > 2
    ):
        raise ValueError("Invalid accepted tickets")
    # Allocations were made before the third audit. A split accepts or
    # rejects each side separately. Non-split calls may never be halved.
    np.testing.assert_array_equal(t[..., 2, :], 0, err_msg="reject")
    for side, count in enumerate((i, j)):
        old = c[..., 0]
        direct = c[..., 4]
        if side:
            old, direct = 2 - old, 2 - direct
        old, direct = old[:, :, None], direct[:, :, None]
        rows = t[..., side]
        allow = (count[:, None] > np.arange(13))[None, :, :, None, None, None, None]
        np.testing.assert_array_equal(
            rows[..., 1], np.broadcast_to(old, rows[..., 1].shape), err_msg="accept"
        )
        np.testing.assert_array_equal(rows[..., 3], allow * old, err_msg="audit")
        np.testing.assert_array_equal(
            rows[..., 6], allow * direct, err_msg="ridge audit"
        )
        for k, allocated in ((0, old), (4, old), (5, direct)):
            if ((rows[..., k] != 0) & (rows[..., k] != allocated)).any():
                raise ValueError(
                    "Acceptance changed the assigned slot or split a ticket"
                )
        np.testing.assert_array_equal(
            rows[..., 4] * direct, rows[..., 5] * old, err_msg="ridge acceptance"
        )
    v = x["vote"]
    returns = b["returns"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid pre-call votes")
    if returns.shape != (64, 2, 2) or returns.dtype.kind not in "iu":
        raise ValueError("Expected both implementations at both recheck points")
    # A collision changing only the hidden implementation label cannot
    # change a vote or a pre-call acceptance decision.
    same = returns[..., 0] == returns[..., 1]
    for time in (0, 1):
        for block in (
            v[:, :, :, time],
            t.reshape(2, -1, 64, 2, 2, 2, 14)[:, :, :, time],
        ):
            np.testing.assert_array_equal(
                block[:, :, same[:, time], 0],
                block[:, :, same[:, time], 1],
                err_msg="past collision",
            )
            np.testing.assert_array_equal(
                block[:, :, same[:, 1 - time], :, 0],
                block[:, :, same[:, 1 - time], :, 1],
                err_msg="recent collision",
            )
    return profile


def _scores(vote, tickets, profile):
    audit = np.array(
        [[i * j for i in _audit(e, 20) for j in _audit(f, 20)] for e, f in _RATES],
        float,
    ) / float(20**24)
    third = np.array([_audit(q, 20) for q in _ERRORS], float) / float(20**12)
    groups = np.zeros((2, 16, 5, 4, 17, 7))
    acceptance = np.zeros((2, 5, 4, 7))
    e, f = np.array(_RATES).T / 20
    q = np.array(_ERRORS) / 20
    v = vote.reshape(2, 3, 128, 2, 2, 17).astype(float)
    for p in range(3):
        mask = profile == p
        prob = audit[:, mask]
        total = prob.sum(1)[None, :, None, None, None, None, None]
        # Sum integer ticket counts over the three audit outcomes. Retain
        # both original observations until the accepted value replaces one.
        joint = prob[:, None, :, None] * third[None, :, None, :]
        tickets_p = tickets[:, mask].reshape(2, mask.sum() * 13, -1)
        weighted = (joint.reshape(20, -1) @ tickets_p).reshape(
            2, 5, 4, 128, 2, 2, 7, 2
        ) / 2
        decline = total - weighted.sum(-1)
        if decline.min() < -1e-12:
            raise ArithmeticError("Inconsistent accepted mass")
        for truth in (0, 1):

            def law(rate, truth=truth):
                return np.where(np.arange(2) == truth, 1 - rate[:, None], rate[:, None])

            prior = law(e)[:, :, None] * law(f)[:, None, :]
            fresh = law(q)
            # Sum out the overwritten observation, leaving the other one
            # in place. Rejected calls retain the original pair unchanged.
            replace_old = np.einsum("rhb,mrudhbk->mrudbk", prior, weighted[..., 0])
            replace_new = np.einsum("rhb,mrudhbk->mrudhk", prior, weighted[..., 1])
            acceptance += (replace_old + replace_new).sum((3, 4)) / 256
            final = np.einsum("rhb,mrudhbk->mrudhbk", prior, decline)
            final += np.einsum("uh,mrudbk->mrudhbk", fresh, replace_old)
            final += np.einsum("ub,mrudhk->mrudhbk", fresh, replace_new)
            if abs(final.sum((4, 5)) - total[..., 0, 0, :]).max() > 1e-12:
                raise ArithmeticError("Transition did not conserve mass")
            credit = (1 + (1 - 2 * truth) * v[:, p]) / 2
            by_tool = np.einsum("mrudhbk,mdhbj->mdrujk", final, credit)
            groups += by_tool.reshape(2, 16, 8, 5, 4, 17, 7).sum(2) / 16
    np.testing.assert_allclose(acceptance[..., 1], 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(acceptance[..., 2], 0)
    return groups, acceptance


def _summarize(g, acceptance):
    primary = g[..., 0, :1]
    gain, ag, keep = _test((primary - g[..., 0, 1:5]).mean((2, 3)), 0.005)
    alternatives = np.stack(
        [g[..., r, 0] for r in (1, 2, 5, 6, 7, 8)] + [g[..., 8, 5], g[..., 8, 6]], -1
    )
    lead, ad, direct = _test((primary - alternatives).mean((2, 3)), 0.02)
    guard = (g[:, :, :, -1, 0, 0] - g[:, :, :, -1, 0, 2]).mean((1, 2))
    keep &= guard >= -0.01 - 1e-12
    return {
        "groups": g,
        "summary": g.mean((1, 2, 3)),
        "byError": g.mean((1, 2)),
        "acceptance": acceptance,
        "gain": gain,
        "adjusted": ag,
        "guard": guard,
        "keep": keep,
        "lead": lead,
        "againstDirect": ad,
        "directPass": direct,
        "superior": keep & direct,
    }


def verify(x, b, a, y):
    profile = _validate(x, b, a)
    groups, acceptance = _scores(x["vote"], a["tickets"], profile)
    for k in range(4):
        np.testing.assert_allclose(
            groups[:, :, :, k, :, 2],
            b["groups"][..., 6],
            rtol=0,
            atol=1e-12,
            err_msg="original skip",
        )
    np.testing.assert_allclose(
        groups[:, :, :, 0, :, 1],
        b["groups"][..., 0],
        rtol=0,
        atol=1e-12,
        err_msg="exact recheck",
    )
    result = _summarize(groups, acceptance)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memotransferaccept_policy as p

    sources = (7969, 7970, 7972, 7973)
    paths = (
        p.src.file(7969, "policy"),
        p.src.file(7970, "score"),
        p.DEST,
        p.file(7973, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7974,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Check accepted tickets against frozen choices, audit rules and return collisions. Marginalize replaced values to reconstruct paired outcomes, acceptance rates, noisy-source guard and Holm tests.",
    }
    if save:
        p.io.save(p.file(7974, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
