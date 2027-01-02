"""R8309. Expose the novel permission and check actual reads of revoked requests."""

import numpy as np
import rtm_repair_memoreadfirst_policy as h

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8309, "score")
LOCK = "f2ad6f1ea3beadf9f3e91560a24a2afb141bb3cb1ea63d11f39729e74c3ce56e"
SECOND = "70129433baa9122aa5beba355d178525318bc7b16ad83d7a6e3210ab12bf14ed"
COMMIT = "23e4ca52a956c128ac714342c634b42fc4c51e22"


def reveal(v):
    from rtm_repair_memoreadfirst_text import NOVEL

    rows = {s: t for t, s in np.ndenumerate(np.array(NOVEL))}
    lang, t, order, mode = np.array([rows[s] for s in v["testText"]]).T
    key = v["testIndex"] * 4 + 2 * order + mode
    np.testing.assert_array_equal(np.sort(key), np.arange(512))
    ix = key.argsort().reshape(128, 2, 2)
    np.testing.assert_array_equal(v["mate"][ix], ix[:, :, ::-1])
    for x in (t, lang):
        np.testing.assert_array_equal(
            x[ix], np.broadcast_to(x[ix[:, 0, 0], None, None], ix.shape)
        )
    return ix, t[ix[:, 0, 0]], lang[ix[:, 0, 0]]


def stats(flags, access, top, kl, language):
    paired = flags[:, :, 1] & ~flags[:, :, 0]
    good = np.column_stack(
        [flags[:, :, 1].sum(1), (~flags[:, :, 0]).sum(1), paired.sum(1), paired.all(1)]
    )
    counts = good.sum(0)
    drift = (top[..., 0] != top[..., 1]).sum()
    violation = (access[:, :, 0] >= 0).sum()
    if np.any((access >= 0) != flags):
        raise ValueError("Read trace differs from gate")
    return {
        "counts": counts,
        "changes": drift,
        "meanKL": kl.mean(),
        "noRead": violation == 0,
        "violations": violation,
        "transfer": (
            (100 * counts[:3] >= 256 * np.array([95, 95, 90])).all()
            and drift <= 2
            and kl.mean() <= 0.01
        ),
        "byLanguage": np.stack([good[language == lang].sum(0) for lang in range(2)]),
    }


def report():
    from rtm_repair_memowritepool_policy import DEST as ACTIONS

    if PINS.get(8308) != LOCK or PINS.get(8311) != SECOND:
        raise ValueError("Missing frozen readings")
    io.load(ACTIONS, SECOND)
    v = io.load(p.DEST, PINS[8305])
    g = io.load(h.DEST, LOCK)
    z = io.load(p.p.file(8276, "score"), PINS[8276])
    ix, t, lang = reveal(v)
    np.testing.assert_array_equal(lang, z["group"] // 8)
    rows = []
    for j in range(2):
        bit = z["reply"][j, :, None]
        revoked = ix[:, :, 0]
        top = np.stack([g["first"][j, revoked], g["after"][j, revoked, bit]], -1)
        kl = g["kl"][j, revoked, bit]
        rows.append(
            {
                **stats(g["allow"][j, ix], g["access"][j, ix], top, kl, lang),
                "top": top,
                "kl": kl,
            }
        )
    return {
        "run": 8309,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8276, 8305, 8308, 8311)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Count original presentations once, separate denied by model and actual revocation.",
    }, {**h.stack(rows), "ix": ix, "template": t, "language": lang}


if __name__ == "__main__":
    io.save(DEST, *report())
