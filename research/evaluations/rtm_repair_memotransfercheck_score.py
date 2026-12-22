"""R7970. Single exact rechecks on a frozen independent transfer panel."""

import numpy as np
import rtm_repair_memoseparatecheck_score as check
import rtm_repair_memotransfercheck_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "5426637accc12e794bd7133c2363befe9ab811347f6dd4c8e5fe637d53f89c4c"
COMMIT = "5810142649a58b0fc8b1aa1aab0384c785b9bb95"
DEST = src.file(7970, "score")


def fresh(d):
    from rtm_repair_memotransfercheck_first import pairs as first
    from rtm_repair_memotransfercheck_second import pairs as second

    out = np.empty((64, 2, 2), np.int64)
    for t, (name, _, functions, h, b, _, expected) in enumerate((*first(), *second())):
        if name != d["names"][t]:
            raise ValueError("Wrong tool")
        for slot, args in enumerate((h, b)):
            if repr(args) != d["runs"][t, slot, 0]:
                raise ValueError("Wrong intervention")
            for v, fn in enumerate(functions):
                result = fn(*args)
                if (
                    type(result) is not int
                    or result != expected[slot * 2 + v]
                    or repr(result) != d["runs"][t, slot, 1 + v]
                ):
                    raise ValueError("Changed recheck")
                out[t, slot, v] = result
    return out


def outcomes(d, x):
    def replay(first):
        selection = {
            "choice": x["choice"][..., [first, 1, 2, 3, 4]],
            "rates": x["rates"],
            "profile": x["profile"],
        }
        return check.outcomes(d, x, selection)

    main = replay(0)
    other = replay(5)
    np.testing.assert_allclose(main[..., 1:], other[..., 1:], rtol=0, atol=1e-12)
    return np.concatenate((main[..., :5], other[..., :1], main[..., 5:6]), -1)


def summarize(g, raw):
    if g.shape != (2, 16, 5, 17, 7) or not np.isfinite(g).all():
        raise ValueError("Missing transfer outcomes")
    avg = g.mean(2)
    base = avg[..., 0, :1]
    random = base - avg[..., 0, 1:2]
    gain = base - avg[..., 0, 2:6]
    lead = base - np.concatenate(
        (avg[..., [1, 2, 5, 6, 7, 8], 0], avg[..., 8, 4:6]), -1
    )
    ablate = base - avg[..., [9, 14, 15, 16], 0]
    a, b, c, e = map(adjusted, (random, gain, lead, ablate))

    def passed(delta, adj, t):
        return (delta.mean(1) >= t - 1e-12).all(1) & (adj <= 0.05).all(1)

    signal = passed(random, a, 0.005)
    keep = signal & passed(gain, b, 0.005)
    direct = passed(lead, c, 0.02)
    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 3, 2, 120, 4) or not np.isfinite(control).all():
        raise ValueError("Unexpected controls")
    kl = control[..., 1].mean(-1)
    changed = (control[..., 2] != control[..., 3]).mean(-1)
    ok = (
        (control[..., 0] == 0).all((1, 2, 3))
        & (kl <= 0.02).all((1, 2))
        & (changed <= 0.05).all((1, 2))
    )
    return {
        "groups": g,
        "summary": avg.mean(1),
        "vsRandom": random.mean(1),
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "diagnostic": ablate.mean(1),
        "againstRandom": a,
        "adjusted": b,
        "againstDirect": c,
        "againstDiagnostic": e,
        "signal": signal,
        "keep": keep,
        "directPass": direct,
        "kl": kl,
        "changed": changed,
        "preserved": ok,
        "superior": ok & keep & direct,
    }


def report():
    if PINS[7969] != LOCK:
        raise ValueError("Changed transfer policy")
    d = io.load(src.DEST, PINS[7966])
    x = io.load(p.DEST, LOCK)
    returns = fresh(d)
    raw = [
        io.load(src.file(7967 + j, name), PINS[7967 + j])
        for j, name in enumerate(src.MODELS)
    ]
    y = summarize(outcomes(d, x), raw)
    return {
        "run": 7970,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7966, 7967, 7968, 7969)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "policies": (*p.POLICIES, "skip"),
        "layout": "Model, field, rate pair, reader, allocation. Primary minus random, four other allocations, six same-policy controls and two self-allocated ridge controls, neutral and three internal ablations in separate Holm families. Actual returns by tool, slot, version.",
    }, {**y, "returns": returns}


if __name__ == "__main__":
    io.save(DEST, *report())
