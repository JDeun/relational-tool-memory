"""R6986. Stress the independence of fresh checks and compare equal budgets."""

import numpy as np
import rtm_repair_anchorage_score as old
import rtm_repair_livepair_policy as src

io, PINS = src.io, src.PINS
LOCK = "f804bc0430be8bf648eae7568b52bb859706e70442d86e08f6074ae9563c885e"
COMMIT = "ee7cef3d8ae6a0f58308977ea895425f8c3e71e3"
DEST = src.file(6986, "score")
ENV = ("design", *("old_" + k for k in old.ENV), "commonFault", "silent", "mirror")


def distributions():
    prior = old.distributions(src.OBS[::9, :4])
    design = 0.6 * prior[0] + 0.2 * prior[4] + 0.2 * prior[6]
    legacy = np.concatenate(
        [design[None], prior, prior[[6, 6]], 0.5 * (prior[6:7] + prior[7:8])]
    )
    new = src.OBS[:9, 4:]
    live = np.repeat(src.likelihood(new, 0.05)[None], 13, axis=0)
    live[10] = src.likelihood(new, 1)
    live[11] = (new == 0).all(1)
    mass = (legacy[:, :, :, None] * live[:, :, None, :]).reshape(13, 2, -1)
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(mass[0] / 2, src.prior(), rtol=0, atol=1e-13)
    # A clean history in one path is identical to a fully inverted history
    # in the opposite path, even when the entire archive has been inspected.
    np.testing.assert_array_equal(prior[7], prior[6, ::-1])
    np.testing.assert_array_equal(legacy[-1, 0], legacy[-1, 1])
    return mass


def evaluate(p, mass, hit):
    order = p["sequence"]
    if not np.isin(order, np.arange(-1, 6)).all():
        raise ValueError("Unknown check")
    used = (order[..., None] == np.arange(6)).sum(-2)
    spent = used @ src.COSTS
    if used.max() > 1 or spent.max() > 8:
        raise ValueError("Repeated or excessive checks")
    out = old.base.evaluate(mass, {**p, "stop": spent // 2}, hit)
    risk = out["brier"] + src.past.COST * out["calls"]
    np.testing.assert_allclose(risk[0, :3], p["value"][:, -1], atol=1e-12, rtol=0)
    inspected = np.einsum("en,rnj->erj", mass.mean(1), used)
    np.testing.assert_allclose(inspected @ src.COSTS, out["calls"], rtol=0, atol=1e-12)
    out.update(risk=risk, inspected=inspected)
    return out


def report():
    if PINS[6985] != LOCK:
        raise ValueError("Changed policies")
    p = io.load(src.DEST, LOCK)
    reads = src.past.trust.old
    pair, side, *_ = reads.src.keys()
    data = io.load(reads.src.DEST, PINS[6967])
    np.testing.assert_array_equal(pair, data["pair"])
    law = io.load(old.base.echo.DEST, PINS[6926])
    passed = np.column_stack(
        [
            io.load(reads.DEST, PINS[6970])["passed"],
            io.load(src.past.keyed.DEST, PINS[6979])["passed"],
        ]
    )
    hit = old.base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    out = evaluate(p, distributions(), hit)
    out.update(old.compare(out["rate"], pair, passed))
    return {
        "run": 6986,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6979, 6985)],
        "environments": ENV,
        "rules": src.RULES,
        "methods": src.past.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R6983 order. Inspected lists archived 0-3 then live 4,5. Costs count two per archive and four per new pair. Risk uses Brier + 0.005 per call. Common fault flips even fresh signs. Mirror mixes clean and reversed histories equally.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
