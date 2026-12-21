"""R6992. Measure transport, selection, and final accuracy separately."""

import numpy as np
import rtm_repair_anchorkey_score as earlier
import rtm_repair_glass_policy as policy
import rtm_repair_livepair_score as live

src = policy.src
io, PINS = src.io, src.PINS
LOCK = "b7d0a3f8ad1a426d2279ba1a7133b47b394af3038cc6dddf987e00b39c5e16e9"
COMMIT = "16100a589bfb60fd7e6d7233181133c893bca9e8"
DEST = src.file(6992, "score")


def evaluate(p, history, mass, side, paths, mu):
    grid = p["grid"]
    np.testing.assert_array_equal(grid, history["grid"])
    table = history["h"][:, :, None] == grid
    joint = np.einsum("epn,rng->erpg", mass, table) / 2
    np.testing.assert_allclose(joint.sum((2, 3)), 1.0, rtol=0, atol=1e-12)
    values = earlier.metrics(p, side, paths, mu, joint.reshape(-1, 2, len(grid)))
    return {
        k: v.reshape(*joint.shape[:2], *v.shape[1:])
        for k, v in zip(("rate", "target", "bitRate"), values, strict=True)
    }


def screen(out, pair, passed):
    def margin(keep):
        average = out["rate"][0, 0][..., keep].mean(-1)
        return average[:, 0] - np.delete(average, [0, 7, 8], axis=1).max(1)

    if pair.shape != (64, 2) or (pair[:, 0] == pair[:, 1]).any():
        raise ValueError("Missing tool pairs")
    gap = margin(np.ones(64, dtype=bool))
    leave = np.stack([margin((pair != i).all(1)) for i in range(8)])
    unique = passed & (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    avg = out["rate"].mean(-1)
    bits = out["bitRate"][0, 0].mean((2, 3))
    gain = bits[:, 0] - bits[:, 1]
    delta = avg[0, 0, :, 0] - avg[0, 0, :, 1]
    promote = (
        passed.all()
        and (gain >= np.array([-0.01, 0.03]) - 1e-12).all()
        and (delta >= -1e-12).all()
    )
    return {
        "mean": avg,
        "gap": gap,
        "leave": leave,
        "unique": unique,
        "gain": gain,
        "delta": delta,
        "transport": np.asarray(promote),
    }


def report():
    if PINS[6991] != LOCK:
        raise ValueError("Decision file changed")
    p = io.load(policy.DEST, LOCK)
    panel = io.load(src.DEST, PINS[6988])
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(pair, panel["pair"])
    history = io.load(policy.live.DEST, PINS[6985])
    mass = io.load(live.DEST, PINS[6986])["mass"]
    law = io.load(live.old.base.echo.DEST, PINS[6926])
    out = evaluate(p, history, mass, side, panel["pathSign"], law["mu"])
    out.update(screen(out, pair, p["passed"]))
    out.update(side=side, lang=lang, version=version)
    return {
        "run": 6992,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6986, 6988, 6991)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "rules": policy.live.RULES,
        "environments": live.ENV,
        "layout": "Environment, rule, model, reader, ticket. Rate is setting accuracy. Target counts correct tool (half for ties); bitRate appends two channels. Exact bits in controls are supplied. Gain and delta compare split to shared on the design mixture with free acquisition. Transport requires both models. Gap excludes the two exact internal-role diagnostics.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
