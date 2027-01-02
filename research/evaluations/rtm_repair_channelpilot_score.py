"""R7028. Score a forced calibration and its failure when conditions switch."""

import numpy as np
import rtm_repair_channelpilot_policy as src

io, PINS = src.io, src.PINS
LOCK = "379119c28045339b7b0a18882ce0d1a76f4197b6399be23b083e40ef7a05baea"
COMMIT = "afa2b0eba21de7bcab8fa5f04b7d5e7b70445ed2"
DEST = src.file(7028, "score")
RULES = ("prior", "marker", "forced", "switched", "informed", "defer")


def conditional(p):
    used = (p["sequence"] >= 0).sum(-1)
    mass = p["mass"]
    grid = p["grid"]
    joint = np.einsum("wdn,png->wpdg", mass, p["h"][..., None] == grid)
    np.testing.assert_allclose(joint.sum((2, 3)), 1, atol=1e-14, rtol=0)
    sign = np.array([1, -1])[:, None]
    brier = (joint * ((grid - sign) / 2) ** 2).sum((2, 3))
    accuracy = (joint * (1 + np.sign(grid) * sign) / 2).sum((2, 3))
    calls = 4 * np.einsum("wdn,pn->wp", mass, used)
    risk = brier + src.FEE * calls
    pi = p["posterior"]
    np.testing.assert_allclose(
        pi * risk[0] + (1 - pi) * risk[1], p["value"], atol=1e-12, rtol=0
    )
    return {
        "joint": joint,
        "brier": brier,
        "pathRate": accuracy,
        "calls": calls,
        "risk": risk,
    }


def mixture(p, metrics):
    # Policy 0 (= B) always defers. Policy 2 (= A) knows A.
    if (p["sequence"][0] != -1).any() or p["h"][0].any():
        raise ValueError("Cannot substitute B for deferral")
    weights = np.zeros((2, 6, 12))
    weights[:, :2, 1] = 1
    weights[:, 2, 3:] = p["pilot"]
    weights[:, 3, 3:] = p["pilot"][::-1]
    weights[[0, 1], 4, [2, 0]] = 1
    weights[:, 5, 0] = 1
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-14, rtol=0)
    out = {"weights": weights}
    for key in ("brier", "pathRate", "calls", "rate"):
        out["mix" + key[0].upper() + key[1:]] = np.einsum(
            "wrp,wp...->wr...", weights, metrics[key]
        )
    out["mixCalls"] += np.array([0, 1, 1, 1, 0, 0]) * 4 * src.N / src.HORIZON
    risk = out["mixBrier"] + src.FEE * out["mixCalls"]
    baseline, _, steady, swapped = risk.mean(0)[:4]
    if swapped <= steady:
        raise ValueError("Expected a worse risk after channel reversal")
    out.update(
        mixRisk=risk,
        breakEven=np.asarray((baseline - steady) / (swapped - steady)),
        riskGain=np.asarray(baseline - steady),
        useful=np.asarray(baseline - steady >= 0.01 - 1e-12),
    )
    return out


def compare(rate, pairs, passed):
    def margins(keep):
        mean = rate[..., keep].mean((0, -1))
        value = mean[2, :, 7]
        return np.stack(
            [
                value - mean[0, :, 7],
                value - mean[2, :, 9],
                value - mean[2][:, src.reader.DIRECT].max(-1),
            ]
        )

    delta = margins(np.ones(64, bool))
    leave = np.stack([margins((pairs != j).all(1)) for j in range(8)])
    return {
        "gain": delta[0],
        "blankGap": delta[1],
        "gap": delta[2],
        "leave": leave,
        "settingPass": np.asarray((delta[0] >= 0.005 - 1e-12).all()),
        "unique": passed
        & (delta[1:] >= 0.01 - 1e-12).all(0)
        & (leave[:, 1:] > 1e-12).all((0, 1)),
    }


def report():
    if PINS[7027] != LOCK:
        raise ValueError("Policy changed")
    p = io.load(src.DEST, LOCK)
    data = io.load(src.panel.DEST, PINS[7012])
    base = src.prior.live.old.base
    law = io.load(base.echo.DEST, PINS[6926])
    pair, side, *_ = src.panel.keys()
    hit = base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    out = conditional(p)
    out["rate"] = np.einsum("wpdg,gdbmt->wpbmt", out["joint"], hit)
    out.update(mixture(p, out))
    out.update(compare(out["mixRate"], pair, p["passed"]))
    return {
        "run": 7028,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (6926, 7012, 7027)],
        "methods": src.reader.METHODS,
        "rules": RULES,
        "layout": "True live world A/B, then conditional policy as R7027 or rule for mix fields. Joint adds direction and grid. Rate adds model, reader and ticket. Risk and calls include 32/128 for paid pilots only in mix fields. BreakEven is the probability of switching worlds after the pilot vs using no pilot. Gains are equally weighted across worlds.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
