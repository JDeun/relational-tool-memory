"""R7025. Quantify the cost and fragility of a known outcome on the same channel."""

import numpy as np
import rtm_repair_directionref_policy as src
import rtm_repair_livepair_score as live

io, PINS = src.io, src.PINS
LOCK = "082adf769822f87313d0c1313eb6d6e5c5484c464a2e64f21d4d0e5da527119d"
COMMIT = "9e6dabc20e4223b6782659b9cb269c6d986009fa"
DEST = src.file(7025, "score")


def distributions(obs, c, rho):
    """Enumerate counterfactual outcomes together; individual rules see just two."""
    y, r, a = obs.T
    mass = np.zeros((len(c), len(rho), 2, len(obs)))
    for path, direction in enumerate([1, -1]):
        for flag, weight in [(1, 1 - c), (-1, c)]:

            def prob(s, truth=direction * flag):
                return np.where(s == 0, 15, np.where(s == truth, 19, 1)) / 35

            pair = prob(y) * prob(r)
            marker = np.where(a == flag, 0.95, 0.05)
            other = np.where(a == 1, 0.95, 0.05)
            mix = rho[:, None] * marker + (1 - rho[:, None]) * other
            mass[:, :, path] += weight[:, None, None] * pair * mix / 2
    np.testing.assert_allclose(mass.sum((2, 3)), 1, atol=1e-14, rtol=0)
    return mass


def summary(p):
    mass = distributions(p["obs"], p["c"], p["rho"])
    grid = p["grid"]
    joint = np.einsum("cdpn,crng->cdrpg", mass, p["h"][..., None] == grid)
    np.testing.assert_allclose(joint.sum((3, 4)), 1, atol=1e-13, rtol=0)
    direction = np.array([1, -1])[:, None]
    brier = (joint * ((grid - direction) / 2) ** 2).sum((3, 4))
    accuracy = (joint * (1 + np.sign(grid) * direction) / 2).sum((3, 4))
    risk = brier + p["calls"] * 0.005
    # c=.5. E[D*h] = (4/7)*.81^2*rho and E[h^2] = (4/7)*.81^2.
    boundary = (1 + 7 * 0.04 / 0.81**2) / 2
    return {
        "joint": joint,
        "brier": brier,
        "pathRate": accuracy,
        "risk": risk,
        "cutoff": np.asarray(boundary),
    }


def compare(rate, pair, passed):
    def margins(keep):
        avg = rate[-1, -1][..., keep].mean(-1)
        return np.stack(
            [
                avg[0, :, 7] - avg[1:, :, 7].max(0),
                avg[0, :, 7] - avg[0][:, src.reader.DIRECT].max(-1),
            ]
        )

    gain, gap = margins(np.ones(64, bool))
    leave = np.stack([margins((pair != j).all(1)) for j in range(8)])
    return {
        "gain": gain,
        "gap": gap,
        "leave": leave,
        "unique": passed & (gap >= 0.01 - 1e-12) & (leave[:, 1].min(0) > 1e-12),
    }


def report():
    if PINS[7024] != LOCK:
        raise ValueError("Unfrozen reference probe")
    p = io.load(src.DEST, LOCK)
    data = io.load(src.panel.DEST, PINS[7012])
    law = io.load(live.old.base.echo.DEST, PINS[6926])
    pair, side, *_ = src.panel.keys()
    out = summary(p)
    hit = live.old.base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    rate = np.einsum("cdrpg,gpbmt->cdrbmt", out["joint"], hit)
    out.update(rate=rate, mean=rate.mean(-1))
    out.update(compare(rate, pair, p["passed"]))
    risk = out["risk"][-1, -1]
    out["useful"] = np.asarray(
        (risk[4] - risk[0] >= 0.04 - 1e-12)
        and (out["gain"] >= 0.01 - 1e-12).all()
        and p["passed"].all()
    )
    return {
        "run": 7025,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 7012, 7024)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.reader.METHODS,
        "rules": src.RULES,
        "layout": "c, shared-reference probability, rule, then path and belief for joint, or model, reader and ticket for rate. Cutoff for marker risk below deferral at c=.5. Gain uses reader 7 vs all other acquisition rules. Gap uses best direct reader under the same reference policy.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
