"""R7007. Score known common reversals and identify the value of fresh checks."""

import numpy as np
import rtm_repair_commonflip_policy as policy
import rtm_repair_livepair_score as live

src = policy.src
io, PINS = policy.io, policy.PINS
LOCK = "4405063f0ae74ae32d58e98113dfeb6a225fac84e09a08cfa7185b6f9cc2cae3"
COMMIT = "6fcbb25d11925857ddb6fef6dc634ffdf3a0d5cf"
DEST = policy.file(7007, "score")


def fresh(c):
    # With no informative answer yet the path posterior has mean zero.
    # A response moves it to +/- 0.9 times the common reliability.
    scale = (1 - 2 * c) ** 2
    gain = 0.9**2 * scale / 7
    after = gain * (1 - 0.9**2) / (1 + 0.9**2)
    cost = 4 * 0.005
    if (after >= cost).any():
        raise ValueError("A second response might be worth buying")
    net = gain - cost
    cutoff = (1 - np.sqrt(7 * cost) / 0.9) / 2
    return {
        "risk": 0.25 - (1 + 3 / 7) * np.maximum(net, 0),
        "calls": np.where(net > 1e-12, 40 / 7, 0),
        "cutoff": np.asarray(cutoff),
        "afterResponse": after,
    }


def mixture(p, obs, base):
    # Simultaneously flipping the six observed signs reverses product order.
    if not np.array_equal(obs[::-1], -obs):
        raise ValueError("Reversal does not map observation rows")
    np.testing.assert_allclose(base[:, ::-1], base[::-1], rtol=0, atol=1e-14)
    c = p["c"][:, None, None]
    mass = (1 - c) * base + c * base[:, ::-1]
    marginal = mass.mean(1)
    discrepancy = abs(marginal - marginal[0]).max(1)
    if discrepancy.max() > 1e-12:
        raise ValueError("Observable marginal reveals the reversal")
    # R6985 breaks the tie in favor of pair 5. Both live checks have
    # the same conditional law, so exchanging them must preserve the mass.
    swapped = base.reshape(2, 81, 3, 3).swapaxes(-2, -1).reshape(2, -1)
    np.testing.assert_array_equal(base, swapped)
    y = np.where(obs[:, 5] != 0, obs[:, 5], obs[:, 4])
    counts = np.einsum("cpn,ny->cpy", mass, y[:, None] == np.arange(-1, 2))
    posterior = (counts[:, 0] - counts[:, 1]) / counts.sum(1)
    np.testing.assert_allclose(posterior, p["h"][:, 0], rtol=0, atol=1e-12)
    joint = np.einsum("cpy,cryg->crpg", counts, p["h"][..., None] == p["grid"]) / 2
    np.testing.assert_allclose(joint.sum((2, 3)), 1.0, rtol=0, atol=1e-12)
    return joint, discrepancy


def compare(rate, pair):
    def margins(keep):
        avg = rate[..., keep].mean(-1)
        gain = avg[:, 0, :, :2] - avg[:, 1:, :, :2].max(1)
        direct = avg[:, 0, :, :2] - avg[:, 0, :, 2:].max(-1, keepdims=True)
        return gain, direct

    gain, direct = margins(np.ones(len(pair), bool))
    leave = np.stack([margins((pair != i).all(1))[1] for i in range(8)])
    k = policy.C.tolist().index(0.3)
    return {
        "gain": gain,
        "direct": direct,
        "leave": leave,
        "improved": (gain[k] >= 0.005 - 1e-12).all(0),
        "unique": ((direct[k] >= 0.01 - 1e-12) & (leave[:, k].min(0) > 1e-12)).all(0),
    }


def report():
    if PINS[7006] != LOCK:
        raise ValueError("Changed trust decisions")
    p = io.load(policy.DEST, LOCK)
    data = io.load(src.DEST, PINS[7000])
    mass = io.load(live.DEST, PINS[6986])["mass"][0]
    obs = io.load(live.src.DEST, PINS[6985])["obs"]
    law = io.load(live.old.base.echo.DEST, PINS[6926])
    joint, err = mixture(p, obs, mass)
    pair, side, *_ = src.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    hit = live.old.base.ticket(p["choice"], side, data["pathSign"], law["mu"])
    rate = np.einsum("crpg,gpbmt->crbmt", joint, hit)
    out = {"rate": rate, "mean": rate.mean(-1), "joint": joint, "marginalError": err}
    out.update(fresh(p["c"]))
    out.update(compare(rate, pair))
    return {
        "run": 7007,
        "registration": policy.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6986, 7000, 7006)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": policy.METHODS,
        "rules": policy.RULES,
        "layout": "Rate by extra flip probability, rule, model, reader, ticket. Gain over the better of unchanged trust and deferral, direct gap to best calibrated non-writing control. Risk and calls concern the separate Brier and observation cost objective with fresh pairs only.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
