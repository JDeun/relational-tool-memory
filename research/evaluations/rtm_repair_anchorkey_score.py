"""R6980. Separate tool resolution from evidence transport and setting accuracy."""

import numpy as np
import rtm_repair_anchorkey_policy as policy
import rtm_repair_anchortrust_score as trust
import rtm_repair_anchorway_score as earlier

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(6980, "score")
LOCK = "1296b950ad406813db4e5daea1277d4c2f877981686da9af2355478e12db885c"
COMMIT = "8a4c14c82f6a64d9f2d94cd3dd4a2ddc8f53bd38"


def weights(mass, h, grid):
    # All previous shifts use the frozen adaptive rule. Last case uses
    # error-free control labels and four pairs with a hard majority.
    rules = np.concatenate([np.repeat(h[:1], 7, axis=0), h[4:5]])
    joint = np.concatenate([mass, mass[1:2]]) / 2
    mix = np.einsum("epn,eng->epg", joint, rules[:, :, None] == grid)
    np.testing.assert_allclose(mix.sum((1, 2)), 1, rtol=0, atol=1e-13)
    return mix


def metrics(p, side, signs, mu, mix):
    # The current intervention fires with marginal probability 2/7 on both paths.
    prob = (signs[0] < 0) @ np.array([3.0, 4.0]) / 7
    np.testing.assert_allclose(prob.mean(1), 2 / 7, rtol=0, atol=1e-14)
    weighted = mix.sum(1)
    hit = trust.ticket(p["choice"], side, signs, mu)
    rate = np.einsum("epg,gpbmt->ebmt", mix, hit)
    correct = 1 - 2 * (np.arange(2)[:, None] != side).astype(int)
    roles = (1 + p["role"] * correct[:, None, None, :, None]) / 2
    zprob = np.array([2.0, 5.0]) / 7
    target = np.einsum("eg,bmgotz,z->ebmt", weighted, roles.mean((4, 5)), zprob) / 2
    u = np.array([-1, 1])[:, None]
    truth = np.stack([np.broadcast_to(u, (2, 2)), u * u.T], axis=-1)
    bits = (p["bits"] == truth[:, None, :, :]).mean((3, 4, 5))
    recovered = np.einsum("eg,bmgtzc,z->ebmtc", weighted, bits, zprob)
    return rate, target, recovered


def screen(rate, target, direct, pair, passed):
    def margin(keep):
        compared = np.concatenate([rate[0, :, :5], direct[0]], axis=1)[..., keep].mean(
            -1
        )
        return compared[:, 0] - compared[:, 1:].max(1)

    gap = margin(np.ones(64, dtype=bool))
    leave = np.stack([margin((pair != i).all(1)) for i in range(8)])

    def diff(x):
        avg = x[0].mean(-1)
        return avg[:, :1] - avg[:, 1:3]

    gain = diff(rate)
    routing = diff(target)
    content = (gain.min(-1) >= 0.005 - 1e-12) & (routing.min(-1) >= 0.02 - 1e-12)
    unique = content & passed & (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "gain": gain,
        "routing": routing,
        "content": content,
        "gap": gap,
        "leave": leave,
        "unique": unique,
    }


def report():
    if PINS[6979] != LOCK:
        raise ValueError("Changed decisions")
    data = io.load(src.old.DEST, PINS[6967])
    pair, side, *_ = src.old.keys()
    np.testing.assert_array_equal(data["pair"], pair)
    law = io.load(trust.echo.DEST, PINS[6926])
    history = io.load(trust.src.DEST, PINS[6973])
    previous = io.load(trust.DEST, PINS[6974])
    clean = io.load(earlier.DEST, PINS[6971])
    direct = np.concatenate(
        [previous["rate"][:, 0, :, 9:13], clean["rate"][None, :, 9:13, 2].mean(3)]
    )
    p = io.load(policy.DEST, LOCK)
    np.testing.assert_array_equal(p["grid"], history["grid"])
    mix = weights(previous["mass"], history["h"], p["grid"])
    rate, target, recovered = metrics(p, side, data["pathSign"], law["mu"], mix)
    out = screen(rate, target, direct, pair, p["passed"])
    return {
        "run": 6980,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6971, 6973, 6974, 6979)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "environments": (*trust.ENV, "cleanHard"),
        "layout": "Environment, model, reader, ticket. Rate for final decision, target for operation selection, bitRate appends u and u*z. Direct is R6974 methods 9-12 or R6971 on cleanHard. Gain and routing are full minus swap and full minus noKey. Exact uses the internal route and is excluded from independent controls.",
    }, {
        "rate": rate,
        "target": target,
        "bitRate": recovered,
        "mix": mix,
        "direct": direct,
        **out,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
