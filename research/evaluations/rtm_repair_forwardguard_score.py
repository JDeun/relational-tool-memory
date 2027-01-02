"""R7385. Compute attainable accuracy with and without peer observations."""

import numpy as np
import rtm_repair_forwardguard_policy as p

io, PINS, src, EPS = p.io, p.PINS, p.src, p.EPS
LOCK = "9c9582a0eba47c037981f028af7a8ef6ca810c27789baabf8259cb994d89c802"
COMMIT = "afd05f80df36c077307ef9d8d3cb84b77afd5231"
DEST = p.file(7385, "score")


def branches(index, truth, votes, env):
    a, b, e = env.T
    s = np.maximum(1 - a - b, 0) / 2
    before = np.stack([a, b, s, s], 1)
    check = np.stack([1 - e, e], 1)
    first = before[:, :, None] * check[:, None, :]
    weights = np.stack((first, first[:, [1, 0, 3, 2], ::-1]), axis=1) / 2
    bins = np.eye(8)[index[:, 0]] / 16
    return 0.5 + 0.5 * np.einsum(
        "ewhr,mthrj,wt,tg->megj", weights, votes, truth, bins, optimize=True
    )


def combined(index, truth, f, env, allow):
    v = branches(index, truth, f["votes"], env)
    risk = p.law(env) @ allow

    def adjust(j):
        return v[..., j : j + 1] + risk[None, :, None, :] * (
            v[..., j + 1 : j + 2] - v[..., j : j + 1]
        )

    return np.concatenate((v[..., :4], adjust(3), adjust(5)), -1), risk


def gates(g, passed):
    delta = g[..., 5, None] - g[..., [2, 3, 7, 0]]
    avg = delta.mean((1, 2))
    worst = delta.mean(2).min(1)
    held = (avg[:, None] * 8 - delta.mean(1)) / 7
    ok = (
        passed[:, None]
        & (avg >= np.array([0.01, 0.01, 0.01, 0.03]) - EPS)
        & (held.min(1) > EPS)
    )
    stress = (g[:, 11, :, 5] - g[:, 11, :, 1]).mean(1)
    return {
        "avg": avg,
        "worst": worst,
        "stress": stress,
        "trust": ok[:, :2] & (worst[:, :2] >= -0.01 - EPS),
        "internal": ok[:, 2:],
    }


def evaluate(index, truth, f):
    env = p.environments()
    a, b, e = env.T
    g, risk = combined(index, truth, f, env, f["allow"])
    fixed = a + (1 - a - b) * (1 - e)
    gains = b * (1 - e) - a * e
    upper = fixed + risk[:, 0] * gains
    known = fixed + np.maximum(gains, 0)
    solo = np.array(fixed.mean() + max(gains.mean(), 0))
    return {
        "groups": g,
        "allow": f["allow"],
        "risk": risk,
        "bound": upper,
        "known": known,
        "solo": solo,
        **gates(g, f["passed"]),
    }


def inputs():
    if LOCK != PINS[7384]:
        raise ValueError("Policy changed")
    d = io.load(src.DEST, PINS[7369])
    return d["index"], d["truth"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7385,
        "registration": p.REG,
        "sources": [PINS[7369], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by model, env, operation, off/past/active/fixed/Bayes/guard/Bayes direct/guard direct. Bound is conditional accuracy of the Bayes rule optimized across shared environments, known reveals the environment, solo optimal without peer data.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
