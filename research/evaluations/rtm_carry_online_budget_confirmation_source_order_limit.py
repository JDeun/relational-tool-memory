"""R5726. Within-history lower bound without revealing the switching rate."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_symmetry as prev

source, check = prev.source, prev.check
REG = "0b4d2dad03a2cd31a2f4df26af0435eb8bdb4b34"
LOCK = "23e98c312a393f4a463c7fbe1024210ffbad18d34f438cba30932b452350626e"
DEST = check.ROOT / "rtm-autoresearch-5726-confirmation-source-order_limit.json"
RAW = DEST.with_suffix(".npz")
ACTIONS = ("skip", "historical", "other", "constant")
KEYS = ("run", "registration", "source", "price", "margin", "rates", "actions", "arms")


def mixtures(paths):
    laws = np.asarray(paths)
    if (
        laws.shape != (3, 16, 64)
        or not np.all(laws >= 0)
        or not np.allclose(laws.sum((1, 2)), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected three normalized path laws")
    weights = laws.sum(1).T / 3
    mass = weights.sum(-1)
    if np.any(mass <= 0):
        raise ValueError("Unobserved history")
    posterior = weights / mass[:, None]
    coupled = laws[:, 1::2].sum((0, 1)) / (3 * mass)
    return mass, posterior, coupled


def optimize(joint):
    # All probabilities include the event of an unchanged anchor. There the
    # optimum costs zero. On a change the action sees its own reply only.
    if (
        joint.shape != (64, 12)
        or not (joint >= 0).all()
        or abs(joint.sum() - 1) > 1e-12
    ):
        raise ValueError("Expected history by physical event mass")
    mode, s, t = np.array(list(np.ndindex(3, 2, 2))).T
    active = mode != 0
    target = (mode[:, None] == 2) & (t[:, None] == np.arange(2))
    m = joint.sum(-1)
    if not (m > 0).all():
        raise ValueError("History with no mass")
    np.testing.assert_allclose(joint[:, active].sum(-1) / m, 2 / 3, atol=1e-12, rtol=0)
    risks = np.zeros((64, len(ACTIONS)))
    post = np.full((64, len(ACTIONS), 2, 2), 0.25)
    branch = np.zeros((64, len(ACTIONS), 2))
    for act in range(len(ACTIONS)):
        bit = (mode == 2) & (s == act - 1) if act in (1, 2) else np.zeros(len(s), bool)
        for y in range(2):
            idx = active & (bit == y)
            w = joint[:, idx] / m[:, None]
            total = w.sum(1)
            branch[:, act, y] = total
            p = post[:, act, y]
            np.divide(w @ target[idx], total[:, None], out=p, where=total[:, None] > 0)
            loss = ((target[None, idx] - p[:, None]) ** 2).sum(-1) + prev.PRICE * (
                act != 0
            )
            risks[:, act] += (w * loss).sum(-1)
    for i in [0, 1]:
        np.testing.assert_allclose(
            post[:, 1, i], post[:, 2, i, ::-1], rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(risks[:, 0], 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        risks[:, 3], 0.25 + prev.PRICE * 2 / 3, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(risks[:, 1], risks[:, 2], rtol=0, atol=1e-12)
    return risks, post, branch


def analyze(paths, joint):
    mass, rates, p = mixtures(paths)
    mixed = joint.mean(0)
    np.testing.assert_allclose(mixed.sum(1), mass, atol=1e-12, rtol=0)
    risk, post, branch = optimize(mixed)
    best = (risk[:, 1] < risk[:, 0] - 1e-14).astype(int)
    value = risk[np.arange(64), best]
    closed = 0.25 - np.maximum(0, p * p - 0.11) / 9
    np.testing.assert_allclose(value, closed, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(best, prev.use(p))
    alias = prev.orbit(prev.CAT)
    np.testing.assert_allclose(
        p[alias], np.repeat(p[:, None], 8, axis=1), atol=1e-12, rtol=0
    )
    informed = np.stack([optimize(x)[0].min(-1) for x in joint])
    informed_by_rate = (informed * joint.sum(-1)).sum(-1)
    if informed_by_rate.mean() > value @ mass + 1e-12:
        raise ArithmeticError("Negative value of rate disclosure")
    return {
        "mass": mass,
        "posterior": rates,
        "coupling": p,
        "risk": risk,
        "post": post,
        "branch": branch,
        "best": best,
        "minimum": value,
        "knownRate": informed_by_rate,
    }


def report():
    source.prev.verify(prev.DEST, LOCK)
    with np.load(prev.RAW) as f:
        v = analyze(f["paths"], f["joint"])
        exact = f["exact"][..., 0]
        q = f["estimates"]
    lower = float(v["minimum"] @ v["mass"])
    known = float(v["knownRate"].mean())
    np.testing.assert_allclose(
        exact[:, :, :, -1].mean((1, 2)), v["knownRate"], atol=1e-12, rtol=0
    )
    # An informed policy cannot be used to evaluate the blind bound.
    np.testing.assert_array_equal(q[0, ..., :-1, :], q[1, ..., :-1, :])
    np.testing.assert_array_equal(q[0, ..., :-1, :], q[2, ..., :-1, :])
    estimates = q[0, ..., :-1, :]
    p = v["coupling"]
    choices = prev.use(estimates)
    calculated = 0.25 + np.where(
        choices, (0.11 + estimates**2 - 2 * estimates * p) / 9, 0
    )
    expected = exact.mean(0)[..., :-1]
    np.testing.assert_allclose(calculated @ v["mass"], expected, atol=1e-12, rtol=0)
    excess = expected - lower
    if excess.min() < -1e-12:
        raise ArithmeticError("Lower bound violated")
    pattern = prev.ARMS.index("pattern")
    advantage = excess[..., pattern]
    doc = {
        "run": 5726,
        "registration": REG,
        "source": LOCK,
        "price": prev.PRICE,
        "margin": prev.EPS,
        "rates": prev.RATES,
        "actions": ACTIONS,
        "arms": prev.ARMS[:-1],
        "lower": lower,
        "informedLower": known,
        "valueOfRate": lower - known,
        "roomAgainstPattern": float(advantage.max()),
        "patternMarginPossible": bool((advantage >= prev.EPS).all()),
        "axes": {
            "mass": "history probability",
            "posterior": "history rate",
            "coupling": "history posterior probability of coupled state",
            "risk": "history action, all three modes",
            "post": "history action response target, unused branches retain prior",
            "branch": "history action response mass including probability of anchor change",
            "best/minimum": "history optimal action and total conditional risk",
            "knownRate": "optimal loss for each known rate",
            "expected/excess": "model seed blind arm",
        },
    }
    return doc, dict(**v, expected=expected, excess=excess)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
