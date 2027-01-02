"""R5827. Marginalize diagnostic strength and shared order before choosing a probe."""

from math import comb

import numpy as np
import rtm_failure_log_plan as plan

REG = "a435473fe1af5ec85b064290b24ed0cc75908d52"
SEED = 582701
DEST = plan.io.ROOT / "rtm-autoresearch-5827-failure-log-mixture.json"
ARMS = tuple("mixture_" + name for name in plan.kern.ARMS) + (
    "single_interaction",
    "single_noWrite",
    "single_recentFour",
    "ignore",
    "fixed",
    "integrated",
)
SINGLE = (0, 7, 10, 11, 12)


def quadrature(flags, degree=9):
    if (
        flags.ndim != 2
        or flags.shape[1] != 8
        or not np.isin(flags, [0, 1]).all()
        or degree < 5
    ):
        raise ValueError("Expected eight flags and at least five quadrature nodes")
    nodes, w = np.polynomial.legendre.leggauss(degree)
    nodes = (nodes + 1) / 2
    w = w / 2
    density = np.zeros((len(flags), degree))
    for k in (1, 4, 8):
        matches = flags[:, -k:].sum(-1, dtype=int)
        norm = (k + 1) * np.array([comb(k, j) for j in range(k + 1)])[matches]
        density += (
            norm[:, None]
            * nodes ** matches[:, None]
            * (1 - nodes) ** (k - matches[:, None])
        )
    rates = np.broadcast_to(np.r_[0.5, nodes], (len(flags), degree + 1))
    weights = np.column_stack([np.full(len(flags), 1 / 3), density * w * 2 / 9])
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    return rates, weights


def combine(prior, z, rates, weights):
    if (
        z.ndim != 2
        or z.shape[1] != 8
        or prior.shape != (*z.shape, 3)
        or rates.shape != weights.shape
        or rates.ndim != 2
        or len(rates) != len(z)
        or not ((rates > 0) & (rates < 1)).all()
        or not (weights >= 0).all()
        or not np.allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
        or not np.isin(z, [0, 1]).all()
        or not (prior > 0).all()
        or not np.allclose(prior.sum(-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Inconsistent source hypotheses")
    agree = z[..., None] == plan.transfer.cause.PAIRS[:, 0]
    mass = np.zeros((len(z), 2))
    marginal = np.zeros((len(z), 2, 8, 3))
    for j in range(rates.shape[1]):
        r = rates[:, j, None, None]
        like = np.where(agree, r, 1 - r)
        for i, observation in enumerate((1 - like, like)):
            joint = prior * observation
            evidence = joint.sum(-1)
            weight = evidence.prod(-1) * weights[:, j]
            mass[:, i] += weight
            marginal[:, i] += joint * (weight[:, None] / evidence)[..., None]
    no, yes = np.moveaxis(marginal / mass[:, :, None, None], 1, 0)
    post = mass[:, 1] / mass.sum(-1)
    mixed = marginal.sum(1) / mass.sum(-1)[:, None, None]
    best = plan.transfer.base.best
    skip = best(mixed)
    check = post * best(yes) + (1 - post) * best(no) + plan.transfer.cause.FEE / 8
    return {
        "skipRisk": skip,
        "checkRisk": check,
        "pay": check < skip,
        "posterior": post,
        "mixed": mixed,
        "evidence": mass.sum(-1) / 2,
        "yes": yes,
        "no": no,
    }


def hypotheses(flags, p, arm):
    if arm == len(ARMS) - 1:
        return quadrature(flags)
    if arm < len(plan.kern.ARMS):
        rates = np.stack([p[arm], p[10], p[11]], axis=-1)
        return rates, np.full_like(rates, 1 / 3)
    r = p[SINGLE[arm - len(plan.kern.ARMS)]][:, None]
    return r, np.ones_like(r)


def policies(x, tables):
    prior = plan.transfer.cause.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    p = tables[:, :, x["tool"], plan.kern.encode(x["flags"])]
    for j in range(2):
        for a in range(len(ARMS)):
            rates, w = hypotheses(x["flags"], p[j], a)
            yield (j, a), combine(prior, x["log"], rates, w)


def report():
    x, _ = plan.blind.generate(SEED)
    prev = plan.io.load(plan.blind.DEST, plan.PUBLIC)
    if set(map(bytes, x["history"])) & set(map(bytes, prev["history"])):
        raise ValueError("Repeated batch")
    tables = plan.read()
    # The latest episode is removed from its original slot, flipped and then corrected.
    flags = x["flags"].copy()
    flags[:, -1] ^= True
    damaged = tables[:, 0, x["tool"], plan.kern.encode(flags)]
    flags[:, -1] = x["flags"][:, -1]
    restored = tables[:, 0, x["tool"], plan.kern.encode(flags)]
    np.testing.assert_array_equal(
        restored, tables[:, 0, x["tool"], plan.kern.encode(x["flags"])]
    )
    out = {
        k: np.empty((2, len(ARMS), len(flags)), dtype=bool if k == "pay" else float)
        for k in ("pay", "posterior", "skipRisk", "checkRisk")
    }
    for idx, c in policies(x, tables):
        for key, values in out.items():
            values[idx] = c[key]
    for values in out.values():
        for a in (*range(7, 13), *range(14, 19)):
            np.testing.assert_allclose(values[0, a], values[1, a], atol=1e-10, rtol=0)
    return (
        {
            "run": 5827,
            "registration": REG,
            "seed": SEED,
            "sources": plan.SOURCES,
            "arms": ARMS,
            "axes": "public fields as R5824; pay,posterior,skipRisk,checkRisk=model,arm,batch; damaged and restored=base interaction estimates before mixing",
        },
        {**x, **out, "damaged": damaged, "restored": restored},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
