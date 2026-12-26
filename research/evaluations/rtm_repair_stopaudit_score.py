"""R7196. Compare conditional stopping to the best nonadaptive budget split."""

import numpy as np
import rtm_repair_stopaudit_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = p.file(7196, "score")
LOCK = "8af2a4498196621d5d491013c9a1090a8f9fb5a104d2a1efd6c5336a4198a5ec"
COMMIT = "fde26f71ed304e9ecaac9bcabe82025090004bd1"


def integrate(calls, state, bank, mass, index):
    shape = (17, 4, 2, 2, 2, 3, 16)
    if (
        state.shape != shape
        or calls.shape != shape
        or not np.isin(state, range(4)).all()
        or not np.isin(calls, range(3)).all()
        or bank.shape != (2, 4, 68, 128)
        or not np.isin(bank, (-1, 0, 1)).all()
        or mass.shape != (5, 5, 17)
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1), 1, atol=1e-12, rtol=0)
        or index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid decision bank or weights")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced input groups")
    rate = np.array([0.8, 0.2])
    c = p.old.cal.GRID[:, None, None]
    errors = (1 - c) * np.outer(rate, rate) + c * np.diag(rate)
    mixture = p.old.cal.MIX / 100

    def frequency(x, n):
        bins = np.eye(n)[x].mean(2)
        conditional = np.einsum(
            "iw,cab,kwabpsf->ickpsf", mixture, errors, bins, optimize=True
        )
        return np.einsum("ick,ickpsf->icpsf", mass, conditional)

    distribution = frequency(state, 4)
    points = (1 + bank * (1 - 2 * index[:, 2])) / 2
    hits = np.stack([points[..., slot == i].mean(-1) for i in range(16)])
    return {
        "usage": frequency(calls, 3).mean(3),
        "wrong": distribution.mean(3) @ np.array([0, 1, 0.5, 0.5]),
        "mean": np.einsum("icpsf,smfr->icmpr", distribution, hits) / 16,
    }


def compare(active, prior, passed):
    usage = active["usage"][0].mean(0)
    risk = active["wrong"][0].mean(0)
    target = active["mean"][0].mean(0)
    fixed = prior["mean"][0].mean(0)[:, [0, 1, 6]]
    wrong = prior["wrong"][0].mean(0)[[0, 1, 6]]
    budget = usage @ np.arange(3)
    # At a fixed mean, all feasible allocations lie on a line segment
    # parametrized by the mass given to two inspections.
    ends = np.stack([np.maximum(budget - 1, 0), budget / 2])
    opt = (
        wrong[0] * (1 - budget + ends)
        + wrong[1] * (budget - 2 * ends)
        + wrong[2] * ends
    ).min(0)
    random = np.einsum("pu,mur->mpr", usage, fixed)
    diff = np.stack([target - fixed[:, 2, None], target - random], -1)
    best = target[..., src.panel.DIRECT].max(-1)
    gaps = np.stack(
        [
            np.concatenate((diff[:, :, i], (target[..., i] - best)[..., None]), axis=-1)
            for i in (0, 46)
        ],
        2,
    )
    accept = (
        (budget <= 1.6 + p.EPS)
        & (risk <= wrong[2] + 0.005 + p.EPS)
        & (opt - risk >= 0.01 - p.EPS)
    )
    gates = (
        (gaps >= np.array([-0.005, 0.01, 0.01]) - p.EPS).all(-1)
        & passed[:, None, None]
        & accept[None, :, None]
    )
    return {
        "budget": budget,
        "randomWrong": usage @ wrong,
        "bestWrong": opt,
        "fullWrong": np.array(wrong[2]),
        "gaps": gaps,
        "accept": accept,
        "accepted": gates,
        "both": gates[:, 1].all(0),
    }


def report():
    if PINS[7195] != LOCK:
        raise ValueError("Stopping policy changed")
    f = io.load(p.DEST, LOCK)
    bank = io.load(src.DEST, PINS[7192])["bank"]
    index = io.load(src.panel.src.DEST, PINS[7186])["index"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    prior = io.load(src.file(7193, "score"), PINS[7193])
    passed = io.load(src.file(7194, "verify"), PINS[7194])["passed"]
    a = integrate(f["calls"], f["state"], bank, mass, index)
    return {
        "run": 7196,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7186, 7192, 7193, 7194, 7195)],
        "freeze": LOCK,
        "commit": COMMIT,
        "prices": p.PRICE.tolist(),
        "readers": src.READERS,
        "layout": "Usage is the target-call distribution, excluding 32 calibration calls. Budget is per slot. Nonadaptive splits are chosen after averaging over persistence. Gaps per model, price and internal candidate against full, randomized, and best direct with the same stopping decisions. Both applies to price .01.",
    }, {**a, **compare(a, prior, passed)}


if __name__ == "__main__":
    io.save(DEST, *report())
