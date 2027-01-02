"""R7220. Compare net target plus calibration costs under a shared call ceiling."""

import numpy as np
import rtm_repair_gainpair_score as base
import rtm_repair_pricecal_policy as p

io, PINS, EPS = p.io, p.PINS, base.EPS
DEST = p.file(7220, "score")
LOCK = "537dd7febb003a7319dcd53e9c2ea077ca066805057be26ef772012e80c40f71"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"


def frontier(risk, budget):
    """Best available mixture of five fixed rules under a total budget ceiling."""
    if (
        risk.shape != (5,)
        or not np.isfinite(risk).all()
        or not np.isfinite(budget)
        or budget < 0
    ):
        raise ValueError("Invalid costs or fixed risks")
    costs = (0, 16, 32, 32, 32)
    candidates = [r for r, n in zip(risk, costs, strict=True) if n <= budget + EPS]
    for i, left in enumerate(costs):
        for j, right in enumerate(costs):
            if left < budget < right:
                fraction = (budget - left) / (right - left)
                candidates.append((1 - fraction) * risk[i] + fraction * risk[j])
    return min(candidates)


def evaluate(index, bank, f, fixed, passed):
    if (
        bank.shape != (2, 4, 149, 128)
        or fixed.shape != (5,)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Expected all 149 readers and five comparison risks")
    accuracy = []
    risk = []
    target = []
    for j in range(len(p.SIZES)):
        mass = np.broadcast_to(f["mass"][j], (5, 5, 17))
        state = f["state"][j]
        path = base.weights(state, mass, 4)
        used = base.weights(f["calls"][j], mass, 3)
        risk.append(path.mean(2) @ np.array([0, 1, 0.5, 0.5]))
        target.append(used.sum(2) @ np.arange(3))
        accuracy.append(base.rates(index, bank, state, mass)[:, 0].mean(1))
    risk = np.stack(risk)
    target = np.stack(target)
    total = target.mean(-1)[:, 0] + 2 * np.asarray(p.SIZES)
    wrong = risk[:, 0].mean(-1)
    baseline = np.array([frontier(fixed, x) for x in total])
    means = np.stack(accuracy)
    per_model = means.mean(1)[..., 46]
    preserve = per_model[0] - per_model[-1]
    net = np.array(
        [
            total[0] <= 0.75 * total[-1] + EPS,
            wrong[0] <= wrong[-1] + 0.005 + EPS,
            baseline[0] - wrong[0] >= 0.01 - EPS,
        ]
    )
    savings = net.all() and (preserve >= -0.005 - EPS).all() and passed.all()
    pooled = base.subsets(means[0])
    gap = pooled[..., 46] - pooled[..., base.DIRECT].max(-1)
    both = savings and (gap[0] >= 0.01 - EPS).all() and (gap[1:].min(0) > EPS).all()
    return {
        "target": target,
        "wrong": risk,
        "total": total,
        "baseline": baseline,
        "mean": means.mean(1),
        "preserve": preserve,
        "gates": net,
        "saved": np.asarray(savings),
        "delta": gap,
        "both": np.asarray(both),
    }


def report():
    if PINS[7219] != LOCK:
        raise ValueError("Calibration changed")
    f = io.load(p.DEST, LOCK)
    grid = io.load(base.p.DEST, PINS[7213])["grid"]
    index = io.load(base.src.DEST, PINS[7201])["index"]
    bank = io.load(base.panel.DEST, PINS[7204])["bank"]
    passed = io.load(base.src.file(7206, "verify"), PINS[7206])["passed"]
    fixed = io.load(p.stop.src.file(7208, "score"), PINS[7208])["wrong"][0].mean(0)[:5]
    result = evaluate(index, np.concatenate((bank, grid), axis=2), f, fixed, passed)
    prior = io.load(p.stop.file(7211, "score"), PINS[7211])
    if not np.allclose(
        result["wrong"][-1], prior["wrong"][..., 1], atol=EPS, rtol=0
    ) or not np.allclose(
        result["mean"][-1, :, :68], prior["mean"][0, :, :, 1].mean(0), atol=EPS, rtol=0
    ):
        raise ValueError("Full calibration comparison changed")
    return {
        "run": 7220,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7201, 7204, 7206, 7208, 7211, 7213, 7219)],
        "freeze": LOCK,
        "commit": COMMIT,
        "sizes": p.SIZES,
        "layout": "Target calls and wrong labels by N, prior and c. Total calls include 2N on top of the primary-prior target mean. Baseline minimizes fixed-rule label risk at or below that total. Preserve and delta use d+ed for zero calibration.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
