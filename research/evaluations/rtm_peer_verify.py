"""R6033–6038. Independent replay of grouped repairs and pooled deferrals."""

import numpy as np
from rtm_blind_observe import WORLDS, perm


def _actions(action):
    if (
        action.shape != (2, 7, 2, 136)
        or action.dtype.kind not in "iu"
        or not np.isin(action, (1, 2)).all()
    ):
        raise ValueError("Expected one AB or BA conversion per peer case")
    # Compare evidence magnitudes as integers, with denominators 9 and 7.
    # No admissible integer excess causes a tie between those magnitudes.
    for case in range(136):
        raw, offset = divmod(case, 8)
        hist, event = divmod(offset, 2)
        excess = raw - 8
        c = (4 * hist - 6) * (2 * event - 1)
        memory = 2 if excess * c >= 0 else 1
        for first in (0, 1):
            direct = memory if 7 * abs(excess) > 9 * abs(c) else first + 1
            expected = np.array([direct, memory, first + 1, 2])
            if not (action[:, [2, 4, 5, 6], first, case] == expected).all():
                raise ValueError("Direct Bayes or directional control mismatch")


def _errors(ba, broken):
    """Expected wrong conversions indexed by first failure and subsequent action."""
    # The first failure is repaired with certainty. At each new position,
    # charge only paths that have already seen a first AB or BA failure.
    absent = 1.0
    seen = np.zeros(2)
    result = np.zeros((2, 2))
    first = 0.7 * np.array([1 - ba, ba])
    wrong = np.full(2, 0.35) if broken else first[::-1]
    for _ in range(8):
        result += np.outer(seen, wrong)
        seen += absent * first
        absent *= 0.30
    return result


def _deferrals():
    # Accumulate the number of failures in the high-penalty pool one trial
    # at a time, then pay only for failures beyond the available probes.
    mass = np.ones(1)
    for _ in range(192):
        mass = np.convolve(mass, [0.30, 0.70])
    budget = np.array([40] * 7 + [56, 68, 80])
    return 0.65 * (np.maximum(np.arange(193) - budget[:, None], 0) @ mass)


def _losses(action, excess, switch, broken):
    # Rows of excess are held pairs, columns are shuffled calibration runs.
    # Marginalize physical role only AFTER combining first and later errors.
    costs = np.zeros((10, 48))
    runs = np.arange(48)
    for hist, numerator in enumerate((1, 5, 9, 13)):
        q = numerator / 14
        for nominal in (-1, 1):
            for event in (-1, 1):
                case = 8 * (8 + nominal * excess) + 2 * hist + int(event == 1)
                picked = np.take(action, case, axis=2)
                ba = q if nominal == event else 1 - q
                retained = _errors(ba, broken)
                exchanged = _errors(1 - ba, broken)
                loss = (
                    retained[..., None] * (1 - switch) + exchanged[..., None] * switch
                )
                failures = sum(loss[f, picked[:, f] - 1, runs] for f in (0, 1)).mean(
                    axis=-1
                )
                # Six groups per history, four equally likely display orders.
                costs[:7] += 1.5 * failures
                costs[7] += 1.5 * failures[5]
                costs[8] += 1.5 * (failures[5] if hist in (0, 3) else 8 * 0.30)
                costs[9] += 1.5 * 8 * 0.30
    return costs


def verify(v, obs, score):
    """Rebuild all 48 paired costs for both models and all three environments."""
    action = np.asarray(v["action"])
    _actions(action)
    role, past, truth = (np.asarray(obs[key]) for key in ("role", "past", "truth"))
    pair = np.asarray(score["pair"])
    if (
        role.shape != (2, 3, 64)
        or not np.isfinite(role).all()
        or (role[:, 0, 16:] == 0).any()
        or past.shape != (2, 48, 16)
        or truth.shape != (48, 16)
        or not np.isin(past, (-1, 1)).all()
        or not np.isin(truth, (-1, 1)).all()
        or pair.shape != (2, 11, 3, 48)
        or not np.isfinite(pair).all()
    ):
        raise ValueError("Invalid role observations or peer cost table")

    hits = (past == truth).sum(axis=-1)
    # The reference channel is unused. Only the first world coordinate
    # determines the actual deployment after the historical adjudications.
    worlds = perm() // 12
    hazard = np.asarray(WORLDS)[:, 0]
    fixed = 0.06 * (384 + 80) + _deferrals()
    expected = np.empty(pair.shape, dtype=float)
    for model in range(2):
        sign = np.where(role[model, 0, 16:] > 0, 1, -1)
        excess = np.outer(sign, hits[model] - 8)
        for condition in range(3):
            switch = hazard[worlds ^ int(condition == 1)]
            low = _losses(action[model], excess, switch, condition == 2)
            expected[model, :10, condition] = (low + fixed[:, None]) / 384
    expected[:, 10] = 0.3552083333333333
    gap = float(np.max(np.abs(expected - pair)))
    if not np.isfinite(gap) or gap > 1e-12:
        raise ValueError(f"Independent peer cost mismatch {gap:.17g}")
    return gap


def main():
    import rtm_identifier_verify as replay
    import rtm_peer_bound as bound
    import rtm_peer_score as score

    d = score.d
    for n, module in ((6033, score.plan.feed), (6036, score.plan), (6037, score)):
        replay.compare(module.DEST, d.PINS[n], module.report()[1])
    v = d.io.load(score.plan.DEST, d.PINS[6036])
    h = d.io.load(score.obs.DEST, d.PINS[6022])
    z = d.io.load(score.DEST, d.PINS[6037])
    gap = verify(v, h, z)
    costs = bound.report()["cost"]
    for j, key in (
        (5, "first40"),
        (6, "ignore40"),
        (7, "first56"),
        (8, "strong68"),
        (9, "none80"),
    ):
        np.testing.assert_allclose(z["cost"][:, j, :2], costs[key], rtol=0, atol=1e-12)
    # Re-derive promotion tests from independent role pairs, not simulated items.
    for j, key, controls in (
        (0, "unique", (1, 2, 3, 7, 8, 9, 10)),
        (2, "keep", (4, 5, 7, 8, 9, 10)),
    ):
        for i in range(2):
            passed = True
            for k in controls:
                main_diff, swap_diff, _ = z["pair"][i, k] - z["pair"][i, j]
                sigma = np.linalg.norm(main_diff - main_diff.mean()) / np.sqrt(47 * 48)
                passed = passed and (
                    main_diff.mean() >= 0.005
                    and main_diff.mean() > 2 * sigma
                    and swap_diff.mean() >= -0.005 - 1e-12
                    and z["rates"][i, k, 0, 2] + 1e-12 >= z["rates"][i, j, 0, 2]
                )
            if passed != z[key][i]:
                raise ValueError("Different adoption decision")
    # Post-hoc mixture diagnostic. A whole group is coherent or broken.
    linked = z["cost"][0, 8, 0]
    broken = z["cost"][0, 8, 2]
    target = z["cost"][0, 9, 0]
    threshold = (broken - target) / (broken - linked)
    np.testing.assert_allclose(
        threshold * linked + (1 - threshold) * broken, target, atol=1e-12, rtol=0
    )
    print(
        "Costs",
        z["pair"].size,
        "max gap",
        gap,
        "mixture crossover",
        threshold,
        "share vs ignore",
        1 - costs["first40"] / costs["ignore40"],
        "strong vs old",
        1 - linked / z["cost"][0, 10, 0],
        "strong vs none",
        1 - linked / target,
    )


if __name__ == "__main__":
    main()
