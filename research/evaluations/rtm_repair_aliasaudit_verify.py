"""R7044. Exact agreement inspection decisions and pathwise forward counts."""

from collections import defaultdict

import numpy as np
import rtm_repair_aliasaudit_policy as src
import rtm_repair_aliasbind_verify as previous
from rtm_repair_anchorkey_verify import read

io, PINS = src.io, src.PINS
DEST = src.file(7044, "verify")
# Unconditional counts per 500 requests. A conflict is always inspected.
# Of the 410 agreements, 9 are wrong under q=.01 and 125 under q=.30.
TOTAL, CONFLICT, AGREE = 500, 90, 410
HORIZON = 64
TOL = 10**12


def environments():
    """Integer percent change rates, including the two reversed halves."""
    constant = np.repeat(np.array([1, 30, 5, 10, 50, 100])[:, None], HORIZON, axis=1)
    halves = np.repeat(np.array([[1, 30], [30, 1]]), HORIZON // 2, axis=1)
    return np.vstack([constant, halves])


def solve(horizon=HORIZON):
    """Cancel posterior denominators in the Bellman equation before comparing."""
    size = horizon + 1
    posterior = np.zeros((size, size))
    error = np.zeros_like(posterior)
    mass = [[0] * size for _ in range(size)]
    for n in range(size):
        for k in range(n + 1):
            low = 9**k * 401 ** (n - k)
            high = 125**k * 285 ** (n - k)
            mass[n][k] = low + high
            posterior[n, k] = high / (low + high)
            error[n, k] = (9 * low + 125 * high) / (AGREE * (low + high))
    value = np.zeros((size, size, size))
    buy = np.zeros((horizon, size, size), bool)
    greedy = np.zeros_like(buy)
    # Rows of future contain V(t+1,n,k) multiplied by 25 * power * mass[n][k].
    # Python integers keep exact counts even after all 64 rounds.
    future = [[0] * size for _ in range(size)]
    power = 1
    for t in reversed(range(horizon)):
        current = [[0] * (n + 1) for n in range(t + 1)]
        for n in range(t + 1):
            for k in range(n + 1):
                weight = mass[n][k]
                wrong = mass[n + 1][k + 1]
                stay = future[n][k]
                skip = TOTAL * stay + power * (2 * CONFLICT * weight + 25 * wrong)
                inspect = (
                    CONFLICT * stay
                    + future[n + 1][k]
                    + future[n + 1][k + 1]
                    + 2 * TOTAL * power * weight
                )
                scale = 25 * AGREE * weight
                use = (skip - inspect) * TOL > scale * power
                buy[t, n, k] = use
                greedy[t, n, k] = (25 * wrong - 2 * AGREE * weight) * TOL > scale
                current[n][k] = inspect if use else skip
                value[t, n, k] = current[n][k] / (25 * TOTAL * power * weight)
        future = current
        power *= TOTAL
    return {
        "posterior": posterior,
        "error": error,
        "value": value,
        "buy": buy,
        "greedy": greedy,
    }


def replay(buy, greedy, env):
    """Propagate only paths having positive mass. Unseen errors never update counts."""
    calls = np.zeros((len(env), 5, HORIZON))
    miss = np.zeros_like(calls)
    risk = np.zeros_like(calls)
    for i, rule in np.ndindex(len(env), 5):
        for t, percent in enumerate(env[i].tolist()):
            if t == 0 or (rule == 4 and t % 16 == 0):
                state = {(0, 0): 1}
                total = 1
            bad = 5 + 4 * percent
            seen = 0
            after = defaultdict(int)
            for (n, k), amount in state.items():
                if rule == 0:
                    inspect = buy[t, n, k]
                elif rule == 1:
                    inspect = greedy[t, n, k]
                elif rule == 4:
                    inspect = buy[48 + t % 16, n, k]
                else:
                    inspect = rule == 2
                if inspect:
                    seen += amount
                    after[n, k] += CONFLICT * amount
                    after[n + 1, k] += (AGREE - bad) * amount
                    after[n + 1, k + 1] += bad * amount
                else:
                    after[n, k] += TOTAL * amount
            paid = CONFLICT * total + AGREE * seen
            wrong = bad * (total - seen)
            total *= TOTAL
            if sum(after.values()) != total:
                raise ValueError("Lost inspection path")
            state = after
            calls[i, rule, t] = paid / total
            miss[i, rule, t] = wrong / total
            risk[i, rule, t] = (25 * wrong + 2 * paid) / (25 * total)
    return {"calls": calls, "miss": miss, "risk": risk}


def rates(choice, side, miss):
    """Average over a uniform ticket permutation with independent fair mappings."""
    if choice.shape != (2, 7, 2, 64) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Missing paired orientation decisions")
    difference = choice[:, :, 0].astype(float) - choice[:, :, 1]
    truth = np.where(side == 0, 1, -1)
    correlation = 1 - 2 * miss.mean(-1)
    return 0.5 + correlation[..., None, None, None] * truth * difference / 4


def verify(data, frozen, policy, score):
    index = previous.tickets(data)
    plan = solve()
    env = environments()
    plan["env"] = env / 100
    for key in ("buy", "greedy"):
        if policy[key].dtype.kind != "b" or not np.array_equal(policy[key], plan[key]):
            raise ValueError(f"Changed {key} agreement rule")
    result = replay(plan["buy"], plan["greedy"], env)
    result["rate"] = rates(frozen["choice"], index[:, 2], result["miss"])
    root = plan["value"][0, 0, 0]
    errors = {"replayError": np.asarray(abs(result["risk"][:2, 0].sum() / 2 - root))}
    for raw, expected in ((policy, plan), (score, result)):
        for key, want in expected.items():
            if want.dtype.kind == "b":
                continue
            delta = abs(read(raw, key, want.shape) - want)
            errors[key + "Error"] = delta.max(axis=-1)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect posterior, value, per-step outcome or ticket rate")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(result["rate"].size),
        "decisions": np.asarray(sum((t + 1) * (t + 2) // 2 for t in range(HORIZON))),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(previous.src.DEST, PINS[7036])
    frozen = io.load(previous.src.file(7039, "policy"), PINS[7039])
    policy = io.load(src.DEST, PINS[7042])
    score = io.load(src.file(7043, "score"), PINS[7043])
    return {
        "run": 7044,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7039, 7042, 7043)],
        "layout": "Integer Bellman recursion and sparse forward counts. Decisions count feasible time and count triples for the optimal policy. Check each inspection and greedy decision, costs, misses and the uniformly averaged per-ticket rates.",
    }, verify(data, frozen, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
