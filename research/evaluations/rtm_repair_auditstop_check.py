"""R7425. Exact stopping decisions and fixed schedules for conditional audits."""

from fractions import Fraction as F
from functools import cache
from itertools import product

from rtm_repair_conflictaudit_counts import _channel


def _solve(worlds, size, budget, price):
    """Use unnormalized joint masses of ordered paths under equally likely worlds."""

    @cache
    def stop(m, u, n, v):
        total, history = F(0), F(0)
        for correct, conflict, agreement in worlds:
            mass = (
                conflict**u
                * (1 - conflict) ** (m - u)
                * agreement**v
                * (1 - agreement) ** (n - v)
            )
            total += mass
            history += correct * mass
        probe = total - history
        choose = 0.5 if history == probe else float(history > probe)
        return total, max(history, probe), choose

    @cache
    def fixed(m, n):
        # Integrate every response string for this schedule, deciding only
        # at its final observation. All paths have the same cost.
        credit = sum(
            stop(m, sum(bits[:m]), n, sum(bits[m:]))[1]
            for bits in product((0, 1), repeat=m + n)
        )
        return credit - (m + n) * price * len(worlds)

    actions, schedules = {}, {}
    for d in range(size + 1):
        values = {}
        best = None
        for length in range(budget, -1, -1):
            for m in range(max(0, length - (size - d)), min(d, length) + 1):
                n = length - m
                rank = (fixed(m, n), -length, m)
                if best is None or rank > best:
                    best, schedules[d] = rank, (m, n)
                for u, v in product(range(m + 1), range(n + 1)):
                    total, halt, choose = stop(m, u, n, v)
                    best_values = []
                    moves = []
                    # A child's mass includes the current path probability
                    # and its next observation. Only the current cost remains.
                    for restricted in (0, 1):
                        option = [(halt, 0)]
                        if length < budget and m < d:
                            value = sum(
                                values[m + 1, u + hit, n, v][restricted]
                                for hit in (0, 1)
                            )
                            option.append((value - price * total, 1))
                        if (
                            length < budget
                            and n < size - d
                            and (not restricted or m == d)
                        ):
                            value = sum(
                                values[m, u, n + 1, v + hit][restricted]
                                for hit in (0, 1)
                            )
                            option.append((value - price * total, 2))
                        # max keeps the first occurrence: stop, conflict, agreement.
                        value, move = max(option, key=lambda entry: entry[0])
                        best_values.append(value)
                        moves.append(move)
                    values[m, u, n, v] = best_values
                    actions[d, m, u, n, v] = (*moves, choose)
    return actions, schedules


def optimal():
    """Reconstruct registered actions for all 14-slot pools and all feasible states."""
    worlds = []
    for h, q, correct in ((19, 13, 133), (13, 19, 13)):
        for i in range(5):
            _, (agreement, conflict) = _channel(F(h, 20), F(q, 20), F(i, 4), F(9, 10))
            worlds.append((F(correct, 146), conflict, agreement))
    return _solve(worlds, 14, 4, F(1, 100))
