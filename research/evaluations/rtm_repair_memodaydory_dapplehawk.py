"""Optimal expected variable acquisition from the six raw signs."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_mistplover as m


def raw(weights, labels):
    @cache
    def solve(ids):
        if all(labels[i] == labels[ids[0]] for i in ids):
            return 0
        options = []
        for d in (1, 2, 4, 8, 16, 32):
            lo = tuple(i for i in ids if not i & d)
            if not lo or len(lo) == len(ids):
                continue
            hi = tuple(i | d for i in lo)
            options.append(solve(lo) + solve(hi))
        return sum(weights[i] for i in ids) + min(options)

    v = solve(tuple(m.R))
    solve.cache_clear()
    return v


def study():
    out = []
    for law in m.WORLDS:
        table = m.matrix(law)
        mass = m.TOTAL**2 * sum(law[2])
        reads = {k: 0 for k in m.TASKS}
        base = best = won = lost = 0
        for row in table:
            weights = [z for z, _, _ in row]
            for k in m.TASKS:
                labels = [m.label(v, k) for v in row]
                reads[k] += raw(weights, labels)
            own = sum(a for _, a, _ in row) >= 0
            for z, a, _ in row:
                base += 2 * z + (a if own else -a)
                best += 2 * z + abs(a)
                if (a >= 0) != own:
                    won += 2 * z + abs(a)
                    lost += 2 * z - abs(a)
        assert best - base == won - lost
        assert reads["first"] <= min(reads["both"], reads["probability"]) <= 6 * mass
        elem = {k: str(Q(v, mass)) for k, v in reads.items()}
        elem.update(
            {
                k: str(Q(v, 4 * mass))
                for k, v in {
                    "own": base,
                    "best": best,
                    "won": won,
                    "lost": lost,
                }.items()
            }
        )
        out.append(elem)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
