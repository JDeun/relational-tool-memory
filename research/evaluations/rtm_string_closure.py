"""Evaluation-only reachability in a shared string-fragment grammar."""

from collections import defaultdict, deque


def minimum(parts, goals, limit=None):
    """Return the minimum paid fragments across all goals or None.

    Each atom emits one string per row, in lockstep. Free literal text must
    be identical across rows. An optional limit rejects higher-cost paths.

    A vertex stores matched prefix lengths. Zero-cost shared characters go
    to the front of the deque and unit-cost atoms to the back. The product
    of (goal length + 1) bounds the state space, but only reached prefixes
    are stored. Filtering and a per-atom nonempty anchor avoid scanning
    every fragment at every prefix. A small limit cuts off deep searches.
    """
    goals = tuple(goals)
    n = len(goals)
    if not n:
        raise ValueError("Need at least one goal")
    if limit is not None and (not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    end = tuple(map(len, goals))
    buckets = defaultdict(list)
    unique = set()
    span = 0
    for atom in parts:
        atom = tuple(atom)
        if len(atom) != n:
            raise ValueError("Every atom must emit one string per goal")
        if atom in unique or not any(atom):
            continue
        if any(piece not in goal for goal, piece in zip(goals, atom, strict=True)):
            continue
        unique.add(atom)
        lengths = tuple(map(len, atom))
        span = max(span, max(lengths) - min(lengths))
        anchor = lengths.index(max(lengths))
        key = anchor, atom[anchor][0]
        tests = tuple((i, s) for i, s in enumerate(atom) if s)
        buckets[key].append((tests, lengths))

    start = (0,) * n
    best = {start: 0}
    queue = deque([(0, start)])
    while queue:
        cost, pos = queue.popleft()
        if best[pos] != cost:
            continue
        remaining = tuple(end[i] - pos[i] for i in range(n))
        spread = max(remaining) - min(remaining)
        if not spread:
            suffix = goals[0][pos[0] :]
            if all(goals[i].startswith(suffix, pos[i]) for i in range(1, n)):
                return cost
        if limit is not None and (cost == limit or spread > (limit - cost) * span):
            # Literal insertions cannot change length differences.
            continue

        if all(remaining):
            ch = goals[0][pos[0]]
            if all(goals[i][pos[i]] == ch for i in range(1, n)):
                after = tuple(x + 1 for x in pos)
                if cost < best.get(after, cost + 1):
                    best[after] = cost
                    queue.appendleft((cost, after))

        # Do not greedily strip common prefixes. A paid atom may itself
        # begin with that prefix and be necessary to reach the next state.
        for i, length in enumerate(remaining):
            if not length:
                continue
            key = i, goals[i][pos[i]]
            for tests, lengths in buckets.get(key, ()):
                if all(goals[j].startswith(s, pos[j]) for j, s in tests):
                    after = tuple(pos[j] + lengths[j] for j in range(n))
                    if cost + 1 < best.get(after, cost + 2):
                        best[after] = cost + 1
                        queue.append((cost + 1, after))
    return None
