from structured_causal_discovery import predict


def best_probe(memory, allowed, remaining):
    candidates = memory.surviving()
    if len(candidates) < 2:
        return None
    all_candidates = (1 << len(candidates)) - 1
    partitions = {}
    for base, _ in memory.observed:
        for field in allowed:
            bits = (*base[:field], 1 - base[field], *base[field + 1:])
            outcomes = sum(1 << index for index, rule in enumerate(candidates) if predict(rule, bits))
            if 0 < outcomes < all_candidates:
                partitions.setdefault(outcomes, (base, field, bits))
    if not partitions:
        return None

    def residual(branch):
        if remaining == 1 or branch.bit_count() == 1:
            return branch.bit_count()
        return min(max((branch & second).bit_count(), (branch & ~second).bit_count()) for second in partitions)

    def rank(first):
        complement = all_candidates ^ first
        yes, no = residual(first), residual(complement)
        return max(yes, no), yes + no, max(first.bit_count(), complement.bit_count())

    return partitions[min(partitions, key=rank)]


def confirm_with_lookahead(memory, observe, allowed, limit):
    checks = []
    for remaining in range(limit, 0, -1):
        probe = best_probe(memory, allowed, remaining)
        if probe is None:
            break
        base, field, bits = probe
        outcome = observe(bits)
        memory.record(bits, outcome)
        checks.append((base, field, bits, outcome))
    return checks
