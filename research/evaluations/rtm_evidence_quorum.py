from collections import defaultdict


def independent_majority(observations, *, minimum_agreement=0):
    groups = defaultdict(lambda: defaultdict(set))
    for bits, group, outcome in observations:
        groups[bits][group].add(outcome)

    resolved = []
    for bits, by_group in groups.items():
        votes = [next(iter(outcomes)) for outcomes in by_group.values() if len(outcomes) == 1]
        positives = sum(votes)
        agreeing = max(positives, len(votes) - positives)
        if len(votes) >= 3 and 2 * agreeing > len(votes) and agreeing >= minimum_agreement:
            resolved.append((bits, int(2 * positives > len(votes))))
    return resolved
