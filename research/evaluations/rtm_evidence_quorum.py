from collections import defaultdict


def independent_majority(observations):
    groups = defaultdict(lambda: defaultdict(set))
    for bits, group, outcome in observations:
        groups[bits][group].add(outcome)

    resolved = []
    for bits, by_group in groups.items():
        votes = [next(iter(outcomes)) for outcomes in by_group.values() if len(outcomes) == 1]
        positives = sum(votes)
        if len(votes) >= 3 and 2 * positives != len(votes):
            resolved.append((bits, int(2 * positives > len(votes))))
    return resolved
