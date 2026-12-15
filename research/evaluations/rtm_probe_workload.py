"""Optimize evidence selection against an unlabeled workload sample."""

from itertools import combinations

from rtm_model.discovery import Check, Condition
from rtm_probe_lookahead import neighbors, partition


class WorkloadPlanner:
    def __init__(self, grid, workload):
        self.boundary = len(grid)
        rows = (*grid, *workload)
        fields = tuple(sorted(rows[0]))
        full = (1 << len(rows)) - 1
        masks = {0, full}

        def add(condition):
            mask = sum(1 << index for index, row in enumerate(rows) if condition.holds(row))
            masks.update((mask, mask ^ full))

        for field in fields:
            values = sorted({row[field] for row in grid})
            # The controlled schemas use small integer counts and no categorical paths.
            for threshold in range(values[0], values[-1] + 1):
                add(Condition(field, "<", threshold))
            for value in values:
                add(Condition(field, "=", value))
        for left, right in combinations(fields, 2):
            for field, op, other in ((left, "<", right), (right, "<", left), (left, "=", right)):
                add(Condition(field, op, other))
        self.masks = tuple(sorted(masks))

    def ambiguity(self, survivors):
        some = every = survivors[0]
        for mask in survivors[1:]:
            some |= mask
            every &= mask
        return ((some ^ every) >> self.boundary).bit_count()

    def best_one(self, survivors, eligible):
        remaining = self.ambiguity(survivors)
        for point in eligible:
            zero, one = partition(survivors, point)
            if zero and one:
                remaining = min(remaining, max(self.ambiguity(zero), self.ambiguity(one)))
        return remaining

    def __call__(self, memory, observed, budget):
        immediate = memory.plan()
        if immediate is None or not immediate.discriminating:
            return immediate
        positive, negative = memory._outcome_masks()
        candidates = [mask for mask in self.masks if mask & positive == positive and not mask & negative]
        known = memory.survivors()
        scores = []
        for point in neighbors(memory, observed):
            known_zero, known_one = partition(known, point)
            if not known_zero or not known_one:
                continue
            zero, one = partition(candidates, point)
            if budget > 1:
                next_points = neighbors(memory, observed | {point})
                loss = max(self.best_one(zero, next_points), self.best_one(one, next_points))
            else:
                loss = max(self.ambiguity(zero), self.ambiguity(one))
            scores.append((loss, max(len(known_zero), len(known_one)), point))
        _, _, point = min(scores)
        anchor = min(anchor for anchor in observed if point in memory._near[anchor])
        return Check(memory.revision, anchor, point, immediate.epoch)
