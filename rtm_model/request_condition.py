"""Identify request conditions and their relation tables from approved executions."""

from dataclasses import dataclass, replace
from itertools import combinations, product

from rtm_service.versioned_execution import request_identity

from .discovery import Condition, compare
from .joint_probes import contrasts

PROFILE_COUNT = 8
MAX_COMPOUND_THRESHOLDS = 64
MAX_COMPOUND_CONDITIONS = 512


@dataclass(frozen=True)
class Candidate:
    field: tuple[str, ...] | None
    threshold: int | None
    partitions: dict[int, int]
    operation: str | None = None
    terms: tuple[Condition, ...] = ()

    def expression(self):
        if self.field is None:
            return None
        if self.operation is None:
            return condition_expression(compare(self.field, "<", self.threshold))
        return {"operator": self.operation, "terms": [condition_expression(term) for term in self.terms]}

    def guard_fields(self):
        if self.operation is not None:
            return tuple(term.name for term in self.terms)
        return () if self.field is None else (self.field,)

    def consistent_tables(self, profiles, evidence):
        tables = ({},) if self.field is None else ({}, {})
        for point, outcome in evidence.items():
            seen = tables[self.partitions[point]]
            cell = profiles[point]
            if seen.setdefault(cell, outcome) != outcome:
                return None
        return tables


def condition_expression(term):
    result = {"path": list(term.name[2:]), "operator": ">=" if term.invert else "<", "threshold": term.threshold}
    if term.name[1] == "context":
        result["location"] = "context"
    return result


def candidate_partitions(requests):
    fields = set.intersection(*(set(row) for row in requests.values()))
    for field in sorted(fields):
        values = sorted({row[field] for row in requests.values()})
        for threshold in values[1:]:
            condition = compare(field, "<", threshold)
            partitions = {point: int(condition.holds(row)) for point, row in requests.items()}
            yield Candidate(field, threshold, partitions)


def compound_partitions(thresholds):
    if len(thresholds) > MAX_COMPOUND_THRESHOLDS:
        raise ValueError(f"Compound request discovery supports up to {MAX_COMPOUND_THRESHOLDS} numeric thresholds.")
    corners = tuple(product((0, 1), repeat=2))
    for first, second in combinations(thresholds, 2):
        if first.field == second.field:
            continue
        pairs = {point: (left, second.partitions[point]) for point, left in first.partitions.items()}
        if len(set(pairs.values())) != len(corners):
            continue
        terms = (compare(first.field, "<", first.threshold), compare(second.field, "<", second.threshold))
        for corner in corners:
            polarities = tuple(replace(term, invert=bit == 0) for term, bit in zip(terms, corner, strict=True))
            yield Candidate(first.field, first.threshold, {point: int(pair == corner) for point, pair in pairs.items()},
                            "and", polarities)
        yield Candidate(first.field, first.threshold, {point: a ^ b for point, (a, b) in pairs.items()}, "xor", terms)


def condition_candidates(points, active, *, compound=False):
    requests = {point: {field: value for field, value in points[point].items()
                        if field[:2] in (("value", "request"), ("value", "context"))} for point in active}
    if not requests:
        return ()
    thresholds = tuple(candidate_partitions(requests))
    candidates = [Candidate(None, None, dict.fromkeys(active, 0)), *thresholds]
    if compound:
        for index, candidate in enumerate(compound_partitions(thresholds), 1):
            if index > MAX_COMPOUND_CONDITIONS:
                raise ValueError(f"Compound request discovery supports up to {MAX_COMPOUND_CONDITIONS} candidate combinations.")
            candidates.append(candidate)
    return tuple(candidates)


def version_space(candidates, profiles, evidence):
    state = []
    for candidate in candidates:
        if (tables := candidate.consistent_tables(profiles, evidence)) is not None:
            count = 1 << (len(tables) * PROFILE_COUNT - sum(map(len, tables)))
            state.append((candidate, tables, count))
    return state


def outcomes(state, profile, point):
    supports = [0, 0]
    for candidate, tables, count in state:
        value = tables[candidate.partitions[point]].get(profile)
        if value is None:
            supports[0] += count // 2
            supports[1] += count // 2
        else:
            supports[value] += count
    return tuple(supports)


def distinguishing_point(state, profiles, observed, *, prioritize_contrasts=False):
    scores = {}
    for point in sorted(profiles.keys() - observed):
        profile = profiles[point]
        spread = min(outcomes(state, profile, point))
        if not spread:
            continue
        confirmed = [0, 0]
        if prioritize_contrasts:
            for candidate, tables, _ in state:
                if (value := tables[candidate.partitions[point]].get(profile)) is not None:
                    confirmed[value] += 1
        scores[point] = (min(confirmed), spread)
    return max(scores, key=scores.__getitem__) if scores else None


def mask_field(payload, path):
    if not path:
        return None
    return {key: mask_field(value, path[1:]) if key == path[0] else value for key, value in payload.items()}


def guard_identity(request, field):
    payload, context = request["payload"], request["context"]
    if field[1] == "context":
        context = mask_field(context, field[2:])
    else:
        payload = mask_field(payload, field[2:])
    return request_identity(payload, context)


class RequestConditionGrid:
    def __init__(self, points, input_state, columns, evidence, requests, *, candidates=None):
        self.points = points
        self.requests = requests
        self.names = tuple(sorted(columns))
        self.profiles = {}
        self.events = {}
        self.state = []
        if len(self.names) != 3 or any(not set(column) <= {0, 1} for column in columns.values()):
            return

        active = {index for index, point in enumerate(points) if point[input_state] == 1}
        if not active:
            return
        self.profiles = {point: sum(columns[name][point] << bit for bit, name in enumerate(reversed(self.names)))
                         for point in sorted(active)}
        observed = {}
        for identity, event in evidence:
            if event.point not in active:
                if event.rejected:
                    return
                continue
            if observed.setdefault(event.point, event.rejected) != event.rejected:
                return
            self.events[identity] = event
        if not observed:
            return
        candidates = condition_candidates(points, active) if candidates is None else candidates
        self.state = version_space(candidates, self.profiles, observed)
        self.observed = observed

    def next_query(self, discovery, read_sources, *, prioritize_contrasts=False):
        if not self.state:
            return None
        point = distinguishing_point(self.state, self.profiles, self.observed.keys(), prioritize_contrasts=prioritize_contrasts)
        if point is not None:
            anchor = min(self.observed, key=lambda index: ((self.profiles[index] ^ self.profiles[point]).bit_count(), index))
            return discovery.joint_check(anchor, point)
        _, repair = self.qualify(read_sources)
        if repair is None:
            return None
        anchor, point, excluded = repair
        return discovery.joint_check(anchor, point, independent_of_sources=excluded)

    def complete_tables(self):
        if not self.state or any(count != 1 for _, _, count in self.state):
            return None
        if len(self.state) == 1:
            candidate, tables, _ = self.state[0]
        else:
            candidate, tables, _ = self.state[0]
            if candidate.field is not None or any(table != tables[0] for _, sides, _ in self.state for table in sides):
                return None
        masks = tuple(sum(outcome << cell for cell, outcome in table.items()) for table in tables)
        return candidate, masks

    def qualify(self, read_sources):
        complete = self.complete_tables()
        if complete is None or read_sources is None:
            return None, None
        candidate, masks = complete
        origins, interventions = {}, {}
        identities = tuple(self.events)
        for start in range(0, len(identities), 256):
            batch = identities[start:start + 256]
            sources = read_sources(batch)
            if not sources.keys() >= set(batch):
                return None, None
            for identity in batch:
                event = self.events[identity]
                origins.setdefault(event.point, set()).add(sources[identity])
                if event.kind == "intervention":
                    interventions.setdefault(event.point, set()).add(sources[identity])

        role_bits = [contrasts(255, mask, 255, width=3) for mask in masks]
        linked = {(side, 1 << bit): [] for side, bits in enumerate(role_bits) for bit, relevant in enumerate(bits) if relevant}
        guards = tuple({point: guard_identity(self.requests[point], field) for point in self.profiles}
                       for field in candidate.guard_fields())
        linked.update({(2, index): [] for index in range(len(guards))})
        if not linked:
            groups = set().union(*origins.values())
            if interventions and len(groups) >= 2:
                return (candidate, masks, ((),)), None
            anchor = min(origins)
            excluded = tuple(sorted(groups)) if len(groups) == 1 else ()
            return None, (anchor, anchor, excluded)

        for left, right in combinations(self.profiles, 2):
            a, b = candidate.partitions[left], candidate.partitions[right]
            first, second = self.profiles[left], self.profiles[right]
            if ((masks[a] >> first) ^ (masks[b] >> second)) & 1 == 0:
                continue
            left_row, right_row = self.points[left], self.points[right]
            if a == b and left_row == right_row and (a, first ^ second) in linked:
                linked[(a, first ^ second)].append((left, right))
            elif a != b and first == second:
                for index, identities in enumerate(guards):
                    if identities[left] == identities[right]:
                        linked[(2, index)].append((left, right))

        if not all(linked.values()):
            return None, None
        repairs = []
        for pairs in linked.values():
            options = []
            for left, right in pairs:
                both_seen = left in origins and right in origins
                if both_seen and any((point in interventions and len(interventions[point] | origins[other]) > 1)
                                     for point, other in ((left, right), (right, left))):
                    break
                for point, anchor in ((left, right), (right, left)):
                    if anchor in origins:
                        excluded = tuple(sorted(origins[anchor])) if len(origins[anchor]) == 1 else ()
                        options.append((0, point, anchor, excluded))
                    else:
                        options.append((1, point, min(origins), ()))
            else:
                repairs.append(min(options))
        if repairs:
            _, point, anchor, excluded = min(repairs)
            return None, (anchor, point, excluded)
        instruments = tuple(tuple(name for name, active in zip(self.names, reversed(bits), strict=True) if active)
                            for bits in role_bits)
        return (candidate, masks, instruments), None
