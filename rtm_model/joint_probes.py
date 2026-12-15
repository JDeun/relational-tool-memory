"""Verification over approved binary instrument profiles."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from itertools import combinations

from .hypothesis_slots import FAMILIES

PROFILES = tuple(range(4))


def contrasts(known, values, interventions, *, width=2):
    confirmed = []
    for index in range(width):
        axis = 1 << index
        pairs = ((point, point ^ axis) for point in range(1 << width) if not point & axis)
        supported = False
        for a, b in pairs:
            pair = (1 << a) | (1 << b)
            if known & pair == pair and (values & pair).bit_count() == 1 and interventions & pair:
                supported = True
                break
        confirmed.append(supported)
    return tuple(confirmed)


SUPPORTED = frozenset(mask for masks in FAMILIES.values() for mask in masks if all(contrasts(15, mask, 15)))


def joint_policy(prior, *, width=2):
    return _policy(tuple(sorted(prior.items())), width)


@lru_cache(maxsize=64)
def _policy(prior, width):
    profiles = range(1 << width)
    full = (1 << len(profiles)) - 1
    supported = {mask for mask, _ in prior if sum(contrasts(full, mask, full, width=width)) == 2}

    @cache
    def choose(known, values, interventions):
        remaining = {mask: mass for mask, mass in prior if mask & known == values}
        if (not remaining.keys() & supported or
                (len(remaining) == 1 and sum(contrasts(known, values, interventions, width=width)) == 2)):
            return Fraction(0), None
        total = sum(remaining.values())
        actions = []
        for profile in profiles:
            bit = 1 << profile
            if interventions & bit:
                continue
            chance = sum(mass for mask, mass in remaining.items() if mask & bit) / total
            expected = Fraction(1)
            for outcome, weight in ((0, 1 - chance), (bit, chance)):
                if weight:
                    cost, _ = choose(known | bit, values | outcome, interventions | bit)
                    expected += weight * cost
            actions.append((expected, profile))
        return min(actions)

    return choose


@lru_cache(maxsize=32)
def _lifted_prior(families, width):
    profiles = range(1 << width)
    pairs = tuple(combinations(reversed(range(width)), 2))
    masses = {}
    for first, second in pairs:
        projected = [2 * ((point >> first) & 1) + ((point >> second) & 1) for point in profiles]
        for name, mass in families:
            masks = FAMILIES[name]
            for mask in masks:
                table = sum(((mask >> cell) & 1) << point for point, cell in enumerate(projected))
                masses[table] = masses.get(table, 0) + Fraction(str(mass)) / (len(pairs) * len(masks))
    if width == 3:
        masses[0] = masses[(1 << len(profiles)) - 1] = Fraction(1, 16)
    return masses


def _independent_check(discovery, point_keys, profiles, groups, histories, values, names, read_sources):
    witnesses = {}
    eligible = [(identity, evidence) for identity, evidence in discovery.evidence
                if point_keys[evidence.point] in histories]
    for begin in range(0, len(eligible), 256):
        batch = eligible[begin:begin + 256]
        sources = read_sources(tuple(identity for identity, _ in batch))
        for identity, evidence in batch:
            if identity not in sources:
                return None
            key = (point_keys[evidence.point], profiles[evidence.point], evidence.kind)
            distinct = witnesses.setdefault(key, set())
            if len(distinct) < 2:
                distinct.add(sources[identity])

    confirmed, candidates = set(), {}
    for key, history in histories.items():
        for index, name in enumerate(reversed(names)):
            axis = 1 << index
            for first in history:
                second = first ^ axis
                pair = (1 << first) | (1 << second)
                if first >= second or second not in history or (values & pair).bit_count() != 1:
                    continue
                left = witnesses.get((key, first, "intervention"), set())
                right = witnesses.get((key, second, "intervention"), set())
                left_sources = left | witnesses.get((key, first, "observation"), set())
                right_sources = right | witnesses.get((key, second, "observation"), set())
                if ((left and right_sources and len(left | right_sources) > 1)
                        or (right and left_sources and len(right | left_sources) > 1)):
                    confirmed.add(name)
                elif len(groups[key]) == 1 << len(names):
                    for target, anchor, sources in ((first, second, right_sources), (second, first, left_sources)):
                        if sources:
                            candidates.setdefault(groups[key][target], {})[name] = (
                                history[anchor][0], sources if len(sources) == 1 else set())
    options = []
    for point, supports in candidates.items():
        needed = tuple(sorted(supports.keys() - confirmed))
        if needed:
            anchor = min(supports[name][0] for name in needed)
            excluded = tuple(sorted(set().union(*(supports[name][1] for name in needed))))
            options.append((-len(needed), len(excluded), point, anchor, needed, excluded))
    if not options:
        return None
    _, _, point, anchor, needed, excluded = min(options)
    return discovery.joint_check(anchor, point, confirmation=needed, independent_of_sources=excluded)


@dataclass
class JointEvidence:
    names: tuple[str, ...]
    profiles: tuple[int, ...]
    groups: dict
    known: int
    values: int
    histories: dict

    def complete_roles(self):
        width = len(self.names)
        size = 1 << width
        if not any(len(history) == size for history in self.histories.values()):
            return ()
        full = (1 << size) - 1
        roles = contrasts(full, self.values, full, width=width)
        return tuple(name for name, active in zip(self.names, reversed(roles), strict=True) if active)


def joint_evidence(discovery, point_keys, inputs, measurements):
    names = tuple(sorted(measurements))
    columns = tuple(measurements[name] for name in names)
    width = len(columns)
    if width not in (2, 3) or any(not set(column) <= {0, 1} for column in columns):
        return None
    profiles = tuple(sum(bit << index for index, bit in enumerate(reversed(row))) for row in zip(*columns, strict=True))
    groups = {}
    for index, key in enumerate(point_keys):
        if inputs[index]:
            groups.setdefault(key, {}).setdefault(profiles[index], index)

    known = values = 0
    histories = {}
    for _, evidence in discovery.evidence:
        index = evidence.point
        if not inputs[index]:
            if evidence.rejected:
                return None
            continue
        profile = profiles[index]
        bit = 1 << profile
        result = evidence.rejected << profile
        if known & bit and values & bit != result:
            return None
        known |= bit
        values |= result
        history = histories.setdefault(point_keys[index], {})
        previous = history.get(profile)
        intervened = evidence.kind == "intervention" or (previous is not None and previous[1])
        anchor = index if previous is None else min(index, previous[0])
        history[profile] = (anchor, intervened)
    return JointEvidence(names, profiles, groups, known, values, histories)


def complete_grid_check(discovery, point_keys, grid, read_sources, *, three_roles=False):
    """Fill one approved cohort before accepting the fitted roles."""
    if grid is None:
        return None
    size = 1 << len(grid.names)
    options = []
    for key, history in grid.histories.items():
        cohort = grid.groups[key]
        if len(cohort) != size:
            continue
        if len(history) == size:
            count = len(grid.complete_roles())
            if read_sources is None or (count != 2 and not (three_roles and count == 3)):
                return None
            return _independent_check(discovery, point_keys, grid.profiles, grid.groups, grid.histories,
                                      grid.values, grid.names, read_sources)
        for profile in cohort.keys() - history.keys():
            distance, anchor = min(((profile ^ other).bit_count(), choice[0]) for other, choice in history.items())
            options.append((-len(history), distance, cohort[profile], anchor))
    if not options:
        return None
    _, _, point, anchor = min(options)
    return discovery.joint_check(anchor, point)


def adaptive_check(discovery, point_keys, inputs, measurements, family_prior, read_sources=None):
    """Return applicability and, if needed, a check in one complete approved cohort."""
    grid = joint_evidence(discovery, point_keys, inputs, measurements)
    if grid is None:
        return False, None
    width = len(grid.names)
    profile_count = 1 << width
    values = grid.values

    prior = {mask: mass for mask, mass in _lifted_prior(tuple(sorted(family_prior.items())), width).items()
             if mask & grid.known == values}
    if not prior:
        return False, None
    choose = joint_policy(prior, width=width)
    candidates = []
    for key, history in grid.histories.items():
        cohort = grid.groups[key]
        if len(cohort) != profile_count:
            continue
        observed = sum(1 << profile for profile in history)
        witnessed = sum(1 << profile for profile, (_, intervened) in history.items() if intervened)
        cost, target = choose(observed, values & observed, witnessed)
        if target is None:
            full = (1 << profile_count) - 1
            supported = any(sum(contrasts(full, mask, full, width=width)) == 2 for mask in prior)
            recovery = (None if read_sources is None or not supported else
                        _independent_check(discovery, point_keys, grid.profiles, grid.groups, grid.histories,
                                           values, grid.names, read_sources))
            return True, recovery
        natural_anchor = min(history, key=lambda profile: ((profile ^ target).bit_count(), history[profile][0]))
        candidates.append((cost, -witnessed.bit_count(), -observed.bit_count(), cohort[target], history[natural_anchor][0]))
    if not candidates:
        return False, None
    _, _, _, point, anchor = min(candidates)
    return True, discovery.joint_check(anchor, point)
