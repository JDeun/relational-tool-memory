"""Adaptive verification over four approved binary instrument profiles."""

from fractions import Fraction
from functools import cache, lru_cache

from .hypothesis_slots import FAMILIES

PROFILES = tuple(range(4))


def contrasts(known, values, interventions):
    confirmed = []
    for axis in (1, 2):
        pairs = ((point, point ^ axis) for point in PROFILES if not point & axis)
        supported = False
        for a, b in pairs:
            pair = (1 << a) | (1 << b)
            if known & pair == pair and (values & pair).bit_count() == 1 and interventions & pair:
                supported = True
                break
        confirmed.append(supported)
    return tuple(confirmed)


SUPPORTED = frozenset(mask for masks in FAMILIES.values() for mask in masks if all(contrasts(15, mask, 15)))


def joint_policy(prior):
    return _policy(tuple(sorted(prior.items())))


@lru_cache(maxsize=64)
def _policy(prior):
    @cache
    def choose(known, values, interventions):
        remaining = {mask: mass for mask, mass in prior if mask & known == values}
        if (not remaining.keys() & SUPPORTED or
                (len(remaining) == 1 and all(contrasts(known, values, interventions)))):
            return Fraction(0), None
        total = sum(remaining.values())
        actions = []
        for profile in PROFILES:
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
        for axis, name in zip((2, 1), names, strict=True):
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
                elif len(groups[key]) == len(PROFILES):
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


def adaptive_check(discovery, point_keys, inputs, measurements, family_prior, read_sources=None):
    """Return applicability and, if needed, a check in one complete approved cohort."""
    columns = tuple(values for _, values in sorted(measurements.items()))
    if len(columns) != 2 or any(not set(column) <= {0, 1} for column in columns):
        return False, None
    profiles = tuple(2 * first + second for first, second in zip(*columns, strict=True))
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
                return False, None
            continue
        profile = profiles[index]
        bit = 1 << profile
        result = evidence.rejected << profile
        if known & bit and values & bit != result:
            return False, None
        known |= bit
        values |= result
        history = histories.setdefault(point_keys[index], {})
        previous = history.get(profile)
        intervened = evidence.kind == "intervention" or (previous is not None and previous[1])
        anchor = index if previous is None else min(index, previous[0])
        history[profile] = (anchor, intervened)

    prior = {mask: Fraction(str(family_prior[family])) / len(masks) for family, masks in FAMILIES.items()
             for mask in masks if mask & known == values}
    if not prior:
        return False, None
    choose = joint_policy(prior)
    candidates = []
    for key, history in histories.items():
        cohort = groups[key]
        if len(cohort) != len(PROFILES):
            continue
        observed = sum(1 << profile for profile in history)
        witnessed = sum(1 << profile for profile, (_, intervened) in history.items() if intervened)
        cost, target = choose(observed, values & observed, witnessed)
        if target is None:
            recovery = (None if read_sources is None or not prior.keys() & SUPPORTED else
                        _independent_check(discovery, point_keys, profiles, groups, histories, values,
                                           sorted(measurements), read_sources))
            return True, recovery
        natural_anchor = min(history, key=lambda profile: ((profile ^ target).bit_count(), history[profile][0]))
        candidates.append((cost, -witnessed.bit_count(), -observed.bit_count(), cohort[target], history[natural_anchor][0]))
    if not candidates:
        return False, None
    _, _, _, point, anchor = min(candidates)
    return True, discovery.joint_check(anchor, point)
