"""Evaluate cumulative and mixture monitors for a late change in probe reliability."""

from fractions import Fraction
from math import comb, log, sqrt

import json
import numpy as np

from rtm_probe_identifiability import blind_transcripts
from rtm_sequential_probe_control import ACTIVE_REFERENCE, APPROVAL_ODDS

RUN = 562
SEED = 56201
TRIALS = 65_536
HORIZON = 128
STRIDE = 16
DEADLINE = 48
STARTS = tuple(range(0, HORIZON, STRIDE))
MISS = HORIZON + 1


def monitor(events):
    good = float(ACTIVE_REFERENCE)
    log_step = np.where(events, log(.5 / good), log(.5 / (1 - good)))
    return first_crossing(log_step, STRIDE)


def first_crossing(log_step, stride):
    trials, horizon = log_step.shape
    starts = len(range(0, horizon, stride))
    missed = horizon + 1
    log_threshold = log(float(APPROVAL_ODDS))
    log_mixture_threshold = log_threshold + log(starts)
    components = np.zeros((trials, starts))
    cumulative, mixture = np.full(trials, missed), np.full(trials, missed)
    for index in range(horizon):
        active = index // stride + 1
        components[:, :active] += log_step[:, index, None]
        crossed_cumulative = components[:, 0] >= log_threshold
        crossed_mixture = np.logaddexp.reduce(components, axis=1) >= log_mixture_threshold
        cumulative[(cumulative == missed) & crossed_cumulative] = index + 1
        mixture[(mixture == missed) & crossed_mixture] = index + 1
    return {"cumulative": cumulative, "mixture": mixture}


def wilson(successes, trials):
    if not trials:
        return None
    z = 1.959963984540054
    p = successes / trials
    midpoint = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * trials)) / trials) / (1 + z * z / trials)
    return [max(0., midpoint - radius), min(1., midpoint + radius)]


def summarize(first, switch):
    if switch is None:
        total = int(np.count_nonzero(first <= HORIZON))
        return {"alarmsBeforeHorizon": total, "alarmRate": total / TRIALS,
                "interval": wilson(total, TRIALS)}
    not_withdrawn = first > switch
    active = int(np.count_nonzero(not_withdrawn))
    detected = int(np.count_nonzero(not_withdrawn & (first <= switch + DEADLINE)))
    delays = first[not_withdrawn] - switch
    return {"earlyAlarms": TRIALS - active, "eligibleAtShift": active, "detectedWithinDeadline": detected,
            "rateWithinDeadline": detected / active, "interval": wilson(detected, active),
            "medianDelayCensoredAtHorizon": float(np.median(delays)),
            "shareUndetectedAtHorizon": float(np.mean(first[not_withdrawn] == MISS))}


def known_onset_upper_bound(alpha):
    """Neyman–Pearson upper bound for a switch revealed at the outset of the window."""
    budget, power = alpha, Fraction(0)
    for agreements in range(DEADLINE + 1):
        count = comb(DEADLINE, agreements)
        under_good = count * ACTIVE_REFERENCE ** agreements * (1 - ACTIVE_REFERENCE) ** (DEADLINE - agreements)
        under_change = count * Fraction(1, 2) ** DEADLINE
        if budget < under_good:
            return power + under_change * budget / under_good
        budget -= under_good
        power += under_change
    return power


def main():
    _, agreements = blind_transcripts()
    rng = np.random.default_rng(SEED)
    baseline = rng.random((TRIALS, HORIZON))
    scenarios = {}
    for key in ("familiar", "drift"):
        scenarios[key] = {name: summarize(first, None) for name, first in
                          monitor(baseline < float(agreements[key])).items()}
    results = {}
    for offset in (0, 32, 64):
        probability = np.full(HORIZON, float(agreements["drift"]))
        probability[offset:] = .5
        results[offset] = {name: summarize(first, offset) for name, first in monitor(baseline < probability).items()}
    accepted = (all(scenarios[panel]["mixture"]["alarmRate"] <= .01 for panel in scenarios) and
                all(results[offset]["mixture"]["rateWithinDeadline"] >= .80 and
                    results[offset]["mixture"]["rateWithinDeadline"] - results[offset]["cumulative"]["rateWithinDeadline"] >= .10
                    for offset in (32, 64)))
    return {"run": RUN, "seed": SEED, "trialsPerPanel": TRIALS, "referenceHorizon": HORIZON,
            "referenceDeadline": DEADLINE, "resets": STARTS, "stable": scenarios, "shifts": results,
            "knownOnsetPowerUpperBound": {"fullAlpha": float(known_onset_upper_bound(Fraction(1, 100))),
                                         "splitAcrossStarts": float(known_onset_upper_bound(Fraction(1, 800)))},
            "passes": accepted}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
