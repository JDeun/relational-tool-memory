"""Test an execution witness carried by a native validator response."""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from configparser import ConfigParser
from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from random import Random
from statistics import mean
from typing import Literal
from xml.etree.ElementTree import fromstring

import rtm_diagnostic_route_revalidation as prior
import rtm_matched_route_revalidation as matched
from pydantic import Field

RUN = 530
NAMESPACE = "rtm/530/native-execution-witness"
COHORTS = {"linked": (512, 21), "imperfect": (256, 18), "unbound": (256, 6),
           "markedStale": (192, 9), "unmarkedStale": (256, 9), "legacyAlias": (256, 9)}
NOMINAL = tuple(prior.GROUPS)
HIDDEN = ("unmarkedStale", "legacyAlias")
SITES = sum(size for size, _ in COHORTS.values())
REQUESTS = SITES * matched.FAMILIES
ACTIONS = (*prior.ACTIONS, "execution-witness")
WITNESS = ACTIONS.index("execution-witness")
COMMON = ACTIONS.index("common")
METHODS = ("fixed", "greedy", "versionGuard", "witness")
SITE_TEMPLATES = tuple((group, accuracy) for group, (count, accuracy) in COHORTS.items() for _ in range(count))


class WitnessRequest(prior.Request):
    episode: int = Field(ge=0, lt=REQUESTS)
    action: Literal["validate", "anchor", "trace", "common", "common-peer",
                    "lane-0", "lane-1", "lane-2", "lane-3", "execution-witness"]


API = {**prior.API, "paths": {prior.ROUTE: {"post": {
    "requestBody": {"content": {"application/json": {"schema": WitnessRequest.model_json_schema()}}}}
}}}


def masks(lane, aliases):
    active = 1 << lane
    return ((active, 6), (15, 1), (15 ^ active, 1)) if aliases else ((active, 7), (15 ^ active, 1))


@lru_cache(maxsize=SITES)
def site_population(site):
    group, accuracy = SITE_TEMPLATES[site]
    rng = Random(f"{NAMESPACE}/{site}")
    lane, old, changed = rng.randrange(4), rng.randrange(2), rng.randrange(2)
    traced = rng.choices(range(4), weights=[accuracy if x == lane else (24 - accuracy) // 3 for x in range(4)])[0]
    common, peer = prior.provider_reads(lane, changed, changed ^ int(rng.randrange(4) == 0), group != "unbound")
    diagnostics = (traced, common, peer,
                   *(changed ^ int(rng.randrange(8) == 0) if x == lane else rng.randrange(2) for x in range(4)))
    options, weights = zip(*masks(lane, group == "legacyAlias"), strict=True)
    marker = rng.choices(options, weights=weights)[0]
    return (group, old, changed, diagnostics), lane, marker


def world(episode):
    return site_population(episode // matched.FAMILIES)[0]


def read_native_marker(kind, payload):
    if kind == "xml":
        return int(fromstring(f'<item stage="{payload}"/>').attrib["stage"])
    if kind == "ini":
        parser = ConfigParser()
        parser.read_string(f"[entry]\nstage={payload}\n")
        return parser.getint("entry", "stage")
    if kind == "csv":
        row = next(csv.reader([f'stage,"{payload}"'], strict=True))
        return int(row[1])
    with localcontext() as context:
        context.traps[Inexact] = True
        return int(Decimal(f"{payload}.0").quantize(Decimal("1")))


def resolve(*, episode, version, action, profile, sequence):
    population, _, marker = site_population(episode // matched.FAMILIES)
    kind = prior.TOOLS[episode % matched.FAMILIES]
    epoch = 1 if population[0] == "markedStale" else matched.ACTIVE_EPOCH
    if action != "execution-witness":
        return prior.resolve_case(population, kind, NAMESPACE, episode=episode, version=version,
                                  action=action, profile=profile, sequence=sequence, route_epoch=epoch)
    parsed_sequence, parsed_marker = divmod(read_native_marker(kind, 16 * sequence + marker), 16)
    assert parsed_sequence == sequence
    traced = population[3][0]
    result = {"rejected": 0, "readRoute": traced, "witnessed": bool(parsed_marker & (1 << traced)),
              "diagnosticEpoch": epoch}
    query = {"episode": episode, "version": version, "action": action, "profile": profile, "sequence": sequence}
    return {**result, "receipt": prior.identity(query, result, NAMESPACE), "sequence": sequence}


def reading(receipt, action):
    if action == WITNESS:
        assert type(receipt["witnessed"]) is bool and receipt["readRoute"] in range(4)
        assert receipt["diagnosticEpoch"] == matched.ACTIVE_EPOCH
        return 2 * receipt["readRoute"] + receipt["witnessed"]
    return prior.reading(receipt, action)


def circuit(accuracy, *, aliases=False):
    for lane, changed, traced in product(range(4), range(2), range(4)):
        route_mass = accuracy if lane == traced else (24 - accuracy) // 3
        for observations in product((0, 1), repeat=5):
            weight = route_mass * (3 if observations[0] == changed else 1)
            for index, bit in enumerate(observations[1:]):
                weight *= (7 if bit == changed else 1) if index == lane else 4
            common, peer = prior.provider_reads(lane, changed, observations[0], accuracy != 6)
            for marker, frequency in masks(lane, aliases):
                witness = 2 * traced + bool(marker & (1 << traced))
                yield (traced, common, peer, *observations[1:], witness), changed, weight * frequency


@lru_cache(maxsize=2)
def controls(bound):
    states = list(circuit(21 if bound else 6))
    groups = [prior.partition(states, action) for action in range(len(ACTIONS))]

    def best_second(branch, first):
        return min((a for a in range(len(ACTIONS)) if a != first), key=lambda a: (prior.risk(branch, a), a))

    greedy = min(range(len(ACTIONS)), key=lambda a: (prior.risk(states, a), a))
    fixed, fixed_second = min(combinations(range(len(ACTIONS)), 2),
                              key=lambda pair: (sum(prior.risk(b, pair[1]) for b in groups[pair[0]].values()), pair))
    plans = {"fixed": (fixed, dict.fromkeys(groups[fixed], fixed_second)),
             "greedy": (greedy, {fv: best_second(branch, greedy) for fv, branch in groups[greedy].items()})}
    table = {(first, fv, other, ov): prior.likelihood(outcome)
             for first, branches in enumerate(groups) for fv, branch in branches.items()
             for other in range(len(ACTIONS)) if other != first
             for ov, outcome in prior.partition(branch, other).items()}
    return plans, table


def conservative_reliability(witnessed, *, sensitivity=Fraction(7, 8)):
    hit = Fraction(3, 8)
    false_positive = Fraction(1, 4)
    positive_on_hit = sensitivity if witnessed else 1 - sensitivity
    positive_on_miss = false_positive if witnessed else 1 - false_positive
    posterior = hit * positive_on_hit / (hit * positive_on_hit + (1 - hit) * positive_on_miss)
    return Fraction(1, 2) + Fraction(3, 8) * posterior


@lru_cache(maxsize=4)
def plans_for(bound, current):
    plans, table = controls(bound)
    _, legacy, original_table = prior.calibrated(bound)
    legacy_arm = "adaptive" if current else "greedy"
    if not bound or not current:
        return {**plans, "versionGuard": legacy[legacy_arm], "witness": legacy["greedy"]}, {**table, **original_table}
    candidate = {}
    witness_table = {}
    active_probability = {witnessed: conservative_reliability(witnessed) for witnessed in (False, True)}
    for observed in range(8):
        route, witnessed = divmod(observed, 2)
        reliability = active_probability[bool(witnessed)]
        next_action = ACTIONS.index(f"lane-{route}") if reliability > Fraction(3, 4) else COMMON
        reliability = max(reliability, Fraction(3, 4))
        candidate[observed] = next_action
        witness_table[WITNESS, observed, next_action, 0] = 1 - reliability
        witness_table[WITNESS, observed, next_action, 1] = reliability
    assert not any(first == WITNESS for first, _ in plans.values())
    return {**plans, "versionGuard": legacy[legacy_arm], "witness": (WITNESS, candidate)}, {
        **table, **original_table, **witness_table
    }


def strategy_for(anchor):
    return plans_for(anchor["routeBound"], anchor["diagnosticEpoch"] == matched.ACTIVE_EPOCH)


def preflight():
    results = {}
    for group, (_, accuracy) in COHORTS.items():
        plans, table = plans_for(group != "unbound", group != "markedStale")
        states = list(circuit(accuracy, aliases=group == "legacyAlias"))
        source_mass = prior.mass(states)
        by_method = {}
        for method, (first, follow) in plans.items():
            loss = Fraction()
            for signals, changed, weight in states:
                next_action = follow[signals[first]]
                probability = table[first, signals[first], next_action, signals[next_action]]
                loss += weight * (probability - changed) ** 2
            by_method[method] = float(Fraction(3, 4) * loss / source_mass)
        results[group] = by_method
    return {"expectedBrier": results, "positiveLaneReliability": str(conservative_reliability(True)),
            "negativeLaneReliability": str(conservative_reliability(False)),
            "proposedLowerSensitivityReliability": str(conservative_reliability(True, sensitivity=Fraction(3, 4))),
            "referenceActions": {str(bound): {name: (ACTIONS[first], sorted({ACTIONS[a] for a in follow.values()}))
                                              for name, (first, follow) in controls(bound)[0].items()}
                                 for bound in (True, False)}}


def ranking(sites, comparator):
    return matched.paired(sites, comparator, candidate="witness")


def summarize(rows):
    sites = defaultdict(list)
    for row in rows:
        sites[row["world"] // matched.FAMILIES].append(row)
    assert len(sites) * matched.FAMILIES == len(rows)
    cohorts = defaultdict(list)
    discordant = []
    counts = defaultdict(lambda: dict(hits=0, misses=0, confirmedHit=0, confirmedMiss=0))
    for site, block in sites.items():
        assert {row["tool"] for row in block} == set(prior.TOOLS)
        assert sum(row["transport"] == "openapi" for row in block) == matched.FAMILIES // 2
        group = block[0]["group"]
        cohorts[group].append(block)
        shared = [{key: value for key, value in row.items() if key not in ("world", "tool", "transport")} for row in block]
        if any(matched.structural(row) != matched.structural(shared[0]) for row in shared[1:]):
            discordant.append(site)
        if block[0]["arms"]["witness"]["first"] == WITNESS:
            _, active, mask = site_population(site)
            receipt = block[0]["arms"]["witness"]["firstReceipt"]
            traced = receipt["readRoute"]
            assert receipt["witnessed"] == bool(mask & (1 << traced))
            hit = traced == active
            counts[group]["hits" if hit else "misses"] += 1
            counts[group]["confirmedHit" if hit else "confirmedMiss"] += receipt["witnessed"]
    for group, (count, _) in COHORTS.items():
        assert len(cohorts[group]) == count
    nominal = [site for group in NOMINAL for site in cohorts[group]]
    panels = {"nominal": nominal, **cohorts}
    scores = {group: {arm: mean(matched.probability_loss(row, arm) for site in selected for row in site)
                      for arm in METHODS}
              for group, selected in panels.items()}
    nominal_gain = {arm: ranking(nominal, arm) for arm in ("fixed", "greedy")}
    nominal_regression = max(scores[group]["witness"] - scores[group]["versionGuard"] for group in (*NOMINAL, "markedStale"))
    hidden = {group: {arm: ranking(cohorts[group], arm) for arm in ("versionGuard", "greedy")} for group in HIDDEN}
    nominal_pass = all(matched.minimum_gain(diff) for diff in nominal_gain.values()) and nominal_regression <= .005
    hidden_pass = {group: matched.minimum_gain(ranking_by_arm["versionGuard"]) and ranking_by_arm["greedy"]["gain"] >= -.005
                   for group, ranking_by_arm in hidden.items()}
    return {"brier": scores, "nominalGain": nominal_gain, "hiddenGain": hidden, "maxLegacyRegression": nominal_regression,
            "nominalAccepted": nominal_pass, "hiddenAccepted": hidden_pass,
            "adopt": nominal_pass and all(hidden_pass.values()) and not discordant,
            "witnessCounts": dict(counts), "discordantSites": discordant,
            "actualCallsPerExecution": 2 * len(METHODS) + 10,
            "changedOnCorrection": sum(row["correction"]["changed"] for row in rows)}


def capture(calls, release):
    result = prior.capture(calls, REQUESTS, namespace=NAMESPACE, world_for=world, transport_for=matched.transport_for,
                           strategy_for=strategy_for, summarize_rows=summarize, correction_arm="witness",
                           actions=ACTIONS, read_receipt=reading)
    return {**result, "run": RUN, "release": release, "independentSites": SITES, "preflight": preflight()}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--audit", help="Gzipped archive filename or '-' for standard input")
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        prior.stdio(resolve, structured=True, payload_model=WitnessRequest)
    elif args.preflight:
        print(json.dumps(preflight(), sort_keys=True))
    elif args.release is None:
        parser.error("The evaluated release hash is required.")
    elif args.audit:
        source = sys.stdin.buffer if args.audit == "-" else args.audit
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            archived = json.load(stream)
        result = capture(dict.fromkeys(("openapi", "mcp"), lambda payload: resolve(**payload)), args.release)
        assert result == archived
        print(json.dumps({"auditedSites": result["independentSites"], "seals": result["seal"]}, sort_keys=True))
    else:
        with matched.persistent_http_tool(publication=API, provider=resolve) as http:
            with prior.mcp_tool(__file__, structured=True) as mcp:
                result = capture({"openapi": http, "mcp": mcp}, args.release)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
