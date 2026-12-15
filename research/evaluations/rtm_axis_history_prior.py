"""Select an operating prior from sparse earlier physical executions."""

import argparse
import gzip
from functools import cache
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from random import Random
from statistics import mean
import sys

import torch

import rtm_axis_prior_shift as prior
import rtm_grouped_memory_training as grouped
import rtm_signed_route_transfer as signed
from rtm_model.axis_memory import AxisMemory
from rtm_model.hypothesis_slots import HypothesisSlots
from rtm_model.schema_relation import supported_relation

RUN = 554
NAMESPACE = "rtm/554/history-conditioned-relation"
PANELS = ("ordinary", "shifted", "reversed")
PER_PANEL = 192
PAIRS = ((0, 1), (0, 3), (1, 2), (2, 3), (0, 2), (1, 3), (0, 1), (0, 3))
METHODS = ("registered", "empirical", "axis", "historyBlend", "historyExact")
DISTRIBUTIONS = (prior.regime_prior(False), prior.regime_prior(True))


@cache
def scenario(episode):
    panel, site = divmod(episode, PER_PANEL)
    rng = Random(f"{NAMESPACE}/{PANELS[panel]}/{site}")
    earlier = rng.randrange(2) if panel == 2 else panel
    current = 1 - earlier if panel == 2 else earlier
    held = rng.randrange(4)
    past = tuple(rng.choices(range(16), weights=DISTRIBUTIONS[earlier], k=len(PAIRS)))
    mask = rng.choices(range(16), weights=DISTRIBUTIONS[current], k=1)[0]
    return (site % len(signed.TOOLS), mask, held, bool(current)), past


def world(episode):
    return scenario(episode)[0]


def native_provider(*, episode, profile, malformed, sequence):
    assert 0 <= episode < len(PANELS) * PER_PANEL and 0 <= profile < 4 and 0 <= sequence < 10000
    (kind, mask, _, _), past = scenario(episode)
    if 1000 <= sequence < 1000 + 2 * len(PAIRS):
        position, side = divmod(sequence - 1000, 2)
        assert profile == PAIRS[position][side] and malformed
        mask = past[position]
    rejected = signed.native(kind, bool(malformed and mask & (1 << profile)), episode * 10000 + sequence)
    receipt = sha256(f"{NAMESPACE}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": receipt}


def probability(distribution, evidence):
    return sum(weight for mask, weight in enumerate(distribution)
               if all(mask >> point & 1 == value for point, value in evidence))


def prior_after_history(history):
    evidence = [tuple((point, outcome["rejected"]) for point, outcome in zip(pair, checks, strict=True))
                for pair, checks in zip(PAIRS, history, strict=True)]
    ordinary, shifted = (prod(probability(distribution, pair) for pair in evidence) for distribution in DISTRIBUTIONS)
    return .125 + .75 * shifted / (shifted + ordinary)


def forecast(memory, model, empirical, episode, rows, before):
    kind, _, hidden, _ = world(episode)
    descriptor = grouped.context(kind, hidden, 1)
    belief = model.restore(rows)
    if belief is None or not supported_relation(rows, descriptor):
        return dict.fromkeys(METHODS), before, None

    current = {((row.descriptor[4] << 1) | row.descriptor[5], row.rejected) for row in rows if row.descriptor[-1]}
    ordinary, shifted = (probability(distribution, current) for distribution in DISTRIBUTIONS)
    weighted = before * shifted
    after = weighted / (weighted + (1 - before) * ordinary)
    registered, _ = model.read(belief, descriptor)
    direct, = grouped.probabilities(empirical[kind], rows, ((hidden, 1),))
    exact, = grouped.probabilities(tuple((1 - before) * a + before * b for a, b in zip(*DISTRIBUTIONS, strict=True)),
                                   rows, ((hidden, 1),))
    _, values, supported = memory.project(rows).scores((descriptor,))
    axis = float(values[0]) if bool(supported[0]) else None
    blend = (1 - after) * registered + after * axis if axis is not None else None
    return dict(zip(METHODS, (registered, direct, axis, blend, exact), strict=True)), before, after


def loss(row, method):
    probability = row["predictions"][method]
    return ((.5 if probability is None else probability) - row["outcome"]["rejected"]) ** 2


def summary(rows):
    subsets = {"all": rows, "persisting": [row for row in rows if row["panel"] != "reversed"]}
    subsets.update({panel: [row for row in rows if row["panel"] == panel] for panel in PANELS})
    summary = {}
    for panel, cohort in subsets.items():
        outcomes = [row["outcome"]["rejected"] for row in cohort]
        scores = {arm: grouped.score([row["predictions"][arm] for row in cohort], outcomes) for arm in METHODS}
        pairs = {}
        for arm in ("empirical", "axis", "historyExact"):
            delta = [loss(row, arm) - loss(row, "historyBlend") for row in cohort]
            pairs[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        summary[panel] = {"scores": scores, "historyBlendOver": pairs,
                          "estimatedShiftMean": mean(row["historyPrior"] for row in cohort)}
    return summary


def evaluate(weights, training, calls, release, *, fixed_prior=None):
    memory = AxisMemory.load(weights)
    log = json.loads(training.read_text())
    assert memory.weights_digest == log["runs"]["equivariant"]["sha256"]
    empirical = [[value + .5 for value in samples] for samples in log["histogram"]]
    hypotheses = HypothesisSlots(prior.PRIOR)
    result = []
    for episode in range(len(PANELS) * PER_PANEL):
        kind, _, hidden, _ = world(episode)
        transport = ("openapi", "mcp")[episode // len(signed.TOOLS) % 2]
        call = calls[transport]
        history = [[grouped.take(call, NAMESPACE, episode, point, 1, 1000 + 2 * index + side)
                    for side, point in enumerate(pair)] for index, pair in enumerate(PAIRS)]
        support, observed = prior.observe(call, episode, namespace=NAMESPACE, world_policy=world)
        before = prior_after_history(history) if fixed_prior is None else fixed_prior
        predictions, history_prior, current_prior = forecast(memory, hypotheses, empirical, episode, support, before)
        result.append({"episode": episode, "panel": PANELS[episode // PER_PANEL], "tool": signed.TOOLS[kind],
                       "transport": transport, "query": hidden, "history": history, "observations": observed,
                       "historyPrior": history_prior, "currentPrior": current_prior, "predictions": predictions})
    seal = grouped.seal(result)
    for row in result:
        _, mask, _, _ = world(row["episode"])
        row["outcome"] = grouped.take(calls[row["transport"]], NAMESPACE, row["episode"], row["query"], 1, 100)
        assert row["outcome"]["rejected"] == (mask >> row["query"]) & 1
    assert seal == grouped.seal([{k: v for k, v in row.items() if k != "outcome"} for row in result])
    return {"run": RUN, "release": release, "forecastSeal": seal, "weights": memory.weights_digest,
            "summary": summary(result), "rows": result}


def compare_fixed_prior(archived, fixed):
    ignored = {"historyPrior", "currentPrior", "predictions"}
    paired = list(zip(archived["rows"], fixed["rows"], strict=True))
    for adaptive, baseline in paired:
        assert {key: value for key, value in adaptive.items() if key not in ignored} == {
            key: value for key, value in baseline.items() if key not in ignored
        }
    scores = {}
    for panel in ("all", *PANELS):
        cohort = [(adaptive, baseline) for adaptive, baseline in paired if panel in ("all", adaptive["panel"])]
        scores[panel] = {}
        for method in ("historyBlend", "historyExact"):
            delta = [loss(baseline, method) - loss(adaptive, method) for adaptive, baseline in cohort]
            scores[panel][method] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
    return {"run": RUN, "pairedPolicies": len(paired), "fixedShiftPrior": .5, "gainFromHistory": scores}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--fixed-prior-audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(native_provider, name="Read-only validation with earlier policy evidence",
                      structured=True, payload_model=grouped.Probe)
    elif args.audit or args.fixed_prior_audit:
        with gzip.open(args.audit or args.fixed_prior_audit, "rt", encoding="utf-8") as stream:
            archived = json.load(stream)
        calls = dict.fromkeys(("openapi", "mcp"), lambda request: native_provider(**request))
        result = evaluate(args.weights, args.training, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        if args.fixed_prior_audit:
            fixed = evaluate(args.weights, args.training, calls, archived["release"], fixed_prior=.5)
            print(json.dumps(compare_fixed_prior(result, fixed), indent=2, sort_keys=True))
        else:
            print(json.dumps({"run": RUN, "verifiedPolicies": len(result["rows"]), "forecastSeal": result["forecastSeal"]},
                             sort_keys=True))
    else:
        with (grouped.http_tool(native_provider, published=grouped.API, endpoint=grouped.ROUTE, structured=True) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = evaluate(args.weights, args.training, {"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
            stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
