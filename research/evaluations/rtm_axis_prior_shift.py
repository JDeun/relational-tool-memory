"""Compare a frozen axis memory and direct beliefs when constant policies appear."""

import argparse
import gzip
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

import torch

import rtm_grouped_memory_training as grouped
import rtm_signed_route_transfer as signed
from rtm_model.axis_memory import AxisMemory
from rtm_model.hypothesis_slots import FAMILIES, HypothesisSlots
from rtm_model.schema_relation import supported_relation

RUN = 553
NAMESPACE = "rtm/553/omitted-constant-policy"
PER_PANEL = 256
PRIOR = {"one-context": .25, "conjunction": .50, "exclusive": .25}
METHODS = ("registered", "empirical", "axis", "exact")


def regime_prior(shifted):
    counts = [0.] * 16
    family_share = .75 if shifted else 1.
    for name, masks in FAMILIES.items():
        for mask in masks:
            counts[mask] = PRIOR[name] * family_share / len(masks)
    if shifted:
        counts[0] = counts[15] = .125
    return counts


@cache
def world(episode):
    shifted, site = divmod(episode, PER_PANEL)
    rng = Random(f"{NAMESPACE}/{'shifted' if shifted else 'ordinary'}/{site}")
    kind = site % len(signed.TOOLS)
    hidden = rng.randrange(4)
    mask = rng.choices(range(16), weights=regime_prior(shifted), k=1)[0]
    return kind, mask, hidden, bool(shifted)


def native_provider(*, episode, profile, malformed, sequence):
    assert 0 <= episode < 2 * PER_PANEL and 0 <= profile < 4 and 0 <= sequence < 10000
    kind, mask, _, _ = world(episode)
    rejected = signed.native(kind, bool(malformed and mask & (1 << profile)), episode * 10000 + sequence)
    receipt = sha256(f"{NAMESPACE}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": receipt}


def observe(call, episode, *, namespace=NAMESPACE, world_policy=world):
    kind, _, hidden, _ = world_policy(episode)
    support, captured = [], []
    for i, (point, defect, group, role) in enumerate(grouped.layout(namespace, episode, hidden)):
        packet = grouped.take(call, namespace, episode, point, defect, i)
        row = grouped.row_for(kind, i, point, defect, group, role, packet["rejected"])
        support.append(row)
        captured.append({"execution": packet, "descriptor": row.descriptor, "role": role, "source": group})
    return support, captured


def predict(memory, hypotheses, empirical, episode, rows):
    kind, _, hidden, shifted = world(episode)
    query = grouped.context(kind, hidden, 1)
    exact, = grouped.probabilities(regime_prior(shifted), rows, ((hidden, 1),))
    belief = hypotheses.restore(rows)
    if belief is None or not supported_relation(rows, query):
        return dict.fromkeys(METHODS), exact
    registered, _ = hypotheses.read(belief, query)
    direct, = grouped.probabilities(empirical[kind], rows, ((hidden, 1),))
    _, values, ready = memory.project(rows).scores((query,))
    candidate = float(values[0]) if bool(ready[0]) else None
    return dict(zip(METHODS, (registered, direct, candidate, exact), strict=True)), exact


def summarize(rows):
    panels = {"all": rows, "ordinary": [row for row in rows if not row["shifted"]],
              "shifted": [row for row in rows if row["shifted"]],
              "constant": [row for row in rows if row["constant"]]}
    results = {}
    for name, cohort in panels.items():
        values, regrets = {}, {}
        for method in METHODS:
            probabilities = [row["predictions"][method] for row in cohort]
            outcomes = [row["outcome"]["rejected"] for row in cohort]
            values[method] = grouped.score(probabilities, outcomes)
            if name != "constant":  # The exact posterior here conditions on the regime, not the reveal of the mask family.
                regrets[method] = mean(((.5 if p is None else p) - row["expected"]) ** 2
                                       for p, row in zip(probabilities, cohort, strict=True))
        differences = []
        for row in cohort:
            outcome = row["outcome"]["rejected"]
            prior, axis = (row["predictions"][method] for method in ("empirical", "axis"))
            differences.append(((.5 if prior is None else prior) - outcome)**2
                               - ((.5 if axis is None else axis) - outcome)**2)
        results[name] = {"sites": len(cohort), "scores": values, "excessExpectedRisk": regrets,
                         "axisOverEmpirical": {"gain": mean(differences), "interval": grouped.confidence_interval(differences)}}
    return results


def evaluate(weights, training, calls, release):
    memory = AxisMemory.load(weights)
    log = json.loads(training.read_text())
    assert memory.weights_digest == log["runs"]["equivariant"]["sha256"]
    empirical = [[float(value) + .5 for value in row] for row in log["histogram"]]
    hypotheses = HypothesisSlots(PRIOR)
    archive = []
    for episode in range(PER_PANEL * 2):
        kind, _, hidden, shifted = world(episode)
        transport = ("openapi", "mcp")[(episode // len(signed.TOOLS)) % 2]
        rows, support = observe(calls[transport], episode)
        predictions, expected = predict(memory, hypotheses, empirical, episode, rows)
        archive.append({"episode": episode, "transport": transport, "tool": signed.TOOLS[kind], "shifted": shifted,
                        "query": hidden, "observations": support, "predictions": predictions, "expected": expected})
    sealed = grouped.seal(archive)
    for episode, row in enumerate(archive):
        _, mask, _, _ = world(episode)
        row["outcome"] = grouped.take(calls[row["transport"]], NAMESPACE, episode, row["query"], 1, 100)
        assert row["outcome"]["rejected"] == (mask >> row["query"]) & 1
        row["constant"] = mask in (0, 15)
    assert sealed == grouped.seal([{k: v for k, v in row.items() if k not in ("outcome", "constant")}
                                  for row in archive])
    return {"run": RUN, "release": release, "weights": memory.weights_digest, "forecastSeal": sealed,
            "summary": summarize(archive), "rows": archive}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(native_provider, name="Validation across known and constant policies",
                      structured=True, payload_model=grouped.Probe)
        return
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as stream:
            archived = json.load(stream)
        calls = dict.fromkeys(("openapi", "mcp"), lambda payload: native_provider(**payload))
        evaluated = evaluate(args.weights, args.training, calls, archived["release"])
        assert json.loads(json.dumps(evaluated)) == archived
        print(json.dumps({"run": RUN, "verifiedPolicies": len(evaluated["rows"]),
                          "forecastSeal": evaluated["forecastSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(native_provider, published=grouped.API, endpoint=grouped.ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(args.weights, args.training, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
