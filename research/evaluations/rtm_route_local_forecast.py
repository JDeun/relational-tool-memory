"""Fit route/version-specific distributions using verified, censored parser runs."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import rtm_clean_input_admission as geometry
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_paired_stage_policy as paired
import rtm_route_conditioned_intervention as intervention
import rtm_stage_experience_mixture as experience
import rtm_staged_relation_prior as memory
import torch
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

RUN = 604
NAMESPACE = "rtm/604/route-local-conditional-forecast"
BASE_CASES = 192
CALIBRATION_CASES = 224
PER_PANEL = 256
PANELS = ("knownStructures", "unseenStructures", "revisedUnseenStructures")
VERSIONS = ("parser-v1", "parser-v2")
TOOLS = (*experience.TOOLS, "csv", "json")
ARMS = ("forecastTrained", "likelihoodTrained", "versionedDirect", "resetDirect", "pooledDirect", "frozenDirect",
        "frozenLearned", "uniform")


class Request(intervention.Request):
    episode: int = Field(ge=0, lt=CALIBRATION_CASES + PER_PANEL * len(PANELS))


API = {"openapi": "3.1.0", "info": {"title": "Versioned local parser validation", "version": "1"},
       "paths": {routes.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}


def family(gate, parser):
    return min(geometry.orbit(gate | (parser << 4)), geometry.orbit(gate | ((parser ^ 15) << 4)))


@cache
def catalog():
    families = {family(gate, parser) for gate in range(1, 16) for parser in range(16)}
    ranked = sorted(families, key=lambda tag: sha256(f"{NAMESPACE}/orbit/{tag}".encode()).digest())
    withheld = set(ranked[::3])
    pools = {gate: tuple(tuple(mask for mask in range(16) if (family(gate, mask) in withheld) == novel)
                        for novel in (False, True)) for gate in range(1, 16)}
    return {gate: choices for gate, choices in pools.items() if all(choices)}


def version(episode):
    revised = BASE_CASES <= episode < CALIBRATION_CASES or episode >= CALIBRATION_CASES + 2 * PER_PANEL
    return VERSIONS[int(revised)]


def parameters(episode):
    if episode < CALIBRATION_CASES:
        return "calibration", episode, (0, 1, 2)
    panel, site = divmod(episode - CALIBRATION_CASES, PER_PANEL)
    return PANELS[panel], site, (3, 4, 5, 6)


def transport(episode):
    _, site, tools = parameters(episode)
    return stage.TRANSPORTS[(site // (2 * len(tools))) % 2]


def weight(gate, parser, route):
    if route == 0:
        return 2 ** (4 - (gate ^ parser).bit_count())
    opposite = sum(((gate >> point) & 1) << (point ^ 3) for point in range(4))
    diagonals = sum(((parser >> point) ^ (parser >> (point ^ 3))) & 1 for point in range(2))
    return 2 ** (4 - (opposite ^ parser).bit_count()) * 2 ** (2 - diagonals)


@cache
def world(episode):
    panel, site, tools = parameters(episode)
    generator = Random(f"{NAMESPACE}/case/{episode}")
    gate = generator.choice(tuple(catalog()))
    choices = catalog()[gate][int(panel in PANELS[1:])]
    inversion = 15 if version(episode) == VERSIONS[1] else 0
    masks = tuple(generator.choices(choices, weights=[weight(gate, mask, lane) for mask in choices])[0] ^ inversion
                  for lane in (0, 1))
    query = generator.choice(tuple(point for point in range(4) if gate & (1 << point)))
    siblings = tuple(generator.sample([point for point in range(4) if point != query], 3))
    overrides = generator.randrange(16)
    published = (site % 2) ^ int(bool(overrides & (1 << query)))
    return routes.Policy(panel, gate, masks, published, overrides, query, siblings, tools[site // 2 % len(tools)])


def parse(tool, strict, malformed, sequence):
    if tool < len(experience.TOOLS):
        return experience.execute_parser(tool, strict, malformed, sequence)
    if TOOLS[tool] == "csv":
        try:
            next(csv.reader([f'row-{sequence},"value' + ('' if malformed else '"')], strict=strict))
        except csv.Error:
            return 1
        return 0

    def entries(items):
        if strict and len(dict(items)) != len(items):
            raise ValueError("Repeated JSON member.")
        return dict(items)

    document = f'{{"sample":{sequence},"field":0' + (',"field":1' if malformed else '') + '}'
    try:
        json.loads(document, object_pairs_hook=entries)
    except ValueError:
        return 1
    return 0


def provider(role, **request):
    episode, phase = request["episode"], request["phase"]
    preview = phase == "preview"
    if preview != (request["path"] in (0, 1)) or (preview and request["profile"] == world(episode).query):
        raise ToolProtocolError("The approved preview is limited to a different profile on the verified path.")
    return routes.provider(role, case_world=world, namespace=NAMESPACE, stable_input=True,
                           parser_executor=parse, policy_version=version(episode), **request)


def capture(calls, episode, phase, point, sequence, *, path=-1):
    role = transport(episode)
    request = {"episode": episode, "profile": point, "sequence": sequence, "phase": phase, "path": path}
    return routes.observe(role, request, calls[role](request), namespace=NAMESPACE, policy_version=version(episode))


def prefix(calls, episode, *, case_world=world, capture_case=capture, role_for=transport):
    policy = case_world(episode)
    collect = partial(capture_case, calls, episode)
    initial = [collect("initial", point, point) for point in range(4)]
    assert initial[policy.query]["values"] == {"approval": 1}
    effective = collect("current", policy.query, 32)
    branch = effective["values"]["dispatch"]
    states, _ = routes.states(initial, (), include_pool=False)
    point = next((point for point in policy.choices if not states[branch][1] & (1 << point)), policy.choices[0])
    return {"episode": episode, "panel": policy.panel, "tool": TOOLS[policy.tool], "transport": role_for(episode),
            "query": policy.query, "initial": initial, "effective": effective,
            "planSeal": grouped.seal({"initial": initial, "effective": effective, "point": point}),
            "preview": collect("preview", point, 40, path=branch)}


def outcome(calls, row, *, capture_case=capture):
    receipt = capture_case(calls, row["episode"], "outcome", row["query"], 100)
    assert receipt["values"]["dispatch"] == row["effective"]["values"]["dispatch"]
    return receipt


def calibrate(calls, release):
    rows = [prefix(calls, number) for number in range(CALIBRATION_CASES)]
    for row in rows:
        row["actual"] = outcome(calls, row)
    return {"run": RUN, "release": release, "mode": "calibration", "evidenceSeal": grouped.seal(rows), "rows": rows}


def observed_state(row, preview):
    branch = row["effective"]["values"]["dispatch"]
    states, _ = routes.states(row["initial"], (preview,), include_pool=False)
    return states[branch]


def replay_row(row, prefix_case=prefix, outcome_case=outcome):
    lookup = {tuple(sorted(entry["request"].items())): entry["packet"] for entry in
              (*row["initial"], row["effective"], row["preview"], row["actual"])}

    def read(request):
        return lookup.pop(tuple(sorted(request.items())))

    calls = {row["transport"]: read}
    recovered = prefix_case(calls, row["episode"])
    recovered["actual"] = outcome_case(calls, recovered)
    assert recovered == row and not lookup


def extract(archive):
    assert archive["run"] == RUN and archive["mode"] == "calibration"
    assert len(archive["rows"]) == CALIBRATION_CASES and archive["evidenceSeal"] == grouped.seal(archive["rows"])
    result = {(epoch, branch): [] for epoch in VERSIONS for branch in (0, 1)}
    for episode, row in enumerate(archive["rows"]):
        assert row["episode"] == episode
        replay_row(row)
        branch = row["effective"]["values"]["dispatch"]
        result[version(episode), branch].append((*observed_state(row, row["preview"]), row["query"],
                                                 row["actual"]["values"]["parser"]))
    assert tuple(map(len, result.values())) == (96, 96, 16, 16)
    return result


def confirmed(examples):
    return [(gate, known | (1 << query), seen | (result << query)) for gate, known, seen, query, result in examples]


def fit_queries(features, examples, base=None):
    model = memory.ConditionalRelationPrior(features, base)
    gate, known, seen, query, label = (np.array(column) for column in zip(*examples, strict=True))
    assert not np.any(known & (1 << query))
    allowed = (memory.MASKS & known[:, None]) == seen[:, None]
    label_matches = memory.CELLS[:, query].T == label[:, None]
    observed = torch.as_tensor(allowed)
    completed = torch.as_tensor(allowed & label_matches)
    gate = torch.as_tensor(gate)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad()
        logits = model()[gate]
        observed_log = logits.masked_fill(~observed, -torch.inf).logsumexp(-1)
        completed_log = logits.masked_fill(~completed, -torch.inf).logsumexp(-1)
        conditional_brier = (1 - torch.exp(completed_log - observed_log)).square().mean()
        penalty = memory.REGULARIZATION * model.coefficients.square().sum() / 2
        loss = conditional_brier - completed_log.mean() + penalty
        loss.backward()
        return loss

    initial = float(objective().detach())
    optimizer.step(objective)
    final = float(objective().detach())
    assert final < initial
    return model.coefficients.detach().tolist()


def direct(states, base=None):
    counts = Counter()
    for state in states:
        for order in ((0, 1, 2, 3), (0, 2, 1, 3)):
            for flip in range(4):
                points = [point ^ flip for point in order]
                transformed = tuple(sum(((mask >> point) & 1) << index for index, point in enumerate(points)) for mask in state)
                counts[transformed] += 1
    patterns = [(gate, (memory.MASKS & known) == seen, count / 8) for (gate, known, seen), count in sorted(counts.items())]
    pseudocounts = np.full((16, 16), .5) if base is None else 8 * base
    prior = pseudocounts / pseudocounts.sum(axis=-1, keepdims=True)
    for _ in range(memory.EM_UPDATES):
        current = pseudocounts.copy()
        for gate, matches, count in patterns:
            values = prior[gate] * matches
            current[gate] += count * values / values.sum()
        prior = current / current.sum(axis=-1, keepdims=True)
    return prior


def fit(archive, path, release):
    observations = extract(archive)
    features = paired.paired_features()
    models = {}
    for branch in (0, 1):
        before, revised = (observations[epoch, branch] for epoch in VERSIONS)
        a, b = confirmed(before), confirmed(revised)
        coefficients = fit_queries(features, before)
        fit_before = memory.distribution(features, {"coefficients": coefficients})
        baseline_before = memory.distribution(features, memory.fit(features, a))
        direct_before = direct(a)
        fitted = {
            "forecastTrained": memory.distribution(features, {"coefficients": fit_queries(features, revised, base=fit_before)},
                                                   base=fit_before),
            "likelihoodTrained": memory.distribution(features, memory.fit(features, b, base=baseline_before), base=baseline_before),
            "versionedDirect": direct(b, base=direct_before), "resetDirect": direct(b), "pooledDirect": direct(a + b),
            "frozenDirect": direct_before, "frozenLearned": fit_before}
        initial = {name: direct_before for name in fitted}
        initial.update(forecastTrained=fit_before, likelihoodTrained=baseline_before, frozenLearned=fit_before)
        for epoch, arrays in zip(VERSIONS, (initial, fitted), strict=True):
            models[f"{epoch}/{branch}"] = {name: matrix.tolist() for name, matrix in arrays.items()}
    record = {"run": RUN, "fitRelease": release, "evidenceSeal": archive["evidenceSeal"], "models": models}
    path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


def score(row, models, preview):
    epoch = row["effective"]["packet"]["receipt"]["policy_version"]
    branch = row["effective"]["values"]["dispatch"]
    assert epoch == preview["packet"]["receipt"]["policy_version"] and branch == preview["values"]["preview-dispatch"]
    state = observed_state(row, preview)
    return {name: memory.probability(prior, state, row["query"]) for name, prior in models[f"{epoch}/{branch}"].items()}


def correct(calls, row, models):
    witness = row["preview"]
    episode, point = row["episode"], witness["request"]["profile"]
    branch = witness["values"]["preview-dispatch"]
    corrected = capture(calls, episode, "preview", point, 80, path=branch)
    assert corrected["values"] == witness["values"] and score(row, models, corrected) == row["p"]
    wrong = {**witness, "values": {**witness["values"], "parser": 1 - witness["values"]["parser"]}}
    try:
        mistaken = score(row, models, wrong)
    except ValueError:
        assessment = "contradiction"
    else:
        assessment = "changed" if abs(mistaken[ARMS[0]] - row["p"][ARMS[0]]) > 1e-12 else "unchanged"
    return {"receipt": corrected, "incorrectState": assessment}


def summarize(rows, *, panels=PANELS, arms=ARMS):
    report = {}
    for panel in ("all", *panels, *TOOLS[3:]):
        selected = [row for row in rows if panel in ("all", row["panel"], row["tool"])]
        losses = {arm: [(row["p"][arm] - row["actual"]["values"]["parser"]) ** 2 for row in selected] for arm in arms}
        deltas = {arm: [a - b for a, b in zip(losses[arm], losses[arms[0]], strict=True)] for arm in arms[1:]}
        report[panel] = {"cases": len(selected), "brier": {arm: mean(data) for arm, data in losses.items()},
                         "gain": {arm: [mean(data), grouped.confidence_interval(data)] for arm, data in deltas.items()}}
    return report


def evaluate(calls, weights, release):
    record = json.loads(weights.read_text())
    models = {key: {name: np.asarray(prior) for name, prior in fit.items()} | {"uniform": np.full((16, 16), 1 / 16)}
              for key, fit in record["models"].items()}
    rows = []
    stop = CALIBRATION_CASES + PER_PANEL * len(PANELS)
    for episode in range(CALIBRATION_CASES, stop):
        row = prefix(calls, episode)
        row["p"] = score(row, models, row["preview"])
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        row["actual"] = outcome(calls, row)
        episode = row["episode"]
        if episode % 8 == (episode // 8) % 8:
            row["correction"] = correct(calls, row, models)
    assert seal == grouped.seal([{key: value for key, value in row.items() if key not in ("actual", "correction")} for row in rows])
    return {"run": RUN, "mode": "held", "release": release, "forecastSeal": seal, "evidenceSeal": record["evidenceSeal"],
            "weightSha256": sha256(weights.read_bytes()).hexdigest(), "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("calibrate", "evaluate", "stdio"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--fit", type=Path)
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Versioned parser witness", structured=True, payload_model=Request)
        return
    if args.fit:
        fit(stage.load_archive(args.fit), args.weights, args.release)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: (lambda request, role=role: provider(role, **request)) for role in stage.TRANSPORTS}
        result = calibrate(calls, archive["release"]) if archive["mode"] == "calibration" else evaluate(calls, args.weights, archive["release"])
        assert json.loads(json.dumps(result)) == archive
        print(json.dumps({"rows": len(result["rows"]), "seal": result.get("forecastSeal", result["evidenceSeal"])}))
        return
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi"), endpoint=routes.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        calls = {"openapi": http, "mcp": mcp}
        result = calibrate(calls, args.release) if args.calibrate else evaluate(calls, args.weights, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
