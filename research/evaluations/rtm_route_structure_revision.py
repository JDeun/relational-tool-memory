"""Use new signed evidence to compare structural revisions of a route memory."""

import argparse
import gzip
import json
import sys
from functools import cache, partial
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from random import Random

import numpy as np
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_staged_relation_prior as memory
import torch
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

RUN = 605
NAMESPACE = "rtm/605/competing-route-structure-revision"
VERSION = "parser-v3"
PANELS = ("retained", "inverted", "rebound", "independent")
CAL_PER_PANEL = 32
CALIBRATION_CASES = len(PANELS) * CAL_PER_PANEL
HELD_PER_PANEL = 128
END = CALIBRATION_CASES + len(PANELS) * HELD_PER_PANEL
ARMS = ("learnedMixture", "directMixture", "resetDirect", "unmodifiedLearned", "unmodifiedDirect", "uniform")
IDENTITY = (0, 1, 2, 3)
TRANSFORMS = tuple((order, invert) for order in permutations(range(4)) for invert in (0, 15))


class Request(local.Request):
    episode: int = Field(ge=0, lt=END)
    scope_id: str = Field(pattern=r"^[a-f0-9]{16}$")


API = {"openapi": "3.1.0", "info": {"title": "Parser structure revision", "version": "1"},
       "paths": {routes.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}


def transform(mask, order, invert):
    return sum(((mask >> point) & 1) << index for index, point in enumerate(order)) ^ invert


def environment(episode):
    training = episode < CALIBRATION_CASES
    offset = episode if training else episode - CALIBRATION_CASES
    group, site = divmod(offset, CAL_PER_PANEL if training else HELD_PER_PANEL)
    return group, site, (0, 1, 2) if training else (3, 4, 5, 6)


def scope(group):
    return sha256(f"{NAMESPACE}/registered-scope/{group}".encode()).hexdigest()[:16]


def transport(episode):
    _, site, tools = environment(episode)
    return stage.TRANSPORTS[(site // (2 * len(tools))) % 2]


@cache
def world(episode):
    group, site, tools = environment(episode)
    generator = Random(f"{NAMESPACE}/case/{episode}")
    gate = generator.choice(tuple(local.catalog()))
    allowed = local.catalog()[gate][int(episode >= CALIBRATION_CASES)]
    masks = []
    for branch in (0, 1):
        original = generator.choices(allowed, weights=[local.weight(gate, mask, branch) for mask in allowed])[0]
        changed = (original, original ^ 15, transform(original, (1, 0, 2, 3), 0), generator.choice(allowed))[group]
        masks.append(changed)
    query = generator.choice([point for point in range(4) if gate & (1 << point)])
    siblings = tuple(generator.sample([point for point in range(4) if point != query], 3))
    overrides = generator.randrange(16)
    published = (site % 2) ^ int(bool(overrides & (1 << query)))
    return routes.Policy(PANELS[group], gate, tuple(masks), published, overrides, query, siblings, tools[site // 2 % len(tools)])


def provider(role, **request):
    expected_scope = scope(environment(request["episode"])[0])
    if request["scope_id"] != expected_scope:
        raise ToolProtocolError("The registered revision scope does not match this diagnostic.")
    preview = request["phase"] == "preview"
    if preview != (request["path"] in (0, 1)) or (preview and request["profile"] == world(request["episode"]).query):
        raise ToolProtocolError("The preview must intervene on a non-target profile on its approved path.")
    return routes.provider(role, case_world=world, namespace=NAMESPACE, stable_input=True, evidence_scope=f"{role}-{expected_scope}",
                           parser_executor=local.parse, policy_version=VERSION, **request)


def capture(calls, episode, phase, point, sequence, *, path=-1):
    role = transport(episode)
    identity = scope(environment(episode)[0])
    request = {"episode": episode, "scope_id": identity, "profile": point, "sequence": sequence, "phase": phase, "path": path}
    return routes.observe(role, request, calls[role](request), namespace=NAMESPACE, policy_version=VERSION,
                          evidence_scope=f"{role}-{identity}")


prefix = partial(local.prefix, case_world=world, capture_case=capture, role_for=transport)
outcome = partial(local.outcome, capture_case=capture)


def calibrate(calls, release):
    rows = [prefix(calls, number) for number in range(CALIBRATION_CASES)]
    for row in rows:
        row["actual"] = outcome(calls, row)
    return {"run": RUN, "mode": "calibration", "release": release, "evidenceSeal": grouped.seal(rows), "rows": rows}


def transform_models(base):
    matrices = []
    for order, invert in TRANSFORMS:
        forward = np.array([transform(int(mask), order, invert) for mask in memory.MASKS])
        matrices.append(base[:, np.argsort(forward)])
    matrices.append(np.full((16, 16), 1 / 16))
    return np.stack(matrices)


def weights(base, observations):
    candidates = transform_models(base)
    prior = [1 / 4 if order == IDENTITY else 3 / (8 * 46) for order, _ in TRANSFORMS] + [1 / 8]
    assert np.isclose(sum(prior), 1.)
    logs = np.log(prior)
    for gate, known, seen in observations:
        match = (memory.MASKS & known) == seen
        logs += np.log(candidates[:, gate, match].sum(axis=-1))
    posterior = np.exp(logs - logs.max())
    return posterior / posterior.sum()


def mix(base, learned_weights):
    return (np.asarray(learned_weights)[:, None, None] * transform_models(base)).sum(axis=0)


def fit(archive, source, path, release):
    assert archive["run"] == RUN and archive["mode"] == "calibration"
    assert len(archive["rows"]) == CALIBRATION_CASES and archive["evidenceSeal"] == grouped.seal(archive["rows"])
    states = {(scope(group), branch): [] for group in range(len(PANELS)) for branch in (0, 1)}
    for episode, row in enumerate(archive["rows"]):
        assert episode == row["episode"]
        local.replay_row(row, prefix, outcome)
        name = row["effective"]["request"]["scope_id"]
        branch = row["actual"]["values"]["dispatch"]
        observed = local.observed_state(row, row["preview"])
        label = row["actual"]["values"]["parser"]
        states[name, branch].extend(local.confirmed([(*observed, row["query"], label)]))
    previous = json.loads(source.read_text())["models"]
    fits = {}
    for (name, branch), samples in states.items():
        assert len(samples) == CAL_PER_PANEL // 2
        parents = previous[f"{local.VERSIONS[0]}/{branch}"]
        fits[f"{name}/{branch}"] = {"learned": weights(np.asarray(parents["forecastTrained"]), samples).tolist(),
                                    "direct": weights(np.asarray(parents["versionedDirect"]), samples).tolist(),
                                    "resetDirect": local.direct(samples).tolist()}
    path.write_text(json.dumps({"run": RUN, "fitRelease": release, "evidenceSeal": archive["evidenceSeal"],
                                "sourceSha256": sha256(source.read_bytes()).hexdigest(), "fits": fits}, sort_keys=True, indent=2) + "\n")


def distributions(path, source):
    fitted = json.loads(path.read_text())
    assert fitted["sourceSha256"] == sha256(source.read_bytes()).hexdigest()
    previous = json.loads(source.read_text())["models"]
    models = {}
    for name, fit in fitted["fits"].items():
        branch = name.split("/")[-1]
        parents = previous[f"{local.VERSIONS[0]}/{branch}"]
        learned = np.asarray(parents["forecastTrained"])
        direct = np.asarray(parents["versionedDirect"])
        models[name] = {"learnedMixture": mix(learned, fit["learned"]), "directMixture": mix(direct, fit["direct"]),
                        "resetDirect": np.asarray(fit["resetDirect"]), "unmodifiedLearned": learned, "unmodifiedDirect": direct,
                        "uniform": np.full((16, 16), 1 / 16)}
    return models, fitted["evidenceSeal"]


def score(models, row, preview):
    witness = row["effective"]
    branch = witness["values"]["dispatch"]
    name = witness["request"]["scope_id"]
    assert witness["packet"]["receipt"]["policy_version"] == VERSION and preview["values"]["preview-dispatch"] == branch
    assert preview["request"]["scope_id"] == name
    state = local.observed_state(row, preview)
    return {arm: memory.probability(prior, state, row["query"]) for arm, prior in models[f"{name}/{branch}"].items()}


def evaluate(calls, path, source, release):
    models, evidence = distributions(path, source)
    rows = []
    for episode in range(CALIBRATION_CASES, END):
        row = prefix(calls, episode)
        row["p"] = score(models, row, row["preview"])
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        row["actual"] = outcome(calls, row)
        episode = row["episode"]
        if episode % 8 == (episode // 8) % 8:
            preview = row["preview"]
            branch = preview["values"]["preview-dispatch"]
            repeat = capture(calls, episode, "preview", preview["request"]["profile"], 80, path=branch)
            assert repeat["values"] == preview["values"] and score(models, row, repeat) == row["p"]
            row["correction"] = repeat
    assert seal == grouped.seal([{key: value for key, value in row.items() if key not in ("actual", "correction")} for row in rows])
    return {"run": RUN, "mode": "held", "release": release, "forecastSeal": seal, "evidenceSeal": evidence,
            "weightSha256": sha256(path.read_bytes()).hexdigest(), "summary": local.summarize(rows, panels=PANELS, arms=ARMS), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("calibrate", "evaluate", "stdio"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--fit", type=Path)
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Parser structure calibration", structured=True, payload_model=Request)
        return
    if args.fit:
        fit(stage.load_archive(args.fit), args.source, args.weights, args.release)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: (lambda request, role=role: provider(role, **request)) for role in stage.TRANSPORTS}
        if archive["mode"] == "calibration":
            result = calibrate(calls, archive["release"])
        else:
            result = evaluate(calls, args.weights, args.source, archive["release"])
        assert json.loads(json.dumps(result)) == archive
        print(json.dumps({"rows": len(result["rows"]), "seal": result.get("forecastSeal", result["evidenceSeal"])}))
        return
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi"), endpoint=routes.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        calls = {"openapi": http, "mcp": mcp}
        result = calibrate(calls, args.release) if args.calibrate else evaluate(calls, args.weights, args.source, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
