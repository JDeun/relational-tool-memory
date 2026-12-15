"""Choose a safe parser preview after discovering the target's effective route."""

import argparse
import gzip
import json
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Literal

import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_stage_experience_mixture as experience
import rtm_staged_relation_prior as memory
import torch
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

RUN = 602
NAMESPACE = "rtm/602/route-first-parser-intervention"
ARMS = ("learnedPlanLearnedRead", "learnedPlanDirectRead", "directPlanDirectRead", "directPlanLearnedRead",
        "fixedPreviewLearned", "fixedPreviewDirect", "normalInspectionLearned", "normalInspectionDirect",
        "routeOnlyLearned", "routeOnlyDirect")


class Request(routes.Request):
    phase: Literal["initial", "inspection", "current", "preview", "outcome"]
    path: int = Field(ge=-1, le=1)


API = {"openapi": "3.1.0", "info": {"title": "Scoped current-route parser preview", "version": "1"},
       "paths": {routes.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}
world = partial(routes.world, namespace=NAMESPACE)


def provider(role, **request):
    preview = request["phase"] == "preview"
    if preview != (request["path"] in (0, 1)) or (preview and request["profile"] == world(request["episode"]).query):
        raise ToolProtocolError("The preview must be an approved non-target profile on a declared diagnostic route.")
    return routes.provider(role, case_world=world, namespace=NAMESPACE, stable_input=True, **request)


def capture(calls, episode, phase, point, sequence, *, path=-1):
    role = stage.route(episode)
    request = {"episode": episode, "profile": point, "sequence": sequence, "phase": phase, "path": path}
    return routes.observe(role, request, calls[role](request), namespace=NAMESPACE)


def forecast(models, initial, branch, query, reading=None):
    routed, _ = routes.states(initial, () if reading is None else (reading,), include_pool=False)
    return routes.posterior(models, branch, routed, query)


def evaluate(args, calls, release):
    models, evidence = routes.distributions(args)
    rows = []
    for episode in range(routes.PER_PANEL * len(routes.PANELS)):
        policy = world(episode)
        query = policy.query
        collect = partial(capture, calls, episode)
        initial = [collect("initial", point, point) for point in range(4)]
        assert initial[query]["values"] == {"approval": 1}
        effective = collect("current", query, 32)
        branch = effective["values"]["dispatch"]
        routed, _ = routes.states(initial, (), include_pool=False)
        candidates = tuple(point for point in policy.choices if not routed[branch][1] & (1 << point)) or policy.choices
        learned, learned_gain = memory.best_inspection(models["policy"][branch], routed[branch], query, candidates)
        direct, direct_gain = memory.best_inspection(models["direct"][branch], routed[branch], query, candidates)
        fixed = candidates[0]
        normal = next((point for point in policy.choices if "parser" not in initial[point]["values"]), policy.choices[0])
        plan = grouped.seal({"initial": initial, "effective": effective, "learned": learned, "direct": direct,
                             "fixed": fixed, "normal": normal})
        previews = {str(point): collect("preview", point, 40 + point, path=branch)
                    for point in sorted({learned, direct, fixed})}
        inspection = collect("inspection", normal, 48)
        score = partial(forecast, initial=initial, branch=branch, query=query)
        p = {"learnedPlanLearnedRead": score(models["policy"], reading=previews[str(learned)]),
             "learnedPlanDirectRead": score(models["direct"], reading=previews[str(learned)]),
             "directPlanDirectRead": score(models["direct"], reading=previews[str(direct)]),
             "directPlanLearnedRead": score(models["policy"], reading=previews[str(direct)]),
             "fixedPreviewLearned": score(models["policy"], reading=previews[str(fixed)]),
             "fixedPreviewDirect": score(models["direct"], reading=previews[str(fixed)]),
             "normalInspectionLearned": score(models["policy"], reading=inspection),
             "normalInspectionDirect": score(models["direct"], reading=inspection),
             "routeOnlyLearned": score(models["policy"]), "routeOnlyDirect": score(models["direct"])}
        rows.append({"episode": episode, "panel": policy.panel, "tool": experience.TOOLS[policy.tool], "query": query,
                     "transport": stage.route(episode), "routeGroup": "newRoute" if branch else "oldRoute", "planSeal": plan,
                     "initial": initial, "effective": effective, "previews": previews, "normalInspection": inspection,
                     "learnedPoint": learned, "directPoint": direct, "fixedPoint": fixed,
                     "learnedExpectedGain": learned_gain, "directExpectedGain": direct_gain, "p": p})
    seal = grouped.seal(rows)
    for row in rows:
        collect = partial(capture, calls, row["episode"])
        branch = row["effective"]["values"]["dispatch"]
        row["actual"] = collect("outcome", row["query"], 100)
        assert row["actual"]["values"]["dispatch"] == branch
        episode = row["episode"]
        if episode % 8 == (episode // 8) % 8:
            point = row["learnedPoint"]
            counterfactual = collect("preview", point, 120, path=1 - branch)
            repeated = collect("preview", point, 121, path=branch)
            previous = row["previews"][str(point)]
            assert repeated["values"] == previous["values"]
            restored = forecast(models["policy"], row["initial"], branch, row["query"], repeated)
            assert restored == row["p"][ARMS[0]]
            row.update(counterfactual=counterfactual, correction=repeated,
                       changedUnderRouteSwitch=counterfactual["values"]["parser"] != repeated["values"]["parser"])
    omitted = {"actual", "counterfactual", "correction", "changedUnderRouteSwitch"}
    assert seal == grouped.seal([{key: value for key, value in row.items() if key not in omitted} for row in rows])
    return {"run": RUN, "release": release, "forecastSeal": seal, "evidenceSeal": evidence,
            "calibratorSha256": sha256(args.calibrator.read_bytes()).hexdigest(),
            "summary": routes.summarize(rows, arms=ARMS), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Route-conditioned parser preview", structured=True, payload_model=Request)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: partial(lambda transport, request: provider(transport, **request), role) for role in stage.TRANSPORTS}
        replay = evaluate(args, calls, archive["release"])
        assert json.loads(json.dumps(replay)) == archive
        print(json.dumps({"rows": len(replay["rows"]), "seal": replay["forecastSeal"]}))
        return
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi"), endpoint=routes.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(args, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
