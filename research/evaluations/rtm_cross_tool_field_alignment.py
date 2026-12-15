"""Test source-to-target field hypotheses on physically different native tools."""

import argparse
from contextlib import ExitStack
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

import numpy as np
from pydantic import ConfigDict, Field, create_model
import torch

from rtm_connected_acquisition import load
import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
import rtm_six_field_acquisition as base

RUN, SITES = 576, 96
NAMESPACE = "rtm/576/native-field-alignment"
MODES = ("retained", "swapped", "reflected", "independent")
ARMS = ("targetOnly", "fixedTransfer", "adaptiveTransfer", "direct")
PRIOR = np.array((.4, .25, .15, .20))
ROLES = ("source", "target")
FIELDS = {
    "source": ("modern", "enforce_order", "legacy", "allow_extras", "strict_format", "recovery"),
    "target": ("current_mode", "respect_sequence", "compatibility", "permissive_fields", "layout", "retry_mode"),
}
ROUTES = {name: f"/v6/{name}/validate" for name in ROLES}
PROBES = {
    role: create_model(f"{role.title()}Request", __config__=ConfigDict(extra="forbid", strict=True),
                       episode=(int, Field(ge=0, lt=SITES * len(MODES))), sequence=(int, Field(ge=0, lt=256)),
                       **{field: (bool, ... if index < 2 else False) for index, field in enumerate(fields)})
    for role, fields in FIELDS.items()
}
TABLES = np.stack((
    np.arange(64),
    np.array([point ^ ((((point >> 2) ^ (point >> 4)) & 1) * 20) for point in range(64)]),
    np.arange(64) ^ 8,
))
RULES = np.concatenate([base.TRUTH[:, mapping] for mapping in TABLES] + [base.TRUTH], axis=0)


def publication(role):
    return {"openapi": "3.1.0", "info": {"title": f"Registered {role} field contract", "version": "1"},
            "paths": {ROUTES[role]: {"post": {"requestBody": {"content": {"application/json": {
                "schema": PROBES[role].model_json_schema(),
            }}}}}}}


@cache
def world(episode, namespace=NAMESPACE):
    panel, site = divmod(episode, SITES)
    rng = Random(f"{namespace}/{episode}")
    source = rng.choice(base.FAMILIES[rng.choices(range(len(base.FAMILIES)), weights=base.WEIGHTS[0], k=1)[0]])
    target = rng.choice(base.FAMILIES[rng.choices(range(len(base.FAMILIES)), weights=base.WEIGHTS[0], k=1)[0]])
    source_kind = site % len(base.TOOLS)
    target_kind = (source_kind + 1 + (site // len(base.TOOLS)) % 3) % len(base.TOOLS)
    return panel, source, target, source_kind, target_kind, tuple(rng.sample(base.PROBES, 3)), tuple(rng.sample(base.QUESTIONS, 10))


def receipt_hash(role, episode, point, sequence, outcome, namespace=NAMESPACE):
    return sha256(f"{namespace}/{role}/{episode}/{point}/{sequence}/{outcome}".encode()).hexdigest()


def provider(role, *, episode, sequence, namespace=NAMESPACE, **options):
    point = sum(int(options.get(field, False)) << index for index, field in enumerate(FIELDS[role]))
    panel, source, target, src_kind, dst_kind, _, _ = world(episode, namespace)
    if role == "source":
        outcome = base.native(src_kind, source, point, episode * 256 + sequence)
    elif panel < len(TABLES):
        outcome = base.native(dst_kind, source, int(TABLES[panel, point]), episode * 256 + sequence)
    else:
        outcome = base.native(dst_kind, target, point, episode * 256 + sequence)
    return {"rejected": outcome, "receipt": receipt_hash(role, episode, point, sequence, outcome, namespace)}


def take(call, role, episode, point, sequence, *, namespace=NAMESPACE):
    request = {"episode": episode, "sequence": sequence}
    for index, name in enumerate(FIELDS[role]):
        value = bool((point >> index) & 1)
        if index < 2 or value:
            request[name] = value
    packet = call(request)
    outcome = packet["rejected"]
    assert set(packet) == {"rejected", "receipt"} and type(outcome) is int and outcome in (0, 1)
    assert packet["receipt"] == receipt_hash(role, episode, point, sequence, outcome, namespace)
    return {"point": point, "request": request, **packet}


def weights(prior, source, target, *, mode_prior=PRIOR):
    source_weights = base.allowed(prior, source)
    candidates = np.concatenate([amount * source_weights for amount in mode_prior[:-1]] + [mode_prior[-1] * prior])
    for point, outcome in target:
        candidates[RULES[:, point] != outcome] = 0.
    total = candidates.sum()
    return candidates / total if total else None


def choose(posterior, queries, remaining):
    assert posterior is not None
    target = RULES[:, queries]
    scores = []
    for candidate in remaining:
        residual = 0.
        for outcome in (0, 1):
            branch = posterior * (RULES[:, candidate] == outcome)
            mass = branch.sum()
            if mass:
                values = branch @ target / mass
                residual += mass * float(np.mean(values * (1 - values)))
        scores.append((residual, candidate))
    return min(scores, key=lambda entry: (round(entry[0], 9), entry[1]))[1]


def source_reader(model, observed):
    predictions = np.array(base.neural_predict(model, observed, tuple(range(64))))
    for index, value in observed:
        predictions[index] = .99 if value else .01
    return predictions


def forecast(model, prior, source, target, queries, source_values, *, mode_prior=PRIOR):
    target_only = np.array(base.neural_predict(model, target, queries))
    mapped = source_values[TABLES]
    likelihoods = np.ones(len(MODES))
    for offset, (point, outcome) in enumerate(target):
        if offset:
            independent, = base.neural_predict(model, target[:offset], (point,))
        else:
            independent = .5
        predictions = np.clip(np.r_[mapped[:, point], independent], .01, .99)
        likelihoods *= predictions if outcome else 1 - predictions
    posterior = mode_prior * likelihoods
    posterior /= posterior.sum()
    direct = weights(prior, source, target, mode_prior=mode_prior)
    scores = mapped[:, queries]
    transfer = posterior @ np.vstack((scores, target_only))
    exact = (direct @ RULES[:, queries]).tolist() if direct is not None else [.5] * len(queries)
    return {"targetOnly": tuple(target_only.tolist()),
            "fixedTransfer": tuple(((target_only + scores[0]) / 2).tolist()),
            "adaptiveTransfer": tuple(transfer.tolist()),
            "direct": tuple(exact)}, tuple(posterior.tolist())


def summary(rows):
    cohorts = {"all": rows}
    cohorts.update({mode: rows[index * SITES:(index + 1) * SITES] for index, mode in enumerate(MODES)})
    report = {}
    for mode, subset in cohorts.items():
        losses = {arm: [mean((probability - result["rejected"]) ** 2 for probability, result in
                            zip(row["predictions"][arm], row["outcomes"], strict=True)) for row in subset]
                  for arm in ARMS}
        comparisons = {}
        for arm in ("targetOnly", "fixedTransfer", "direct"):
            delta = [a - b for a, b in zip(losses[arm], losses["adaptiveTransfer"], strict=True)]
            comparisons[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[mode] = {"policies": len(subset), "scores": {arm: mean(value) for arm, value in losses.items()},
                        "adaptiveOver": comparisons,
                        "learnedModeMass": [mean(row["alignment"][index] for row in subset)
                                            for index in range(len(MODES))]}
    return report


def evaluate(model, metadata, calls, release, *, namespace=NAMESPACE, read_forecast=forecast,
             report_summary=summary, run_number=RUN, primary="adaptiveTransfer", describe_world=world,
             target_action=None):
    prior = base.distribution([count + .5 for count in metadata["familyCounts"]])
    collect = partial(take, namespace=namespace)
    rows = []
    for episode in range(SITES * len(MODES)):
        panel, _, _, src_kind, dst_kind, probes, queries = describe_world(episode, namespace)
        src_transport, dst_transport = (("openapi", "mcp") if (episode // 4) % 2 == 0 else ("mcp", "openapi"))
        src, dst = calls["source"][src_transport], calls["target"][dst_transport]
        source = [collect(src, "source", episode, point, index) for index, point in enumerate((*base.INITIAL, *probes))]
        target = [collect(dst, "target", episode, point, index) for index, point in enumerate(base.INITIAL)]
        initial_target = list(target)
        source_evidence = base.evidence(source)
        source_values = source_reader(model, source_evidence)
        plans = []
        for stage in range(2):
            previous = base.evidence(target)
            remaining = tuple(point for point in base.PROBES if point not in {key for key, _ in previous})
            action = (choose(weights(prior, source_evidence, previous), queries, remaining) if target_action is None
                      else target_action(source_evidence, previous, queries, remaining))
            seal = grouped.seal({"point": action, "source": source, "target": target})
            executed = collect(dst, "target", episode, action, 20 + stage)
            target.append(executed)
            plans.append({"chosen": action, "planSeal": seal, "execution": executed})
        predictions, alignment = read_forecast(model, prior, source_evidence, base.evidence(target), queries, source_values)
        row = {"episode": episode, "panel": MODES[panel], "sourceTransport": src_transport,
               "targetTransport": dst_transport, "sourceTool": base.TOOLS[src_kind], "targetTool": base.TOOLS[dst_kind],
               "source": source, "targetInitial": initial_target, "plans": plans, "queries": queries,
               "predictions": predictions, "alignment": alignment}
        if episode % 8 == 0:
            wrong = [*target[:-1], dict(target[-1], rejected=target[-1]["rejected"] ^ 1)]
            changed, changed_alignment = read_forecast(model, prior, source_evidence, base.evidence(wrong),
                                                        queries, source_values)
            replay = collect(dst, "target", episode, target[-1]["point"], 80)
            restored, posterior = read_forecast(model, prior, source_evidence, base.evidence([*target[:-1], replay]),
                                                queries, source_values)
            assert restored == predictions and posterior == alignment
            assert changed[primary] != predictions[primary] or changed_alignment != alignment
            row["correction"] = replay
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        call = calls["target"][row["targetTransport"]]
        row["outcomes"] = [collect(call, "target", row["episode"], point, 100 + index)
                           for index, point in enumerate(row["queries"])]
    assert seal == grouped.seal([{k: v for k, v in row.items() if k != "outcomes"} for row in rows])
    return {"run": run_number, "release": release, "reader": metadata["models"]["connected"]["sha256"],
            "forecastSeal": seal, "summary": report_summary(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, args.role), name=f"Registered {args.role} schema", structured=True,
                      payload_model=PROBES[args.role])
        return
    models, metadata = load(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            archived = json.load(handle)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: provider(r, **req)) for role in ROLES}
        result = evaluate(models["connected"], metadata, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with ExitStack() as stack:
        calls = {
            role: {
                "openapi": stack.enter_context(persistent_http_tool(
                    publication=publication(role), provider=partial(provider, role), endpoint=ROUTES[role])),
                "mcp": stack.enter_context(grouped.mcp_tool(__file__, arguments=("--role", role), structured=True)),
            } for role in ROLES
        }
        result = evaluate(models["connected"], metadata, calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
