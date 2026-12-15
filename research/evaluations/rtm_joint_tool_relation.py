"""Read target experience inside the same conditional latent policy as source experience."""

import argparse
from contextlib import ExitStack
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from rtm_connected_acquisition import load
import rtm_cross_tool_field_alignment as study
import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
import rtm_six_field_acquisition as base

RUN = 580
NAMESPACE = "rtm/580/joint-source-target-evidence"
ARMS = ("targetOnly", "separate", "joint", "direct")


def merge_evidence(source, target, mapping):
    result = dict(source)
    for point, value in target:
        renamed = int(mapping[point])
        if renamed in result and result[renamed] != value:
            return None
        result[renamed] = value
    return tuple(sorted(result.items()))


def forecast(model, prior, source, target, queries, source_values):
    target_only = np.array(base.neural_predict(model, target, queries))
    belief = study.weights(prior, source, target)
    if belief is None:
        predictions = {arm: tuple(target_only.tolist()) for arm in ARMS if arm != "direct"}
        return {**predictions, "direct": (.5,) * len(queries)}, (0., 0., 0., 1.)
    masses = belief.reshape(len(study.MODES), -1).sum(-1)
    variants = np.vstack((source_values[study.TABLES][:, queries], target_only))
    combined = variants.copy()
    for mode, mapping in enumerate(study.TABLES):
        if not masses[mode]:
            continue
        observations = merge_evidence(source, target, mapping)
        assert observations is not None
        transferred = tuple(int(mapping[point]) for point in queries)
        values = base.neural_predict(model, observations, transferred)
        known = dict(observations)
        combined[mode] = [(.99 if known[point] else .01) if point in known else value
                          for point, value in zip(transferred, values, strict=True)]
    return {"targetOnly": tuple(target_only.tolist()),
            "separate": tuple((masses @ variants).tolist()),
            "joint": tuple((masses @ combined).tolist()),
            "direct": tuple((belief @ study.RULES[:, queries]).tolist())}, tuple(masses.tolist())


def summary(rows):
    report = {}
    for panel in ("all", *study.MODES):
        subset = [row for row in rows if panel in ("all", row["panel"])]
        losses = {arm: [mean((p - answer["rejected"]) ** 2 for p, answer in
                            zip(row["predictions"][arm], row["outcomes"], strict=True))
                        for row in subset] for arm in ARMS}
        gains = {}
        for arm in ("separate", "direct", "targetOnly"):
            delta = [a - b for a, b in zip(losses[arm], losses["joint"], strict=True)]
            gains[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[panel] = {"policies": len(subset), "scores": {arm: mean(values) for arm, values in losses.items()},
                         "jointOver": gains}
    return report


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--stdio", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(study.provider, args.role, namespace=NAMESPACE), name=f"Joint {args.role} evidence",
                      structured=True, payload_model=study.PROBES[args.role])
        return
    models, metadata = load(args.weights)
    evaluate = partial(study.evaluate, models["connected"], metadata, namespace=NAMESPACE, read_forecast=forecast,
                       report_summary=summary, run_number=RUN, primary="joint")
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: study.provider(r, namespace=NAMESPACE, **req))
                 for role in study.ROLES}
        result = evaluate(calls, original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with ExitStack() as stack:
        calls = {
            role: {
                "openapi": stack.enter_context(persistent_http_tool(
                    publication=study.publication(role), provider=partial(study.provider, role, namespace=NAMESPACE),
                    endpoint=study.ROUTES[role])),
                "mcp": stack.enter_context(grouped.mcp_tool(__file__, arguments=("--role", role), structured=True)),
            } for role in study.ROLES
        }
        result = evaluate(calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
