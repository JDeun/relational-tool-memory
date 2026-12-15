"""Physically compare additional witnesses on separate source and target tools."""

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

import rtm_alignment_witness_bound as bound
from rtm_connected_acquisition import load
import rtm_cross_tool_field_alignment as study
import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
import rtm_six_field_acquisition as base

RUN = 578
NAMESPACE = "rtm/578/physical-alignment-witness"
MODE_PRIOR = np.array((.25, .25, .25, .25))
ARMS = ("direct", "sourceExtra", "targetExtra", "chosenExtra", "learnedAtChosen")
take = partial(study.take, namespace=NAMESPACE)


def interpret(model, prior, source, target, queries, choices):
    direct = study.weights(prior, source, target, mode_prior=MODE_PRIOR)
    preds = {"direct": tuple((direct @ study.RULES[:, queries]).tolist())}
    extra_support = {}
    for label, (role, packet) in choices.items():
        datum = packet["point"], packet["rejected"]
        extended_source = (*source, datum) if role == "source" else source
        extended_target = (*target, datum) if role == "target" else target
        extra_support[label] = (extended_source, extended_target)
        posterior = study.weights(prior, extended_source, extended_target, mode_prior=MODE_PRIOR)
        preds[label] = tuple((posterior @ study.RULES[:, queries]).tolist())
    extended_source, extended_target = extra_support["chosenExtra"]
    learned, _ = study.forecast(model, prior, extended_source, extended_target, queries,
                                study.source_reader(model, extended_source), mode_prior=MODE_PRIOR)
    preds["learnedAtChosen"] = learned["adaptiveTransfer"]
    before = tuple(direct.reshape(len(study.MODES), -1).sum(-1).tolist())
    after = study.weights(prior, extended_source, extended_target, mode_prior=MODE_PRIOR)
    return preds, before, tuple(after.reshape(len(study.MODES), -1).sum(-1).tolist())


def summarize(rows):
    result = {}
    for panel in ("all", *study.MODES):
        subset = [row for row in rows if panel in ("all", row["panel"])]
        losses = {arm: [mean((p - answer["rejected"]) ** 2 for p, answer in
                            zip(row["predictions"][arm], row["outcomes"], strict=True))
                        for row in subset] for arm in ARMS}
        differences = {}
        for arm in ("direct", "targetExtra", "sourceExtra", "learnedAtChosen"):
            delta = [a - b for a, b in zip(losses[arm], losses["chosenExtra"], strict=True)]
            differences[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        result[panel] = {"policies": len(subset), "scores": {arm: mean(values) for arm, values in losses.items()},
                         "chosenOver": differences, "sourceChoices": sum(row["chosen"] == "source" for row in subset),
                         "predictedGain": mean(row["expectedGain"] for row in subset)}
    return result


def evaluate(model, metadata, calls, release):
    prior = base.distribution(base.WEIGHTS[0])
    rows = []
    for episode in range(study.SITES * len(study.MODES)):
        panel, _, _, _, _, probes, queries = study.world(episode, NAMESPACE)
        src_transport, dst_transport = (("openapi", "mcp") if (episode // 4) % 2 == 0 else ("mcp", "openapi"))
        read = {"source": calls["source"][src_transport], "target": calls["target"][dst_transport]}
        source = [take(read["source"], "source", episode, point, sequence)
                  for sequence, point in enumerate((*base.INITIAL, *probes))]
        initial = [take(read["target"], "target", episode, point, point) for point in base.INITIAL]
        target = list(initial)
        for stage in range(2):
            recorded = base.evidence(target)
            posterior = study.weights(prior, base.evidence(source), recorded)
            point = study.choose(posterior, queries, bound.counts(recorded))
            target.append(take(read["target"], "target", episode, point, 20 + stage))
        src, dst = base.evidence(source), base.evidence(target)
        plan = bound.design(prior, src, dst, queries)
        selected = {role: plan["best"][role]["point"] for role in study.ROLES}
        commitment = grouped.seal({"episode": episode, "before": [source, target],
                                   "points": selected, "chosen": plan["chosen"]})
        receipts = {role: take(read[role], role, episode, point, 60) for role, point in selected.items()}
        choices = {"sourceExtra": ("source", receipts["source"]), "targetExtra": ("target", receipts["target"]),
                   "chosenExtra": (plan["chosen"], receipts[plan["chosen"]])}
        predictions, before, after = interpret(model, prior, src, dst, queries, choices)
        row = {"episode": episode, "panel": study.MODES[panel], "sourceTransport": src_transport,
               "targetTransport": dst_transport, "source": source, "target": target, "extraPlanSeal": commitment,
               "extraReceipts": receipts, "chosen": plan["chosen"], "queries": queries,
               "predictions": predictions, "modeBefore": before, "modeAfter": after, "expectedGain": plan["gain"]}
        if episode % 8 == 0:
            role, selected = choices["chosenExtra"]
            confirmed = take(read[role], role, episode, selected["point"], 80)
            replaced = {arm: (candidate, confirmed if candidate == role else packet)
                        for arm, (candidate, packet) in choices.items()}
            restored = interpret(model, prior, src, dst, queries, replaced)
            assert restored == (predictions, before, after) and plan == bound.design(prior, src, dst, queries)
            row["correction"] = confirmed
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        call = calls["target"][row["targetTransport"]]
        row["outcomes"] = [take(call, "target", row["episode"], point, 100 + sequence)
                           for sequence, point in enumerate(row["queries"])]
    assert seal == grouped.seal([{k: v for k, v in row.items() if k != "outcomes"} for row in rows])
    return {"run": RUN, "release": release, "reader": metadata["models"]["connected"]["sha256"],
            "forecastSeal": seal, "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(study.provider, args.role, namespace=NAMESPACE), name=f"Native {args.role} witness",
                      structured=True, payload_model=study.PROBES[args.role])
        return
    models, metadata = load(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as stream:
            original = json.load(stream)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: study.provider(r, namespace=NAMESPACE, **req))
                 for role in study.ROLES}
        result = evaluate(models["connected"], metadata, calls, original["release"])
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
        result = evaluate(models["connected"], metadata, calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
