"""Execute the predicted value-of-information policy on new, native tool policies."""

import argparse
import gzip
import json
import sys
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean

import rtm_cross_tool_field_alignment as study
import rtm_grouped_memory_training as grouped
import rtm_held_relation_topologies as held
import rtm_six_field_acquisition as base
import rtm_spectral_relation_memory as spectral
import rtm_spectral_tool_transfer as trial
import rtm_spectral_witness_value as witness
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 586
NAMESPACE = "rtm/586/native-multifield-witness"
ARMS = ("spectralBefore", "singleTarget", "wideTarget", "wideEither", "targetAtWideEither", "axisAtWideEither",
        "grammarAtWideEither")
PROTOCOLS = ARMS[1:4]
provider = partial(held.provider, namespace=NAMESPACE, shapes=trial.SHAPES)
take = partial(study.take, namespace=NAMESPACE)


def read(memory, source, target, queries):
    return spectral.cross_tool(memory, source, target, queries, study.TABLES, held.MODE_PRIOR)


def predict(memories, bank, source, target, queries, choices, receipts):
    model, axis, _ = memories
    forecasts = {"spectralBefore": read(model, source, target, queries)[0].tolist()}
    arms = {}
    for name in PROTOCOLS:
        role, point = choices[name]
        datum = (point, receipts[role, point]["rejected"])
        src = (*source, datum) if role == "source" else source
        dst = (*target, datum) if role == "target" else target
        estimate, target_only, posterior = read(model, src, dst, queries)
        forecasts[name] = estimate.tolist()
        arms[name] = (src, dst, target_only, posterior)
    src, dst, target_only, posterior = arms["wideEither"]
    forecasts["targetAtWideEither"] = target_only.tolist()
    forecasts["axisAtWideEither"] = read(axis, src, dst, queries)[0].tolist()
    forecasts["grammarAtWideEither"] = (held.posterior(bank, src, dst, noise=held.NOISE) @ bank[2][:, queries]).tolist()
    return forecasts, posterior.tolist()


def summary(rows):
    report = {}
    for group in ("all", *study.MODES, *trial.SHAPES):
        subset = [row for row in rows if group in ("all", row["panel"], held.held_shape(row["episode"], trial.SHAPES))]
        losses = {arm: [mean((p - outcome["rejected"]) ** 2 for p, outcome in
                             zip(row["predictions"][arm], row["outcomes"], strict=True)) for row in subset] for arm in ARMS}
        differences = {}
        for arm in ARMS:
            if arm != "wideEither":
                diffs = [a - b for a, b in zip(losses[arm], losses["wideEither"], strict=True)]
                differences[arm] = {"gain": mean(diffs), "interval": grouped.confidence_interval(diffs)}
        narrow_diff = [a - b for a, b in zip(losses["singleTarget"], losses["wideTarget"], strict=True)]
        report[group] = {"policies": len(subset), "scores": {arm: mean(values) for arm, values in losses.items()},
                         "wideEitherOver": differences,
                         "wideTargetOverSingleTarget": {"gain": mean(narrow_diff), "interval": grouped.confidence_interval(narrow_diff)},
                         "sourceSelections": sum(row["choices"]["wideEither"][0] == "source" for row in subset),
                         "multiSelections": sum((row["choices"]["wideEither"][1] >> 2).bit_count() >= 2 for row in subset),
                         "expectedGain": mean(row["expectedGain"] for row in subset),
                         "extraRequests": sum(len(row["extraRequests"]) for row in subset)}
    return report


def evaluate(memories, prior_sha, calls, release):
    bank = held.comparison_bank(held.TRAIN_SHAPES, include_original=True)
    rows = []
    for episode in range(study.SITES * len(study.MODES)):
        panel, _, _, source_kind, target_kind, probes, queries = trial.read_world(episode, NAMESPACE)
        source_transport, target_transport = (("openapi", "mcp") if (episode // 4) % 2 == 0 else ("mcp", "openapi"))
        transport = {"source": source_transport, "target": target_transport}
        tools = {role: calls[role][transport[role]] for role in study.ROLES}
        source_rows = [take(tools["source"], "source", episode, point, sequence)
                       for sequence, point in enumerate((*base.INITIAL, *probes))]
        target_rows = [take(tools["target"], "target", episode, point, point) for point in base.INITIAL]
        source = base.evidence(source_rows)
        initial_plans = []
        for stage in range(2):
            history = base.evidence(target_rows)
            candidates = tuple(point for point in base.PROBES if point not in dict(history))
            point = held.plan(bank, source, history, queries, candidates)
            initial_plans.append(grouped.seal({"point": point, "target": target_rows, "source": source_rows}))
            target_rows.append(take(tools["target"], "target", episode, point, 20 + stage))
        target = base.evidence(target_rows)
        planned, _, _, _ = witness.plan(memories[0], source, target, queries)
        wide = planned["options"]["allApproved"]
        selected_role = wide["chosen"]
        choices = {"singleTarget": ("target", planned["options"]["single"]["target"]["point"]),
                   "wideTarget": ("target", wide["target"]["point"]),
                   "wideEither": (selected_role, wide[selected_role]["point"])}
        seal = grouped.seal({"choices": choices, "source": source_rows, "target": target_rows})
        receipts = {}
        for sequence, (role, action) in enumerate(sorted(set(choices.values())), start=50):
            assert action not in queries
            receipts[role, action] = take(tools[role], role, episode, action, sequence)
        predictions, posterior = predict(memories, bank, source, target, queries, choices, receipts)
        row = {"episode": episode, "panel": study.MODES[panel], "transports": transport,
               "sourceTool": base.TOOLS[source_kind], "targetTool": base.TOOLS[target_kind],
               "source": source_rows, "target": target_rows, "initialPlans": initial_plans, "extraPlanSeal": seal,
               "choices": choices, "extraRequests": [{"role": role, **packet} for (role, _), packet in receipts.items()],
               "expectedGain": wide[selected_role]["expectedGain"], "queries": queries,
               "predictions": predictions, "modeAfter": posterior}
        if episode % 8 == 0:
            role, action = choices["wideEither"]
            key = (role, action)
            wrong = {**receipts, key: {**receipts[key], "rejected": receipts[key]["rejected"] ^ 1}}
            changed, wrong_posterior = predict(memories, bank, source, target, queries, choices, wrong)
            actual = take(tools[role], role, episode, action, 80)
            restored = predict(memories, bank, source, target, queries, choices, {**receipts, key: actual})
            assert restored == (predictions, posterior)
            assert changed["wideEither"] != predictions["wideEither"] or wrong_posterior != posterior
            row["correction"] = {"role": role, **actual}
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        call = calls["target"][row["transports"]["target"]]
        row["outcomes"] = [take(call, "target", row["episode"], point, 100 + offset)
                           for offset, point in enumerate(row["queries"])]
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "outcomes"} for row in rows])
    return {"run": RUN, "release": release, "reader": prior_sha, "forecastSeal": seal, "rows": rows, "summary": summary(rows)}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--stdio", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(partial(provider, args.role), name=f"Multi-field {args.role} witness", structured=True,
                      payload_model=study.PROBES[args.role])
        return
    runner = partial(evaluate, trial.prior_memories(args.prior), sha256(args.prior.read_bytes()).hexdigest())
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: provider(r, **req)) for role in study.ROLES}
        recovered = runner(calls, original["release"])
        assert json.loads(json.dumps(recovered)) == original
        print(json.dumps({"policies": len(recovered["rows"]), "forecastSeal": recovered["forecastSeal"]}, sort_keys=True))
        return
    with ExitStack() as stack:
        calls = {
            role: {
                "openapi": stack.enter_context(persistent_http_tool(
                    publication=study.publication(role), provider=partial(provider, role), endpoint=study.ROUTES[role])),
                "mcp": stack.enter_context(grouped.mcp_tool(__file__, arguments=("--role", role), structured=True)),
            } for role in study.ROLES
        }
        result = runner(calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
