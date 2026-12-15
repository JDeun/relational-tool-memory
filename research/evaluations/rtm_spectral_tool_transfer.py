"""Compare conditioned relation memories on physically executed, unseen policies."""

import argparse
import gzip
import json
import sys
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import rtm_cross_tool_field_alignment as study
import rtm_grouped_memory_training as grouped
import rtm_held_relation_topologies as held
import rtm_six_field_acquisition as base
import rtm_spectral_relation_memory as spectral
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 583
NAMESPACE = "rtm/583/conditioned-spectral-relation"
SHAPES = held.NOVEL_SHAPES
ARMS = ("spectral", "spectralTarget", "spectralPaired", "axisCount", "uniform", "trainedProtected",
        "kernelProtected", "knownGrammar", "heldGrammarReference")
read_world = partial(held.world, shapes=SHAPES)
provider = partial(held.provider, namespace=NAMESPACE, shapes=SHAPES)


def fit(training, path, release):
    active, moments = spectral.moment_features()
    mass = spectral.projected_training_mass(*training[:2])
    fits = {"axisCount": spectral.fit_prior(active, mass), "spectral": spectral.fit_prior(moments, mass)}
    record = {"run": RUN, "release": release, "regularization": spectral.REGULARIZATION, "fits": fits,
              "originalAndTrainingTables": held.catalogues(), "fitDevice": "cpu"}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def prior_memories(path):
    record = json.loads(path.read_text())
    active, moments = spectral.moment_features()
    memory = spectral.RelationMemory
    return (memory(spectral.probabilities(moments, record["fits"]["spectral"]["coefficients"])),
            memory(spectral.probabilities(active, record["fits"]["axisCount"]["coefficients"])),
            memory(np.full(len(spectral.WORDS), 1 / len(spectral.WORDS))))


def forecast(memories, learned, bank, reference, _model, _prior, source, target, queries, _source_values):
    def conditioned(memory):
        return spectral.cross_tool(memory, source, target, queries, study.TABLES, held.MODE_PRIOR)

    model, dimension, uniform = memories
    prediction, target_only, posterior = conditioned(model)
    paired = prediction if round(float(posterior[-1]), 6) <= 1 / 3 else target_only
    trained = held.transfer(learned, source, target, queries)[2]
    kernel = held.transfer(held.kernel, source, target, queries)[2]
    direct = held.posterior(bank, source, target, noise=held.NOISE) @ bank[2][:, queries]
    known = held.posterior(reference, source, target, noise=0., mode_prior=np.full(4, .25))
    oracle = known @ reference[2][:, queries] if known is not None else np.full(len(queries), .5)
    forecasts = (prediction, target_only, paired, conditioned(dimension)[0], conditioned(uniform)[0],
                 trained, kernel, direct, oracle)
    return dict(zip(ARMS, (tuple(result.tolist()) for result in forecasts), strict=True)), tuple(posterior.tolist())


def summary(rows):
    report = {}
    for group in ("all", *study.MODES, *SHAPES):
        indexed = [row for row in rows if group in ("all", row["panel"], held.held_shape(row["episode"], SHAPES))]
        loss = {arm: [mean((value - outcome["rejected"]) ** 2 for value, outcome in
                           zip(row["predictions"][arm], row["outcomes"], strict=True))
                      for row in indexed] for arm in ARMS}
        gains = {}
        for arm in ARMS[1:]:
            delta = [a - b for a, b in zip(loss[arm], loss["spectral"], strict=True)]
            gains[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[group] = {"policies": len(indexed), "scores": {arm: mean(scores) for arm, scores in loss.items()},
                         "spectralOver": gains}
    return report


def verify_geometry(path):
    memory, _, _ = prior_memories(path)
    prior = memory.prior
    observation_error = label_error = renaming_error = brute_error = 0.
    for case in range(256):
        rng = Random(f"rtm/584/posterior-contract/{case}")
        shape = SHAPES[case % len(SHAPES)]
        policy = rng.choice(tuple(held.catalogue(shape).values()))
        points = rng.sample(range(64), 16)
        evidence = tuple((point, policy.outcome(point)) for point in points[:4 + case % 9])
        queries = tuple(points[-3:])
        state = memory.state(evidence)
        mass, forecast = memory.read(state, queries)
        assert mass > 0. and memory.state(tuple(reversed(evidence))) == state
        point = points[-4]
        branches = [memory.read(memory.state((*evidence, (point, result))), queries) for result in (0, 1)]
        mass_error = abs(mass - sum(branch_mass for branch_mass, _ in branches))
        weighted_error = np.max(abs(mass * forecast - sum(value * risk for value, risk in branches)))
        observation_error = max(observation_error, mass_error, float(weighted_error))

        order = rng.sample(range(6), 6)
        flips = rng.randrange(64)

        def rename(point, flips=flips, order=order):
            return flips ^ sum(((point >> old) & 1) << new for new, old in enumerate(order))

        renamed = tuple((rename(point), result ^ 1) for point, result in evidence)
        moved_mass, moved = memory.read(memory.state(renamed), tuple(map(rename, queries)))
        renaming_error = max(renaming_error, abs(mass - moved_mass))
        label_error = max(label_error, float(np.max(abs(forecast + moved - 1.))))

        recorded = [*evidence, (point, policy.outcome(point) ^ 1)]
        recorded[-1] = (point, policy.outcome(point))
        assert memory.state(tuple(recorded)) == memory.state(((point, policy.outcome(point)), *evidence))
        assert memory.measure(memory.state((*evidence, (evidence[0][0], evidence[0][1] ^ 1)))) == 0.

        if case < 24:
            joint, normalizer = np.zeros(len(queries)), 0.
            for projection in spectral.PROJECTIONS:
                keep = np.ones(len(spectral.WORDS), dtype=bool)
                for observed, value in evidence:
                    keep &= spectral.BITS[:, projection[observed]] == bool(value)
                volume = prior[keep]
                normalizer += volume.sum()
                joint += volume @ spectral.BITS[keep][:, projection[list(queries)]]
            assert normalizer > 0.
            brute_error = max(brute_error, abs(mass - normalizer / len(spectral.AXES)),
                              float(np.max(abs(forecast - joint / normalizer))))
    assert max(observation_error, label_error, renaming_error, brute_error) < 1e-12
    return {"run": 584, "cases": 256, "bruteForceCases": 24, "maxBranchError": observation_error,
            "maxRenamedMassError": renaming_error, "maxOutcomeComplementError": label_error,
            "maxBruteForceError": brute_error, "priorSha256": sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("fit", "verify", "evaluate", "stdio"):
        modes.add_argument(f"--{mode}", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, args.role), name=f"Spectral relation {args.role}", structured=True,
                      payload_model=study.PROBES[args.role])
        return
    if args.verify:
        print(json.dumps(verify_geometry(args.prior), sort_keys=True, indent=2))
        return
    bank = held.comparison_bank(held.TRAIN_SHAPES, include_original=True)
    if args.fit:
        fit(bank, args.prior, args.release)
        return
    counts = held.catalogues(extra=SHAPES)
    trained, _ = held.load_candidate(args.baseline)
    reference = held.comparison_bank(SHAPES, include_original=False)
    read = partial(forecast, prior_memories(args.prior), partial(base.neural_predict, trained), bank, reference)
    metadata = {"models": {"connected": {"sha256": sha256(args.prior.read_bytes()).hexdigest()}},
                "familyCounts": base.WEIGHTS[0]}
    evaluate = partial(study.evaluate, trained, metadata, namespace=NAMESPACE, read_forecast=read,
                       report_summary=summary, run_number=RUN, primary="spectral", describe_world=read_world,
                       target_action=partial(held.plan, bank))
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: provider(r, **req)) for role in study.ROLES}
        result = evaluate(calls, original["release"])
        result["uniqueFunctionTables"] = counts
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with ExitStack() as stack:
        calls = {
            role: {
                "openapi": stack.enter_context(persistent_http_tool(
                    publication=study.publication(role), provider=partial(provider, role), endpoint=study.ROUTES[role])),
                "mcp": stack.enter_context(grouped.mcp_tool(__file__, arguments=("--role", role), structured=True)),
            } for role in study.ROLES
        }
        result = evaluate(calls, args.release)
    result["uniqueFunctionTables"] = counts
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
