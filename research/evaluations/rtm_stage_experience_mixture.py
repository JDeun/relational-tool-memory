"""Use a learned stage relation as the prior for verified individual experiences."""

import argparse
import gzip
import json
import sys
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
import rtm_clean_input_admission as geometry
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_signed_stage_cause_diagnostic as signed
import rtm_stage_cause_diagnostic as trial
import rtm_stage_release_calibration as calibration
import rtm_staged_relation_prior as memory
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 600
NAMESPACE = "rtm/600/signed-experience-relations"
PER_GROUP = 128
PER_PANEL = PER_GROUP * len(geometry.COHORTS)
TOOLS = (*grouped.TOOLS, "utf8")
PSEUDO_EXPERIENCES = 8


@cache
def world(episode):
    panel, index = divmod(episode, PER_PANEL)
    group, site = divmod(index, PER_GROUP)
    cohort = geometry.COHORTS[group]
    rng = Random(f"{NAMESPACE}/{episode}")
    word = rng.choice(calibration.partition(cohort)[panel])
    query = rng.randrange(4)
    kind = 3 + site % 2
    return cohort, word, kind, query, rng.sample([point for point in range(4) if point != query], 3)


def execute_parser(kind, strict, malformed, sequence):
    if TOOLS[kind] != "utf8":
        return grouped.native(kind, strict, malformed, sequence)
    label = f"batch-{sequence}".encode() + (b"\xc3(" if malformed else "ç".encode())
    try:
        label.decode("utf-8", errors="strict" if strict else "replace")
    except UnicodeDecodeError:
        return 1
    return 0


def verify_mixture(combined, learned, counts):
    maximum = 0.
    unobserved = 0
    for approval in range(16):
        for known in range(16):
            for value in range(16):
                if value & known != value:
                    continue
                compatible = (memory.MASKS & known) == value
                empirical_part = counts[approval] * compatible
                learned_part = learned[approval] * compatible
                empirical_mass = empirical_part.sum()
                prior_mass = PSEUDO_EXPERIENCES * learned_part.sum()
                expected = (empirical_part + PSEUDO_EXPERIENCES * learned_part) / (empirical_mass + prior_mass)
                posterior = memory.read(combined, (approval, known, value))
                assert posterior @ compatible > 1 - 1e-14
                error = abs(posterior - expected).max()
                maximum = max(maximum, float(error))
                if not empirical_mass:
                    unobserved += 1
                    assert np.allclose(expected, memory.read(learned, (approval, known, value)), rtol=0, atol=1e-14)
    assert maximum < 1e-14 and unobserved
    return {"unmatchedObservationPatterns": unobserved, "maximumPosteriorError": round(maximum, 14)}


def evaluate(args, calls, release):
    archive = stage.load_archive(args.calibration)
    record = json.loads(args.calibrator.read_text())
    assert record["evidenceSeal"] == archive["evidenceSeal"]
    states = calibration.verify_calibration(archive)
    counts = calibration.empirical_counts(states)
    base = calibration.distributions(args.calibrator, args.source)
    mixed = counts + PSEUDO_EXPERIENCES * base["targetOnly"]
    mixed /= mixed.sum(axis=-1, keepdims=True)
    audit = verify_mixture(mixed, base["targetOnly"], counts)
    models = {"experienceAndRelations": mixed, **base}

    def cases():
        for episode in range(2 * PER_PANEL):
            cohort, _, kind, query, choices = world(episode)
            yield episode, calibration.PANELS[episode // PER_PANEL], cohort, TOOLS[kind], query, choices

    def receive(episode):
        role = stage.route(episode)
        return partial(signed.take, calls[role], role, episode, namespace=NAMESPACE)

    rows, seal = calibration.forecast_and_score(models, cases(), receive,
                                                correction_due=lambda episode: episode % 8 == (episode // 8) % 8)
    return {"run": RUN, "release": release, "calibratorSha256": sha256(args.calibrator.read_bytes()).hexdigest(),
            "evidenceSeal": archive["evidenceSeal"], "forecastSeal": seal, "mathematicalAudit": audit,
            "summary": calibration.summarize(rows, arms=tuple(models), tools=TOOLS[3:]), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    native = partial(signed.provider, case_world=world, namespace=NAMESPACE, parser_executor=execute_parser)
    if args.stdio:
        grouped.stdio(partial(native, "mcp"), name="Signed parser experience mixture", structured=True, payload_model=stage.StageRequest)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: (lambda request, role=role: native(role, **request)) for role in stage.TRANSPORTS}
        replay = evaluate(args, calls, archive["release"])
        assert json.loads(json.dumps(replay)) == archive
        print(json.dumps({"rows": len(replay["rows"]), "seal": replay["forecastSeal"]}))
        return
    with (persistent_http_tool(publication=stage.API, provider=partial(native, "openapi"), endpoint=trial.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(args, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
