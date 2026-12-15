"""Learn whether clean and malformed inputs share a causal rejection policy."""

import argparse
import gzip
import json
import sqlite3
import sys
from contextlib import closing
from functools import cache
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import rtm_grouped_memory_training as grouped
import rtm_spectral_relation_memory as spectral
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 589
NAMESPACE = "rtm/589/clean-input-admission"
COHORTS = ("defectGuard", "retainedAdmission", "alternateRoute")
ARMS = ("jointMemory", "separateLanes", "uniform", "empirical", "registered", "heldReference")
PER_COHORT = 128
WORDS = np.arange(256)
CELLS = np.arange(8)
TRUTH = ((WORDS[:, None] >> CELLS) & 1).astype(np.float64)
EDGES = ((0, 1), (0, 2), (1, 3), (2, 3))
DIAGONALS = ((0, 3), (1, 2))


def cohort(word):
    clean, defect = word & 15, word >> 4
    if not clean:
        return COHORTS[0]
    return COHORTS[2] if clean & ~defect else COHORTS[1]


def orbit(word):
    candidates = []
    for swapped in (False, True):
        order = (0, 2, 1, 3) if swapped else (0, 1, 2, 3)
        for flipped in range(4):
            points = [index + (point ^ flipped) for index in (0, 4) for point in order]
            candidates.append(sum(((word >> point) & 1) << target for target, point in enumerate(points)))
    return min(candidates)


@cache
def structure():
    panels = {name: tuple(word for word in WORDS.tolist() if cohort(word) == name) for name in COHORTS}
    partitions = {}
    for name, values in panels.items():
        signatures = {orbit(word) for word in values}
        ranked = sorted(signatures, key=lambda word: sha256(f"{NAMESPACE}/orbit/{word}".encode()).digest())
        held = set(ranked[::3])
        partitions[name] = {"held": tuple(word for word in values if orbit(word) in held),
                            "train": tuple(word for word in values if orbit(word) not in held)}
        assert all(partitions[name].values())
    trained = {orbit(word) for part in partitions.values() for word in part["train"]}
    held = {orbit(word) for part in partitions.values() for word in part["held"]}
    assert trained.isdisjoint(held)
    return partitions


def training_mass():
    weights = np.zeros(len(WORDS))
    groups = structure()
    for name in COHORTS:
        samples = groups[name]["train"]
        weights[list(samples)] = 1. / (len(COHORTS) * len(samples))
    return weights


def lane_features(lane):
    count = np.eye(5)[lane.sum(-1).astype(int)]
    left, right = zip(*EDGES, strict=True)
    opposite, far = zip(*DIAGONALS, strict=True)
    near_vary = np.mean(lane[:, left] != lane[:, right], axis=1)
    diagonal_vary = np.mean(lane[:, opposite] != lane[:, far], axis=1)
    return np.column_stack((count, near_vary, diagonal_vary))


def features():
    clean, defect = TRUTH[:, :4], TRUTH[:, 4:]
    clean_features, defect_features = lane_features(clean), lane_features(defect)
    low_count, high_count = clean.sum(-1) / 4, defect.sum(-1) / 4
    retain = np.mean(clean * defect, axis=1)
    switch = np.mean(clean * (1 - defect), axis=1)
    left, right = zip(*EDGES, strict=True)
    adjacent = np.mean((clean[:, left] - clean[:, right]) * (defect[:, left] - defect[:, right]), axis=1)
    joint = np.column_stack((clean_features, defect_features, retain, switch, low_count * high_count, adjacent))
    return clean_features, defect_features, joint


def fit(path, release):
    mass = training_mass()
    current = {name: spectral.fit_prior(array, mass) for name, array in
               zip(("clean", "defect", "joint"), features(), strict=True)}
    summary = {name: {group: len(values) for group, values in part.items()} for name, part in structure().items()}
    record = {"run": RUN, "fitRelease": release, "weights": current, "partitionCounts": summary,
              "regularization": spectral.REGULARIZATION}
    path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


def priors(path):
    record = json.loads(path.read_text())
    clean, defect, joint = features()
    fits = record["weights"]
    joint_prior = spectral.probabilities(joint, fits["joint"]["coefficients"])
    factorized = (spectral.probabilities(clean, fits["clean"]["coefficients"])
                  * spectral.probabilities(defect, fits["defect"]["coefficients"]))
    # Half a count in all 256 cells leaves a well-defined direct posterior on unseen policies.
    empirical = 1536 * training_mass() + .5
    registered = np.zeros(256)
    registered[np.arange(1, 15) << 4] = 1.
    return {"jointMemory": joint_prior, "separateLanes": factorized / factorized.sum(),
            "uniform": np.full(256, 1. / 256), "empirical": empirical / empirical.sum(),
            "registered": registered / registered.sum()}


@cache
def world(episode):
    panel, site = divmod(episode, PER_COHORT)
    name = COHORTS[panel]
    rng = Random(f"{NAMESPACE}/held/{episode}")
    word = rng.choice(structure()[name]["held"])
    first = rng.randrange(4)
    adjacent = first ^ rng.choice((1, 2))
    others = [cell for cell in range(4) if cell not in (first, adjacent)]
    rng.shuffle(others)
    initial = (first, adjacent, 4 + first, 4 + adjacent)
    intervention = (others[0], 4 + others[1])
    queries = (others[1], 4 + others[0])
    return name, word, site % len(grouped.TOOLS), initial, intervention, queries


def admission(blocked):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE approval (allowed INTEGER CHECK(allowed = 1))")
        try:
            db.execute("INSERT INTO approval VALUES (?)", (int(not blocked),))
        except sqlite3.IntegrityError:
            return False
    return True


def provider(*, episode, profile, malformed, sequence):
    _, word, kind, _, _, _ = world(episode)
    clean, defect = (word >> profile) & 1, (word >> (4 + profile)) & 1
    allowed = admission(bool(clean and (defect or not malformed)))
    rejected = grouped.native(kind, bool(defect), malformed, episode * 10000 + sequence) if allowed else 1
    assert rejected == (defect if malformed else clean)
    receipt = sha256(f"{NAMESPACE}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": receipt}


def active(prior, observations, queries):
    event = np.ones(len(WORDS), dtype=bool)
    for cell, value in observations:
        event &= TRUTH[:, cell] == value
    weights = prior * event
    total = weights.sum()
    return (weights @ TRUTH[:, queries] / total).tolist() if total else [None] * len(queries)


def cohort_report(rows):
    report = {}
    for name in ("all", *COHORTS):
        subset = [row for row in rows if name in ("all", row["cohort"])]
        scores = {}
        losses = {}
        for arm in ARMS:
            values = [row["predictions"][arm] for row in subset]
            losses[arm] = [mean(((.5 if p is None else p) - observed["rejected"]) ** 2
                                for p, observed in zip(guess, row["outcomes"], strict=True))
                           for guess, row in zip(values, subset, strict=True)]
            scores[arm] = {"brier": mean(losses[arm]), "forecasts": sum(p is not None for pair in values for p in pair)}
        gains = {}
        for arm in ARMS[1:]:
            delta = [a - b for a, b in zip(losses[arm], losses["jointMemory"], strict=True)]
            gains[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[name] = {"policies": len(subset), "scores": scores, "jointMemoryOver": gains}
    return report


def evaluate(path, calls, release):
    visible = priors(path)
    output = []
    for episode in range(PER_COHORT * len(COHORTS)):
        name, _, kind, initial, intervention, queries = world(episode)
        transport = ("openapi", "mcp")[(episode // len(grouped.TOOLS)) % 2]
        call = calls[transport]

        def collect(cell, sequence, call=call, episode=episode):
            return grouped.take(call, NAMESPACE, episode, cell % 4, cell // 4, sequence)

        evidence = [collect(point, seq) for seq, point in enumerate((*initial, *intervention))]
        recorded = tuple((cell, packet["rejected"]) for cell, packet in zip((*initial, *intervention), evidence, strict=True))
        oracle = np.isin(WORDS, structure()[name]["held"]).astype(float)
        all_priors = {**visible, "heldReference": oracle / oracle.sum()}
        predictions = {arm: active(prior, recorded, queries) for arm, prior in all_priors.items()}
        row = {"episode": episode, "cohort": name, "tool": grouped.TOOLS[kind], "transport": transport,
               "evidence": evidence, "queries": queries, "predictions": predictions}
        if episode % 8 == 0:
            cell, value = recorded[-1]
            wrong = (*recorded[:-1], (cell, 1 - value))
            replay = collect(cell, 80)
            restored = (*recorded[:-1], (cell, replay["rejected"]))
            assert value == replay["rejected"]
            assert any(active(prior, wrong, queries) != predictions[arm] for arm, prior in all_priors.items())
            assert all(active(prior, restored, queries) == predictions[arm] for arm, prior in all_priors.items())
            row["correction"] = replay
        output.append(row)
    seal = grouped.seal(output)
    for row in output:
        row["outcomes"] = [grouped.take(calls[row["transport"]], NAMESPACE, row["episode"], point % 4, point // 4, 100+seq)
                           for seq, point in enumerate(row["queries"])]
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "outcomes"} for row in output])
    return {"run": RUN, "release": release, "priorSha256": sha256(path.read_bytes()).hexdigest(),
            "forecastSeal": seal, "summary": cohort_report(output), "rows": output}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for phase in ("fit", "evaluate", "stdio"):
        modes.add_argument(f"--{phase}", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(provider, name="Admission and validation service", structured=True, payload_model=grouped.Probe)
        return
    if args.fit:
        fit(args.prior, args.release)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            archived = json.load(handle)
        calls = dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req))
        result = evaluate(args.prior, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
    else:
        with (persistent_http_tool(publication=grouped.API, provider=provider, endpoint=grouped.ROUTE) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = evaluate(args.prior, {"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
