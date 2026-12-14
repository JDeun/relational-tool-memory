import argparse
from collections import defaultdict
from functools import lru_cache, partial
from itertools import product
import json
from pathlib import Path
from random import Random
import signal
from statistics import mean
from time import monotonic

import torch

from rtm_generalization import BITS, TOOLS, invalid_utf8, reject, specimen
from rtm_service.model import QwenRuntime, proposal, result

from causal_relation_memory import CausalRelationMemory
from learned_relation_proposals import consistent_hypotheses, table


CONDITIONS = ("clean", "independent", "replay", "shared")


def episodes(run_id):
    error_rate = {202: 0.18, 203: 0.24, 206: 0.24}.get(run_id, 0.12)
    for (tool, (op, _, _)), seed in product(TOOLS.items(), range(8)):
        rng = Random(f"rtm/{run_id}/layout/{tool}/{seed}")
        observed, truths, (anchor, *_) = table(7, 3, op, rng, lambda *_: 0)
        points = sorted({bits for bits, _ in observed})
        actual = truths[0]
        source, = set(actual[1]) - {anchor}
        allowed = [i for i in range(7) if i != anchor]

        def read(bits, marker):
            return reject(tool, specimen(tool, bits[source], bits[anchor], marker))

        labels = [(bits, read(bits, f"held-{i}")) for i, bits in enumerate(BITS)]
        for condition in CONDITIONS:
            noise_rng = Random(f"rtm/{run_id}/record/{tool}/{seed}/{condition}")
            replay_at = noise_rng.choice(points)
            observations = []
            for i, bits in enumerate(points):
                for run in range(5):
                    # Distinct specimen executions can still share an identified error source.
                    group = 0 if condition == "shared" else run
                    outcome = read(bits, f"observed-{i}-{run}")
                    replayed = condition == "replay" and bits == replay_at and run == 0
                    wrong = replayed or (condition == "independent" and noise_rng.random() < error_rate)
                    observation = (bits, group, outcome ^ wrong)
                    observations.extend([observation] * (8 if replayed else 1))
            yield tool, condition, seed, actual, allowed, observations, labels, read

    for seed in range(8):
        fields = Random(f"rtm/{run_id}/outside/{seed}").sample(range(7), 3)

        def read(bits, _marker):
            return invalid_utf8(b" ".join(b"\xff" if bits[i] else b"ok" for i in fields))

        labels = [(bits, read(bits, "held")) for bits in BITS]
        conditions = ("outside", "outsideNoisy") if run_id in (202, 203, 206) else ("outside",)
        for condition in conditions:
            noise = Random(f"rtm/{run_id}/{condition}/{seed}")
            observations = [(bits, run, read(bits, "observe") ^ (condition == "outsideNoisy" and noise.random() < error_rate))
                            for bits in BITS for run in range(5)]
            yield "utf8", condition, seed, None, list(range(7)), observations, labels, read


def per_delivery(observations):
    grouped = defaultdict(list)
    for bits, _, outcome in observations:
        grouped[bits].append(outcome)
    return [(bits, int(2 * sum(rows) > len(rows))) for bits, rows in grouped.items() if 2 * sum(rows) != len(rows)]


def evaluate(rows, proposer, forecast, actual, allowed, labels, read, confirm=None):
    memory = CausalRelationMemory(rows, proposer)
    check = (lambda reader: confirm(memory, reader, allowed, 2)) if confirm else (lambda reader: memory.confirm(reader, allowed, 2))
    checks = check(lambda bits: read(bits, "intervention"))
    assert len(checks) <= 2
    row = memory.read()
    losses = []
    for bits, outcome in labels:
        point = row.point(bits) if row else None
        p = forecast(point) if point is not None else 0.5
        losses.append((p - outcome) ** 2)
    recovered = None
    if row:
        memory.retract()
        assert memory.read() is None
        repaired = check(lambda bits: read(bits, "reread"))
        recovered = memory.read() == row and repaired == checks
        assert recovered
    return {"correct": row is not None and row.rule == actual, "wrong": row is not None and row.rule != actual,
            "relation": row.rule if row else None, "interventions": len(checks), "exactReread": recovered, "brier": mean(losses)}


def summarize(rows):
    return {"episodes": len(rows), "correct": sum(row["correct"] for row in rows), "wrong": sum(row["wrong"] for row in rows),
            "abstained": sum(row["relation"] is None for row in rows), "restored": sum(row["exactReread"] is True for row in rows),
            "calls": sum(row["interventions"] for row in rows), "brier": mean(row["brier"] for row in rows)}


def run(runtime, run_id, candidate=None):
    learned = proposal()
    forecast = lru_cache(maxsize=None)(runtime.forecast)
    traces = []
    for tool, condition, seed, actual, allowed, observations, labels, read in episodes(run_id):
        arms = {"baseline": ([(bits, outcome) for bits, _, outcome in observations], learned, forecast),
                "deliveryMajority": (per_delivery(observations), learned, forecast)}
        if candidate:
            prepared = candidate(observations)
            arms["quorum"] = (prepared, learned, forecast)
            arms["direct"] = (prepared, consistent_hypotheses, lambda point: point[2])
        results = {key: evaluate(rows, propose, predict, actual, allowed, labels, read)
                   for key, (rows, propose, predict) in arms.items()}
        traces.append({"tool": tool, "condition": condition, "seed": seed, "expected": actual, "arms": results})

    summaries = {arm: {condition: summarize([row["arms"][arm] for row in traces if row["condition"] == condition])
                       for condition in (*CONDITIONS, "outside")}
                 for arm in traces[0]["arms"]}
    primary = {arm: mean(row["arms"][arm]["brier"] for row in traces if row["condition"] in ("independent", "replay"))
               for arm in summaries}
    assert len(traces) == 104 and summaries["baseline"]["clean"]["correct"] == 24
    decision = "baseline"
    if candidate:
        scores = summaries["quorum"]
        passed = (primary["baseline"] - primary["quorum"] >= 0.05 and scores["clean"]["correct"] == 24
                  and all(scores[key]["correct"] >= 12 for key in ("independent", "replay"))
                  and not any(row["wrong"] for row in scores.values())
                  and scores["shared"]["abstained"] == 24 and scores["outside"]["abstained"] == 8)
        decision = "keep" if passed else "discard"
    return {"decision": decision, "primaryBrier": primary, "summaries": summaries, "traces": traces}


def main():
    parser = argparse.ArgumentParser(description="Run the preregistered evidence replay evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--run", type=int, choices=(199, 200), default=199)
    parser.add_argument("--require-four", action="store_true")
    args = parser.parse_args()
    if args.require_four and (not args.candidate or args.run != 200):
        parser.error("The four-vote comparison is registered only for candidate run 200.")
    candidate = None
    if args.candidate:
        from rtm_evidence_quorum import independent_majority

        candidate = partial(independent_majority, minimum_agreement=4) if args.require_four else independent_majority
    signal.alarm(300)
    start = monotonic()
    with torch.inference_mode():
        runtime = QwenRuntime(args.checkpoint)
        scores = run(runtime, args.run, candidate)
    print(json.dumps({"run": args.run, "minimumAgreement": 4 if args.require_four else None,
                      "model": runtime.identity, "weightsDigest": result(183)["weightsDigest"],
                      "torch": torch.__version__, "seconds": monotonic() - start, **scores}, indent=2))


if __name__ == "__main__":
    main()
