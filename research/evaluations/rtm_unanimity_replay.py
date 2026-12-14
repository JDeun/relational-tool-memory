import argparse
from functools import lru_cache
import json
from pathlib import Path
import signal
from statistics import mean
from time import monotonic

import torch

from rtm_evidence_quorum import independent_majority
from rtm_evidence_replay import CONDITIONS, episodes, evaluate, summarize
from rtm_service.model import QwenRuntime, proposal, result
from learned_relation_proposals import consistent_hypotheses


def main():
    parser = argparse.ArgumentParser(description="Preregistered 202 evidence recovery on unseen noisy cases.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--run", type=int, choices=(202, 203, 206), default=202)
    parser.add_argument("--lookahead", action="store_true")
    args = parser.parse_args()
    recover = None
    if args.candidate:
        from rtm_unanimous_rows import recover_with_unanimity

        recover = recover_with_unanimity
    plan = None
    if args.lookahead:
        if args.run != 206 or not args.candidate:
            parser.error("Lookahead is compared using the same unanimous recovery in run 206.")
        from rtm_two_probe_plan import confirm_with_lookahead

        plan = confirm_with_lookahead

    signal.alarm(300)
    started = monotonic()
    with torch.inference_mode():
        runtime = QwenRuntime(args.checkpoint)
        learned = proposal()
        forecast = lru_cache(maxsize=None)(runtime.forecast)
        traces = []
        for tool, condition, seed, actual, allowed, observations, labels, read in episodes(args.run):
            baseline = independent_majority(observations, minimum_agreement=4)
            prepared = recover(baseline, observations) if recover else baseline
            score = evaluate(prepared, learned, forecast, actual, allowed, labels, read, plan)
            direct = evaluate(prepared, consistent_hypotheses, lambda point: point[2], actual, allowed, labels, read)
            traces.append({"tool": tool, "condition": condition, "seed": seed, "expected": actual,
                           "fallback": prepared is not baseline, "rtm": score, "direct": direct})

    conditions = (*CONDITIONS, "outside", "outsideNoisy")
    assert len(traces) == 112
    summaries = {arm: {condition: summarize([row[arm] for row in traces if row["condition"] == condition])
                       for condition in conditions} for arm in ("rtm", "direct")}
    primary = {arm: mean(row[arm]["brier"] for row in traces if row["condition"] in ("independent", "replay"))
               for arm in summaries}
    print(json.dumps({"run": args.run, "model": runtime.identity, "weightsDigest": result(183)["weightsDigest"],
                      "seconds": monotonic() - started, "candidate": args.candidate, "lookahead": args.lookahead,
                      "primaryBrier": primary, "summaries": summaries, "traces": traces}, indent=2))


if __name__ == "__main__":
    main()
