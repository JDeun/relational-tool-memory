"""Replay fresh and earlier factual updates on the released API without a relay."""

import argparse
import json
from math import ceil
from pathlib import Path
import sys
from time import monotonic

from rtm_conversation_revisions import single
from rtm_multilingual_revision_context import LANGUAGES, dialogue_service, score
from rtm_multilingual_source_holdout import ROUTE, fresh_history
from rtm_service.verified_summary import INSTRUCTION
from rtm_summary_source_diagnosis import CANDIDATE
from rtm_verified_summary_holdout import CASES, TimedRoute
from structured_causal_discovery import DIGEST, MODEL


REGRESSION = {"en": 1, "es": 2, "ja": 0, "ko": 1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    assert INSTRUCTION == CANDIDATE, "The active instruction must match the independently verified candidate."
    started = monotonic()
    with dialogue_service(args.checkpoint, args.weights) as (reader, preparation):
        fresh = []
        for index in range(3):
            for language in LANGUAGES:
                code, payload, required, forbidden = fresh_history(language, index)
                result = score(reader, ROUTE, payload, required, forbidden)
                fresh.append({"case": code, "language": language, **result})
                print(code, result["passed"], file=sys.stderr, flush=True)
        old_route = TimedRoute(reader, ROUTE)
        regression = {language: single(old_route, language, CASES[language][index])
                      for language, index in REGRESSION.items()}
    times = sorted(row["seconds"] for row in fresh)
    p95 = times[ceil(.95*len(times))-1]
    passed = all(row["passed"] for row in fresh) and p95 <= 25 and all(row["passed"] for row in regression.values())
    print(json.dumps({"run": 288, "decision": "keep" if passed else "discard", "model": MODEL, "digest": DIGEST,
                      "seconds": monotonic()-started, "preparation": preparation, "fresh_p95_seconds": p95,
                      "fresh": fresh, "regression": regression, "approved_customer_cases": 0},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
