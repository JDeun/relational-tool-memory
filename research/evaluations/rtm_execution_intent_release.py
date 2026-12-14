"""Qualify a selected intent instruction through the actual grounded HTTP route."""

import argparse
import json
from pathlib import Path
from time import monotonic

from rtm_execution_intent_comparison import CANDIDATE, QUESTIONS
from rtm_multilingual_execution_holdout import HOLDOUT, STATES, evaluate
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL, status_service
from rtm_service.execution_summary import INSTRUCTION


def evaluate_release(checkpoint, weights, model, digest):
    action_states = {intent: (states[0], states[-1]) for intent, states in STATES.items()}
    paired_questions = {language: {**cases, "history": HOLDOUT[language]["history"]}
                        for language, cases in QUESTIONS.items()}
    started = monotonic()
    with status_service(checkpoint, weights, model, digest, startup_timeout=270) as (client, scopes, attempts):
        startup_and_warmup = monotonic() - started
        holdout = evaluate(client, scopes, attempts, HOLDOUT, STATES, minimum_correct=61, minimum_language=14)
        paired = evaluate(client, scopes, attempts, paired_questions, action_states, minimum_correct=30, minimum_language=7)
        route = "/v2/chat/tool-execution"
        query = {"scope": scopes[0], "attempt": attempts["completed"], "language": "en",
                 "messages": [{"role": "user", "content": QUESTIONS["en"]["outcome"][0]}]}
        assert client.request("POST", route, {**query, "scope": scopes[1]})[0] == 404
        assert client.request("POST", route, {**query, "outcome": 0})[0] == 422
        assert client.request("POST", route, query, auth=False)[0] == 401
    return {"holdout": holdout, "independentQuestions": paired,
            "accepted": holdout["accepted"] and paired["accepted"], "startupAndWarmupSeconds": startup_and_warmup,
            "crossScopeRejected": True, "callerOutcomeRejected": True, "unauthenticatedRejected": True,
            "model": model, "modelDigest": digest, "approvedCustomerCases": 0}


def run(checkpoint, weights, model, digest):
    assert INSTRUCTION == CANDIDATE
    return {"run": 391, **evaluate_release(checkpoint, weights, model, digest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest), indent=2))
