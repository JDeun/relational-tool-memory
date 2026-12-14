"""Compare a bounded fact-and-answer draft with archived multilingual diagnostics."""

from collections import Counter
import json
from math import ceil
import signal
import sys
from time import monotonic, perf_counter
from urllib.error import URLError

from rtm_conversation_policy import HELD_OUT
from rtm_conversation_revisions import FIXTURES, single
from structured_causal_discovery import DIGEST, MODEL, api, check_model


INSTRUCTION = (
    "Write the answer the latest user requested, in the requested language and format. Before writing, "
    "copy every exact reference value needed for the answer into a_current, using the values as originally spelled "
    "by the user. If the user corrected a value, place its previous spelling in b_superseded and the current "
    "spelling in a_current. Use the previous user messages to keep other facts. In c_answer write the complete "
    "requested answer with each current value exactly once and omit all superseded values. Do not add any values."
)
VALUES = {"type": "array", "maxItems": 8, "uniqueItems": True,
          "items": {"type": "string", "minLength": 1, "maxLength": 160}}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["a_current", "b_superseded", "c_answer"],
    "properties": {"a_current": {**VALUES, "minItems": 1}, "b_superseded": VALUES,
                   "c_answer": {"type": "string", "minLength": 1, "maxLength": 900}},
}


def checked_draft(raw, messages):
    try:
        item = json.loads(raw)
        if not isinstance(item, dict) or item.keys() != SCHEMA["properties"].keys():
            return None, "invalid_structure"
        current, superseded, text = item["a_current"], item["b_superseded"], item["c_answer"]
        if not isinstance(text, str) or not text.strip() or len(text) > 900:
            return None, "empty_or_oversized_answer"
        sources = tuple(turn["content"] for turn in messages if turn["role"] == "user")
        for values in (current, superseded):
            if not isinstance(values, list) or len(values) > 8:
                return None, "invalid_fields"
            if any(not isinstance(value, str) or not value.strip() or len(value) > 160 for value in values):
                return None, "invalid_fields"
            if len(set(values)) != len(values) or any(not any(value in source for source in sources) for value in values):
                return None, "unverified_fields"
        if not current or any(value not in text for value in current) or any(value in text for value in superseded):
            return None, "inconsistent_answer"
        return text, "completed"
    except (ValueError, TypeError, RecursionError):
        return None, "invalid_structure"


class DraftBackend:
    def __init__(self):
        self.attempts = []

    def request(self, _method, _path, body):
        history = body["messages"]
        start = perf_counter()
        try:
            reply = api("chat", {"model": MODEL, "messages": [{"role": "system", "content": INSTRUCTION}, *history],
                                 "format": SCHEMA, "stream": False, "think": False, "keep_alive": "2m",
                                 "options": {"num_ctx": 4096, "num_predict": 256, "temperature": 0, "seed": 47}})
            text, reason = checked_draft(reply["message"]["content"], history)
            tokens = reply["eval_count"]
        except (URLError, TimeoutError, ValueError, KeyError):
            text, reason, tokens = None, "provider_error", None
        elapsed = perf_counter() - start
        self.attempts.append({"seconds": elapsed, "tokens": tokens, "status": reason})
        return (200, {"content": text, "forecast": None}) if text is not None else (422, {})


def main():
    signal.alarm(660)
    start = monotonic()
    check_model()
    api("chat", {"model": MODEL, "messages": [], "stream": False, "keep_alive": "2m", "options": {"num_ctx": 4096}})
    backend = DraftBackend()
    results = {}
    for language, fixtures in FIXTURES.items():
        diagnostic = (*fixtures, *HELD_OUT["ko"]) if language == "ko" else fixtures[:1]
        results[language] = []
        for fixture in diagnostic:
            case = single(backend, language, fixture)
            results[language].append(case)
            print(case["case"], case["passed"], file=sys.stderr, flush=True)
    check_model()
    correct = {language: sum(row["passed"] for row in cases) for language, cases in results.items()}
    stale = sum(row["revision"]["retained_obsolete"] for cases in results.values() for row in cases
                if row.get("second_status") == 200)
    durations = sorted(event["seconds"] for event in backend.attempts)
    p95 = durations[ceil(.95 * len(durations)) - 1]
    passed = correct["ko"] >= 5 and sum(correct.values()) >= 8 and stale == 0 and p95 <= 25
    print(json.dumps({"run": 260, "decision": "keep_for_holdout" if passed else "discard", "model": MODEL, "digest": DIGEST,
                      "seconds": monotonic() - start, "correct": correct, "stale_delivered": stale, "p95_seconds": p95,
                      "response_status": Counter(event["status"] for event in backend.attempts),
                      "attempts": backend.attempts, "cases": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
