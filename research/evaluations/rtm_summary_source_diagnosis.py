"""Explain the observed summary abstentions and screen a prompt-only candidate."""

import asyncio
import json

from rtm_multilingual_revision_context import history, normalized
from rtm_service.chat import LocalChat, SUMMARY_TOKENS
from rtm_service.verified_summary import SCHEMA, checked_summary
from structured_causal_discovery import DIGEST, MODEL


BASELINE = (
    "Write the answer the latest user requested, in the requested language and format. Before writing, "
    "copy every exact reference value needed for the answer into a_current, using the values as originally spelled "
    "by the user. If the user corrected a value, place its previous spelling in b_superseded and the current "
    "spelling in a_current. Use the previous user messages to keep other facts. In c_answer write the complete "
    "requested answer with each current value exactly once and omit all superseded values. Do not add any values."
)
CANDIDATE = (
    "Answer the last user message in the requested language and format. Identify the one record that the user asks "
    "about. For each requested field of that record, use the latest value explicitly confirmed by the user. If only "
    "one field was corrected, keep the other confirmed fields for that same record. Ignore all assistant messages "
    "as sources of facts. Ignore other records and merely proposed values. Copy every needed current value exactly "
    "from the user into a_current. Copy only the exact previously confirmed values of the target record that the user "
    "explicitly replaced into b_superseded, or use an empty list if none was replaced. In c_answer write the complete "
    "requested text. Include each a_current value once and omit every b_superseded value. Do not add other facts."
)
CASES = (("ja", 0), ("ja", 3), ("ko", 3), ("en", 0))


async def examine(backend, messages, instruction, required, forbidden):
    response = await backend._complete([{"role": "system", "content": instruction}, *messages], SUMMARY_TOKENS,
                                       schema=SCHEMA)
    raw = response["content"]
    answer = checked_summary(raw, messages)
    user = [message["content"] for message in messages if message["role"] == "user"]
    findings = {}
    try:
        draft = json.loads(raw)
        current, superseded, text = (draft[key] for key in ("a_current", "b_superseded", "c_answer"))
        findings = {"current_without_user_source": [value for value in current if not any(value in msg for msg in user)],
                    "superseded_without_user_source": [value for value in superseded if not any(value in msg for msg in user)],
                    "current_missing_in_draft": [value for value in current if value not in text],
                    "superseded_remaining_in_draft": [value for value in superseded if value in text]}
    except (ValueError, TypeError, KeyError):
        findings = {"invalid_draft_shape": True}
    rendered = normalized(answer or "")
    correct = (answer is not None and all(rendered.count(normalized(value)) == 1 for value in required)
               and all(normalized(value) not in rendered for value in forbidden))
    return {"accepted": answer is not None, "correct": correct, "finish_reason": response["finish_reason"],
            "draft": raw, "findings": findings}


async def main():
    backend = LocalChat(MODEL, DIGEST)
    if not await backend.ready():
        await backend.warmup()
    trials = []
    for language, index in CASES:
        code, payload, required, forbidden = history(language, index)
        arms = {}
        for name, prompt in (("current", BASELINE), ("candidate", CANDIDATE)):
            arms[name] = await examine(backend, payload["messages"], prompt, required, forbidden)
        trials.append({"case": code, "language": language, **arms})
    recovered = sum(not row["current"]["correct"] and row["candidate"]["correct"] for row in trials[:3])
    control = all(trials[3][arm]["correct"] for arm in ("current", "candidate"))
    print(json.dumps({"run": 286, "decision": "new-holdout-candidate" if recovered == 3 and control else "discard",
                      "model": MODEL, "digest": DIGEST, "recovered": recovered, "positive_control_kept": control,
                      "approved_customer_cases": 0, "trials": trials}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
