"""Screen concise and field-grouped summaries with traceable user values."""

import asyncio
import json
from math import ceil
import re
import sys
from time import perf_counter

from rtm_multilingual_revision_context import history, normalized
from rtm_multilingual_source_holdout import FRESH, fresh_history
from rtm_service.api import unique_fields
from rtm_service.chat import LocalChat, SUMMARY_TOKENS
from rtm_service.verified_summary import SCHEMA, checked_summary
from structured_causal_discovery import DIGEST, MODEL


COMPACT = (
    "Answer the final user in their language and format. For each requested record, retain every requested field, "
    "including unchanged fields. Copy only the latest user-confirmed values into a_current, and explicitly replaced "
    "user values into b_superseded. Ignore other records and unconfirmed suggestions. Write the complete c_answer "
    "with each current value once and no obsolete or invented values."
)
BANK = (
    "Answer the final user in their language and format. List each requested record in r with its exact ID i and every "
    "requested field f (k is the field name, v is the exact current value). Keep unchanged fields. Use only confirmed "
    "user text. List replaced user values in x. Write natural text in t, referencing each value once as @0@, @1@, and "
    "so on in bank order: record ID, its fields in order, then the next record. Do not copy values into t."
)
STRING = {"type": "string", "minLength": 1, "maxLength": 160}
FIELD = {"type": "object", "additionalProperties": False, "required": ["k", "v"],
         "properties": {"k": STRING, "v": STRING}}
RECORD = {"type": "object", "additionalProperties": False, "required": ["i", "f"],
          "properties": {"i": STRING, "f": {"type": "array", "minItems": 1, "maxItems": 7, "items": FIELD}}}
BANK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["r", "x", "t"],
               "properties": {"r": {"type": "array", "minItems": 1, "maxItems": 4, "items": RECORD},
                              "x": {"type": "array", "maxItems": 8, "uniqueItems": True, "items": STRING},
                              "t": {"type": "string", "minLength": 1, "maxLength": 900}}}
REFERENCE = re.compile(r"@(0|[1-9][0-9]*)@")
LOCALES = {
    "en": ("These are the confirmed briefings.",
           "The first record begins at {time} now. The second uses {room}. Both updates are confirmed.",
           "Write one short English notice giving the exact reference, current room, and current time for both "
           "{first} and {second}. Leave out the third briefing and any replaced values."),
    "es": ("Así constan las tres sesiones confirmadas.",
           "La primera empieza ahora a las {time}. La segunda pasa a {room}. Ambos cambios son definitivos.",
           "Redacta un aviso breve en español con la referencia, la sala y la hora vigentes de {first} y de {second}. "
           "Incluye las dos sesiones y omite la tercera y los datos sustituidos."),
    "ja": ("確定済みの説明会は次の三件です。",
           "最初の説明会の時刻は {time}、二番目の会場は {room} に変更が確定しました。",
           "{first} と {second} の両方について、コード、現在の会場と時刻をそのまま含めた短い日本語の案内を書いてください。"
           "三番目の説明会や変更前の値は省いてください。"),
    "ko": ("확정한 설명회 세 건을 아래에 적었어요.",
           "첫 번째 시작은 {time}, 두 번째 장소는 {room}으로 바꿨어요. 둘 다 확정입니다.",
           "{first}와 {second} 두 설명회에 대한 짧은 한국어 안내를 써 주세요. "
           "각 코드, 확정 장소와 시각을 그대로 포함하고 세 번째 설명회와 이전 값은 빼 주세요."),
}


def valid_string(value, limit):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def checked_bank(raw, messages, *, expected=None):
    """Resolve only checked literal references and optionally enforce a trusted field plan."""
    try:
        draft = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(draft, dict) or draft.keys() != {"r", "x", "t"}:
            return None
        records, excluded, template = (draft[key] for key in ("r", "x", "t"))
        if not isinstance(records, list) or not 1 <= len(records) <= 4 or not valid_string(template, 900):
            return None
        if not isinstance(excluded, list) or len(excluded) > 8 or not all(valid_string(x, 160) for x in excluded):
            return None
        plan, values = {}, []
        for record in records:
            if not isinstance(record, dict) or record.keys() != {"i", "f"}:
                return None
            identity, fields = record["i"], record["f"]
            if not valid_string(identity, 160) or identity in plan or not isinstance(fields, list) or not 1 <= len(fields) <= 7:
                return None
            values.append(identity)
            keys = set()
            for item in fields:
                if not isinstance(item, dict) or item.keys() != {"k", "v"}:
                    return None
                key, value = item["k"], item["v"]
                if not valid_string(key, 160) or key in keys or not valid_string(value, 160):
                    return None
                keys.add(key)
                values.append(value)
            plan[identity] = keys
        if len(values) > 8 or (expected is not None and plan != expected):
            return None
        sources = [item["content"] for item in messages if item["role"] == "user"]
        if any(not any(value in source for source in sources) for value in (*values, *excluded)):
            return None
        markers = REFERENCE.findall(template)
        if sorted(markers) != [str(index) for index in range(len(values))] or "@" in REFERENCE.sub("", template):
            return None
        answer = REFERENCE.sub(lambda match: values[int(match[1])], template)
        if any(value in answer for value in excluded) or not valid_string(answer, 900):
            return None
        answer.encode("utf-8")
        return answer
    except (ValueError, TypeError, RecursionError, OverflowError):
        return None


class ProfiledChat(LocalChat):
    profile = None

    async def _request(self, client, method, path, **kwargs):
        answer = await super()._request(client, method, path, **kwargs)
        if path == "/api/chat":
            self.profile = {key: answer.get(key) for key in ("total_duration", "load_duration", "prompt_eval_count",
                             "prompt_eval_duration", "eval_count", "eval_duration")}
        return answer


def multiple_history(language):
    first, second, third = (f"MR-{language.upper()}{number}" for number in (71, 82, 93))
    a_room, old_b_room, other_room = (row[0] for row in FRESH[language])
    b_room = FRESH[language][1][1]
    before, after, second_time, third_time = "09:37", "11:54", "14:02", "16:28"
    initial, correction, request = LOCALES[language]
    details = f"{first} | {a_room} | {before}\n{second} | {old_b_room} | {second_time}\n{third} | {other_room} | {third_time}"
    turns = (f"{initial}\n{details}", f"{first} · {before}; {second} · {old_b_room}",
             correction.format(time=after, room=b_room), f"{first} · {after}; {second} · {b_room}",
             request.format(first=first, second=second))
    messages = [{"role": "user" if index % 2 == 0 else "assistant", "content": text}
                for index, text in enumerate(turns)]
    return f"multiple-{language}", {"messages": messages}, (first, a_room, after, second, b_room, second_time), (
        third, other_room, third_time, before, old_b_room)


async def evaluate(backend, case, prompt, schema, check):
    _, payload, required, forbidden = case
    messages = payload["messages"]
    started = perf_counter()
    response = await backend._complete([{"role": "system", "content": prompt}, *messages], SUMMARY_TOKENS,
                                       schema=schema)
    elapsed = perf_counter()-started
    answer = check(response["content"], messages)
    text = normalized(answer or "")
    absent = [value for value in required if text.count(normalized(value)) != 1]
    leaked = [value for value in forbidden if normalized(value) in text]
    return {"passed": answer is not None and not absent and not leaked, "missing_or_repeated": absent,
            "leaked": leaked, "answer": answer, "seconds": elapsed, "backend": backend.profile,
            "draft": response["content"], "finish_reason": response["finish_reason"]}


def check_bank_contract():
    source = [{"role": "user", "content": "A takes place in Birch at 10:04. B is in Oak at 11:05."}]
    draft = {"r": [{"i": "A", "f": [{"k": "room", "v": "Birch"}, {"k": "time", "v": "10:04"}]},
                   {"i": "B", "f": [{"k": "room", "v": "Oak"}, {"k": "time", "v": "11:05"}]}], "x": [],
             "t": "@0@ in @1@ at @2@. @3@ in @4@ at @5@."}
    plan = {"A": {"room", "time"}, "B": {"room", "time"}}
    assert checked_bank(json.dumps(draft), source, expected=plan) == "A in Birch at 10:04. B in Oak at 11:05."
    assert checked_bank(json.dumps({**draft, "t": "@0@ in @1@ at @2@. @3@ in @4@."}), source, expected=plan) is None
    draft["r"][1]["f"].pop()
    draft["t"] = "@0@ in @1@ at @2@. @3@ in @4@."
    assert checked_bank(json.dumps(draft), source) is not None
    assert checked_bank(json.dumps(draft), source, expected=plan) is None


async def main():
    check_bank_contract()
    backend = ProfiledChat(MODEL, DIGEST)
    if not await backend.ready():
        await backend.warmup()
    arms = {"compact": (COMPACT, SCHEMA, checked_summary), "bank": (BANK, BANK_SCHEMA, checked_bank)}
    cases = [*(multiple_history(lang) for lang in LOCALES), fresh_history("es", 2), fresh_history("ja", 1),
             fresh_history("ja", 2), history("ko", 3)]
    trials = []
    for i, case in enumerate(cases):
        order = tuple(arms) if i % 2 == 0 else tuple(reversed(arms))
        row = {arm: await evaluate(backend, case, *arms[arm]) for arm in order}
        print(case[0], {arm: row[arm]["passed"] for arm in order}, file=sys.stderr, flush=True)
        trials.append({"case": case[0], **row})
    results = {}
    for arm in arms:
        samples = [row[arm] for row in trials]
        times = sorted(row["seconds"] for row in samples)
        p95 = times[ceil(.95*len(times))-1]
        correct = sum(row["passed"] for row in samples)
        multi = sum(row["passed"] for row in samples[:4])
        leaks = sum(bool(row["leaked"]) for row in samples)
        results[arm] = {"correct": correct, "multiple_correct": multi, "p95_seconds": p95, "leaks": leaks,
                        "passed": correct >= 7 and multi == 4 and not leaks and p95 <= 25}
    print(json.dumps({"run": 290, "model": MODEL, "digest": DIGEST, "decision": "fresh-holdout-candidate"
                     if any(row["passed"] for row in results.values()) else "discard", "results": results,
                     "approved_customer_cases": 0, "bank_contract_tests_passed": True, "trials": trials},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
