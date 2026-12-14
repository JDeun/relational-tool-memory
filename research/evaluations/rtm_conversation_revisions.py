"""Evaluate controlled, free-text revisions across two turns in four languages."""

import argparse
import json
from pathlib import Path
import re
import secrets
import signal
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_grounded_conversations import prepare
from rtm_schema_release import serve
from structured_causal_discovery import DIGEST, MODEL


FIXTURES = {
    "en": (
        ("appointment", "RTM-EA21", "2027-03-18", "2027-03-21", "14:20", "Willow Room"),
        ("shipment", "RTM-ES32", "11:50", "15:40", "2027-04-04", "North Dock"),
        ("support", "RTM-ET43", "Amber Team", "Silver Team", "2027-05-23", "16:10"),
    ),
    "es": (
        ("cita", "RTM-SA25", "2027-06-12", "2027-06-17", "10:20", "Sala Faro"),
        ("entrega", "RTM-SS36", "07:50", "09:40", "2027-07-04", "Muelle Este"),
        ("soporte", "RTM-ST47", "Equipo Pino", "Equipo Roble", "2027-08-23", "12:10"),
    ),
    "ja": (
        ("予約", "RTM-JA29", "2027-09-18", "2027-09-21", "14:50", "さくら会議室"),
        ("配送", "RTM-JS39", "08:20", "10:40", "2027-10-04", "東ゲート"),
        ("サポート", "RTM-JT49", "みどり班", "あお班", "2027-11-23", "17:10"),
    ),
    "ko": (
        ("예약", "RTM-KA21", "2027-12-18", "2027-12-21", "16:20", "별빛 회의실"),
        ("배송", "RTM-KS31", "11:40", "15:20", "2027-02-04", "서쪽 부두"),
        ("지원", "RTM-KT41", "동백팀", "나무팀", "2027-01-23", "10:10"),
    ),
}
LOCALE = {
    "en": (r"\b(the|for|has|will|is|at|you|your)\b",
           "Write a complete English sentence confirming this {topic}. Include all four recorded values verbatim: {values}.",
           "The {topic} value {old} has changed to {new}. Rewrite the confirmation in a complete English sentence. "
           "Keep the other facts, use the four current values verbatim and omit the obsolete value."),
    "es": (r"\b(la|el|de|para|se|en|su|está)\b",
           "Escribe una oración completa en español que confirme esta gestión de {topic}. "
           "Incluye literalmente los cuatro datos registrados: {values}.",
           "El dato {old} de {topic} ha cambiado a {new}. Redacta otra vez la confirmación en una oración completa "
           "en español. Conserva los otros datos, incluye literalmente los cuatro valores vigentes y omite el anterior."),
    "ja": (r"[\u3040-\u309f]{2,}",
           "{topic}の確認を、日本語の完全な文で書いてください。次の四つの登録値をそのまま含めてください：{values}。",
           "{topic}の値が{old}から{new}に変更されました。他の内容を維持し、現在の四つの値をそのまま使って、"
           "日本語の完全な文で書き直してください。変更前の値は記載しないでください。"),
    "ko": (r"[가-힣]{2,}",
           "{topic} 안내를 확인하는 한국어 문장을 써 주세요. 등록된 네 값을 그대로 포함하세요: {values}.",
           "{topic}에서 {old} 값이 {new}로 바뀌었습니다. 다른 사실은 그대로 유지하고, 현재 네 값을 원문 그대로 "
           "사용해 한국어 문장으로 다시 확인해 주세요. 이전 값은 빼 주세요."),
}


def score(text, language, facts, obsolete=None):
    missing = [value for value in facts if value not in text]
    retained = obsolete is not None and obsolete in text
    sentence = bool(re.search(LOCALE[language][0], text, flags=re.IGNORECASE) and re.search(r"[.!?。！？]", text))
    return {"missing": missing, "retained_obsolete": retained, "sentence": sentence,
            "passed": not missing and not retained and sentence}


def single(read, language, fixture):
    topic, identity, before, after, second, third = fixture
    facts = (identity, before, second, third)
    _, first, correction = LOCALE[language]
    messages = [{"role": "user", "content": first.format(topic=topic, values=" | ".join(facts))}]
    status, answer = read.request("POST", "/v2/chat", {"messages": messages})
    first_text = answer["content"] if status == 200 and answer["forecast"] is None else ""
    original = score(first_text or "", language, facts)
    if not first_text:
        return {"case": identity, "first_status": status, "first": original, "revision": None, "passed": False}
    messages.extend(({"role": "assistant", "content": first_text},
                     {"role": "user", "content": correction.format(topic=topic, old=before, new=after)}))
    status, answer = read.request("POST", "/v2/chat", {"messages": messages})
    second_text = answer["content"] if status == 200 and answer["forecast"] is None else ""
    revised = score(second_text or "", language, (identity, after, second, third), obsolete=before)
    return {"case": identity, "first_status": 200, "second_status": status,
            "first": original, "revision": revised, "passed": original["passed"] and revised["passed"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(480)
    start = monotonic()
    with TemporaryDirectory(prefix="rtm-revisions-") as temp:
        directory = Path(temp)
        database = directory / "evidence.sqlite3"
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [{"name": "unused", "schema": {"type": "integer"},
                                                  "compound": False, "points": [{"payload": 0, "context": {}}]}]}))
        viewer, executor = (secrets.token_hex(24) for _ in range(2))
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--schema-manifest", str(manifest),
                  "--memory-weights", str(args.weights), "--chat-model", MODEL, "--chat-digest", DIGEST)
        with serve(directory, common, database, viewer, executor) as (_, read, write):
            read.timeout = 55
            prep = prepare(read, write)
            rows = {language: [single(read, language, fixture) for fixture in fixtures]
                    for language, fixtures in FIXTURES.items()}
    correct = {language: sum(row["passed"] for row in items) for language, items in rows.items()}
    verdict = sum(correct.values()) >= 10 and min(correct.values()) >= 2
    print(json.dumps({"run": 257, "decision": "keep" if verdict else "discard", "seconds": monotonic() - start,
                      "preparation": prep, "model": MODEL, "digest": DIGEST, "correct": correct, "results": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
