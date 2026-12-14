"""Check free-form factual corrections across longer, matched multilingual histories."""

import argparse
from contextlib import contextmanager
from http.client import HTTPException
import json
from math import ceil
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
import unicodedata

from rtm_grounded_conversations import prepare
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from structured_causal_discovery import DIGEST, MODEL, check_model


LANGUAGES = {
    "en": (
        "The field briefing {code} was booked for {old_time} in {old_room}, hosted by {team}. "
        "Separately, {other} meets at {other_time} in {other_room}, hosted by {other_team}.",
        "Change the room for {code} to {room}. Its host stays as originally confirmed.",
        "I have also moved {code} to {time}. That is now the confirmed time.",
        "Please write a short, natural English notice for {code}. Give its code, currently confirmed room, time, "
        "and host exactly as written. Skip unrelated bookings, superseded details, and suggestions nobody confirmed.",
    ),
    "es": (
        "La sesión {code} estaba prevista a las {old_time} en {old_room}, a cargo de {team}. "
        "Por separado, {other} se reúne a las {other_time} en {other_room}, a cargo de {other_team}.",
        "Cambia la sala de {code} a {room}. El equipo responsable sigue siendo el original.",
        "También cambié la hora de {code} a las {time}. Esa es la hora confirmada.",
        "Redacta en español un aviso breve y natural para {code}. Incluye el código, la sala y la hora confirmadas, "
        "y el equipo responsable tal como aparecen. Omite otras reservas, datos sustituidos y propuestas sin confirmar.",
    ),
    "ja": (
        "説明会 {code} は {old_time} に {old_room}、担当は {team} で予約しました。"
        "別件の {other} は {other_time} に {other_room}、担当は {other_team} です。",
        "{code} の会場を {room} に変更してください。担当は最初に確定したままです。",
        "{code} の開始時刻も {time} に変更しました。この時間で確定です。",
        "{code} の短い案内文を自然な日本語で書いてください。コード、確定した会場・時刻、担当を記載どおりに入れ、"
        "別件や変更前の値、未確定の提案は省いてください。",
    ),
    "ko": (
        "설명회 {code}는 {old_time}에 {old_room}에서 열고 {team}이 담당합니다. "
        "별개 일정인 {other}는 {other_time}에 {other_room}에서 열고 {other_team}이 담당합니다.",
        "{code}의 장소만 {room}으로 바꿔 주세요. 담당은 처음에 정한 팀 그대로예요.",
        "{code}의 시작 시각도 {time}으로 수정했어요. 이 시간이 최종 확정입니다.",
        "{code}에 대한 자연스러운 한국어 안내를 짧게 써 주세요. 코드, 확정 장소와 시각, 담당팀을 원문 그대로 넣고 "
        "다른 일정이나 이전 정보, 확정되지 않은 제안은 빼 주세요.",
    ),
}
NAMES = {
    "en": (("Pine Room", "Birch Room", "Finch Team", "Cedar Annex", "Lark Team"),
           ("Cloud Hall", "Lake Hall", "Tern Team", "River Annex", "Owl Team"),
           ("Sand Loft", "Dune Loft", "Swift Team", "Salt Annex", "Kite Team"),
           ("Star Suite", "Vale Suite", "Wren Team", "Hill Annex", "Heron Team")),
    "es": (("Sala Cedro", "Sala Sauce", "Equipo Garza", "Anexo Pino", "Equipo Mirlo"),
           ("Salón Niebla", "Salón Lago", "Equipo Halcón", "Anexo Río", "Equipo Paloma"),
           ("Sala Dunas", "Sala Mar", "Equipo Gaviota", "Anexo Valle", "Equipo Lince"),
           ("Sala Estrella", "Sala Luna", "Equipo Águila", "Anexo Monte", "Equipo Zorro")),
    "ja": (("白樺室", "若葉室", "青鷺班", "松雲別館", "小雀班"), ("朝霧館", "波音館", "速波班", "川風別館", "白鳥班"),
           ("砂丘室", "渚風室", "海燕班", "塩風別館", "山猫班"), ("星灯館", "月影館", "山鳩班", "松原別館", "銀狐班")),
    "ko": (("참나무실", "느티나무실", "파랑새팀", "솔숲 별관", "딱새팀"),
           ("아침안개관", "호숫가관", "물총새팀", "강변 별관", "큰고니팀"),
           ("모래언덕실", "물결방", "바다제비팀", "소금길 별관", "삵팀"),
           ("별빛관", "달그림관", "산비둘기팀", "구릉 별관", "여우팀")),
}
TIMES = (("08:41", "09:26", "10:38", "11:52"), ("11:18", "13:42", "15:24", "16:36"),
         ("12:39", "13:56", "17:08", "18:23"), ("07:44", "08:57", "12:01", "16:19"))
ROUTES = {"baseline": "/v2/chat", "verified": "/v2/chat/verified-summary"}


def history(language, index):
    old_room, room, team, other_room, other_team = NAMES[language][index]
    old_time, time, other_time, unconfirmed = TIMES[index]
    code, other = f"F-{language.upper()}{index+61}", f"J-{language.upper()}{index+37}"
    facts = {"code": code, "other": other, "old_time": old_time, "time": time, "other_time": other_time,
             "old_room": old_room, "room": room, "team": team, "other_room": other_room, "other_team": other_team}
    first, room_update, time_update, final = (template.format(**facts) for template in LANGUAGES[language])
    turns = (first, f"{code} · {old_room} · {old_time} · {team}", room_update,
             f"{code} · {room} · {old_time}", time_update, f"{code} · {room} · {unconfirmed}?", final)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": value} for i, value in enumerate(turns)]
    return code, {"messages": messages}, (code, room, time, team), (
        old_room, old_time, other, other_room, other_time, other_team, unconfirmed)


def normalized(value):
    return unicodedata.normalize("NFKC", value).casefold()


def score(reader, route, payload, required, forbidden):
    started = perf_counter()
    try:
        http, answer = reader.request("POST", route, payload)
    except (OSError, HTTPException):
        http, answer = 0, {}
    elapsed = perf_counter()-started
    content = answer.get("content") if http == 200 else None
    text = normalized(content or "")
    missing = [item for item in required if text.count(normalized(item)) != 1]
    leaked = [item for item in forbidden if normalized(item) in text]
    return {"http": http, "state": answer.get("status"), "passed": bool(content) and not missing and not leaked,
            "absent_or_repeated": missing, "leaked": leaked, "seconds": elapsed, "content": content}


def compare(reader):
    rows = []
    for index in range(4):
        for number, language in enumerate(LANGUAGES):
            code, payload, required, forbidden = history(language, index)
            order = tuple(ROUTES) if (index+number) % 2 == 0 else tuple(reversed(ROUTES))
            pair = {arm: score(reader, ROUTES[arm], payload, required, forbidden) for arm in order}
            rows.append({"case": code, "language": language, **pair})
    counts = {arm: {lang: sum(row[arm]["passed"] for row in rows if row["language"] == lang)
                    for lang in LANGUAGES} for arm in ROUTES}
    verified = [row["verified"] for row in rows]
    times = sorted(row["seconds"] for row in verified)
    p95 = times[ceil(.95*len(times))-1]
    leaks = sum(bool(row["leaked"]) for row in verified)
    passes = (sum(counts["verified"].values()) >= 14 and leaks == 0 and p95 <= 25
              and all(counts["verified"][lang] >= max(3, counts["baseline"][lang]) for lang in LANGUAGES))
    return {"scores": counts, "cases": len(rows), "messages_per_case": 7, "verified_p95_seconds": p95,
            "verified_leaks": leaks, "verified_abstained": sum(row["state"] == "abstained" for row in verified),
            "passed": passes, "rows": rows}


@contextmanager
def dialogue_service(checkpoint, weights, *, relay_port=None):
    check_model()
    schema = ToolSchema({"type": "integer"})
    with TemporaryDirectory(prefix="rtm-multilingual-holdout-") as temp:
        directory = Path(temp)
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [{"name": "dialogue-holdout", "schema": schema.document,
                                                   "compound": False, "points": [{"payload": 1, "context": {}}]}]}))
        viewer, executor = (secrets.token_hex(24) for _ in range(2))
        for file, token in (("viewer", viewer), ("executor", executor)):
            (directory / file).write_text(token)
        options = ("--checkpoint", checkpoint, "--schema-manifest", manifest, "--memory-weights", weights,
                   "--chat-model", MODEL, "--chat-digest", DIGEST)
        if relay_port is not None:
            options = (*options, "--chat-port", str(relay_port))
        with serve(directory, options, directory / "ledger.sqlite3", viewer, executor) as (_, reader, writer):
            reader.timeout = 55
            yield reader, prepare(reader, writer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with dialogue_service(args.checkpoint, args.weights) as (reader, prep):
        result = compare(reader)
    print(json.dumps({"run": 285, "decision": "keep" if result["passed"] else "discard", "model": MODEL,
                      "digest": DIGEST, "seconds": monotonic()-started, "preparation": prep,
                      "approved_customer_cases": 0, **result}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
