"""Compare the two verified instructions on a freshly registered product-API holdout."""

import argparse
import json
from math import ceil
from pathlib import Path
import sys
from threading import Event
from time import monotonic

from rtm_grounded_conversations import backend_relay
from rtm_multilingual_revision_context import LANGUAGES, dialogue_service, score
from rtm_service.verified_summary import INSTRUCTION
from rtm_summary_source_diagnosis import BASELINE, CANDIDATE
from structured_causal_discovery import DIGEST, MODEL


FRESH = {
    "en": (("Alder Room", "Marsh Hall", "Crane Group", "Willow Annex", "Fawn Group", "Birch Group"),
           ("Orchard Hall", "Grove Room", "Kestrel Group", "Brook Annex", "Dove Group", "Finch Group"),
           ("Copper Room", "Silver Loft", "Robin Group", "Iron Annex", "Goose Group", "Otter Group")),
    "es": (("Sala Abedul", "Salón Prado", "Equipo Búho", "Anexo Haya", "Equipo Nutria", "Equipo Ruiseñor"),
           ("Salón Viento", "Sala Trigal", "Equipo Liebre", "Anexo Lomas", "Equipo Delfín", "Equipo Cisne"),
           ("Sala Cobre", "Salón Plata", "Equipo Tejón", "Anexo Hierro", "Equipo Castor", "Equipo Alondra")),
    "ja": (("青葉室", "霞館", "小鹿組", "柳別館", "深雪組", "白鷺組"),
           ("果樹館", "梢室", "千鳥組", "小川別館", "流星組", "日向組"),
           ("銅風室", "銀華館", "木兎組", "鍛冶別館", "水獺組", "隼組")),
    "ko": (("푸른잎실", "들녘관", "노루팀", "버드나무 별관", "눈송이팀", "백로팀"),
           ("과수원실", "바람결관", "도요새팀", "시냇물 별관", "별똥별팀", "햇볕팀"),
           ("구리빛실", "은하관", "수리부엉팀", "대장간 별관", "수달팀", "매날개팀")),
}
PROPOSALS = {
    "en": " Someone floated {suggestion} as an option; nobody has confirmed it.",
    "es": " Alguien propuso las {suggestion}, pero esa opción no está confirmada.",
    "ja": " {suggestion} という案も出ましたが、その時刻は未確定です。",
    "ko": " {suggestion}도 제안됐지만 그 시각은 확정하지 않았어요.",
}
NEW_TEAM = {
    "en": "Update the confirmed host for {code} to {team}.",
    "es": "Confirma a {team} como nuevo equipo responsable de {code}.",
    "ja": "{code} の担当は最終的に {team} に確定しました。",
    "ko": "{code}의 담당팀은 최종적으로 {team}으로 바꿨어요.",
}
TIMES = (("06:43", "10:57", "11:18", "15:51"), ("07:36", "12:14", "14:59", "16:29"),
         ("13:28", "16:53", "18:07", "19:26"))
ROUTE = "/v2/chat/verified-summary"


def fresh_history(language, index):
    old_room, room, team, other_room, other_team, new_team = FRESH[language][index]
    old_time, time, other_time, suggestion = TIMES[index]
    code, other = f"W-{language.upper()}{index+81}", f"D-{language.upper()}{index+15}"
    facts = {"code": code, "other": other, "old_time": old_time, "time": time, "other_time": other_time,
             "old_room": old_room, "room": room, "team": team, "other_room": other_room, "other_team": other_team}
    initial, room_update, time_update, final = (part.format(**facts) for part in LANGUAGES[language])
    ordered = (time_update, room_update) if index == 1 else (room_update, time_update)
    proposed = PROPOSALS[language].format(suggestion=suggestion) if index != 1 else ""
    turns = [initial, f"{code} · {old_room} · {old_time}", ordered[0]+proposed,
             f"{code} · {suggestion}?", ordered[1], f"{code} · {room} · {time}"]
    stale = (old_room, old_time, other, other_room, other_time, other_team, suggestion)
    if index == 2:
        turns.extend((NEW_TEAM[language].format(code=code, team=new_team), f"{code} · {team}"))
        stale = (*stale, team)
        team = new_team
    turns.append(final)
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": part} for i, part in enumerate(turns)]
    return code, {"messages": messages}, (code, room, time, team), stale


def compared(reader, candidate_mode):
    rows = []
    for index in range(3):
        for number, language in enumerate(LANGUAGES):
            code, payload, required, stale = fresh_history(language, index)
            order = ("current", "candidate") if (index+number) % 2 == 0 else ("candidate", "current")
            trial = {"case": code, "language": language, "messages": len(payload["messages"])}
            for arm in order:
                if arm == "candidate":
                    candidate_mode.set()
                else:
                    candidate_mode.clear()
                trial[arm] = score(reader, ROUTE, payload, required, stale)
            rows.append(trial)
            print(code, {arm: trial[arm]["passed"] for arm in order}, file=sys.stderr, flush=True)
    counts = {arm: {lang: sum(row[arm]["passed"] for row in rows if row["language"] == lang)
                    for lang in LANGUAGES} for arm in ("current", "candidate")}
    answers = [row["candidate"] for row in rows]
    times = sorted(row["seconds"] for row in answers)
    p95 = times[ceil(.95*len(times))-1]
    leaks = sum(bool(row["leaked"]) for row in answers)
    improved = sum(counts["candidate"].values())-sum(counts["current"].values())
    passes = (sum(counts["candidate"].values()) >= 11 and leaks == 0 and p95 <= 25 and improved >= 1
              and all(counts["candidate"][lang] >= max(2, counts["current"][lang]) for lang in LANGUAGES))
    return {"scores": counts, "cases": len(rows), "candidate_p95_seconds": p95, "candidate_leaks": leaks,
            "improved": improved, "passed": passes, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    mode = Event()
    relayed = 0

    def transform(request):
        nonlocal relayed
        messages = request.get("messages")
        if messages and messages[0] == {"role": "system", "content": INSTRUCTION}:
            candidate = mode.is_set()
            messages[0] = {"role": "system", "content": CANDIDATE if candidate else BASELINE}
            relayed += candidate
        return request

    with (backend_relay(transform=transform) as (port, _),
          dialogue_service(args.checkpoint, args.weights, relay_port=port) as (reader, preparation)):
        result = compared(reader, mode)
    assert relayed == result["cases"], "Candidate call count differs from the frozen protocol."
    print(json.dumps({"run": 287, "decision": "keep" if result["passed"] else "discard", "model": MODEL,
                      "digest": DIGEST, "seconds": monotonic()-started, "preparation": preparation,
                      "candidate_messages_forwarded": relayed, "approved_customer_cases": 0, **result},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
