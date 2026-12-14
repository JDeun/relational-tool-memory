"""Pair global and per-record field registries on fresh multilingual conversations."""

import asyncio
import json
from math import ceil
import sys

from rtm_field_summary_screen import ProfiledChat
from rtm_service.chat import history
from rtm_summary_autonomous_plan import evaluate as global_registry
from rtm_summary_typed_plan import SCHEMAS, trial as typed_registry
from structured_causal_discovery import DIGEST, MODEL


PICKUP = (("permit", "pickup point", "Maple Booth"), ("dispatch", "destination", "Slate Warehouse"))
DATES = (("inspection", "start time", "09:47"), ("subscription", "renewal date", "2032-11-07"))
WINDOW = (("dispatch", "arrival date", "2032-12-06"), ("inspection", "end time", "18:33"))
AMBIGUOUS = (("permit", "activation date", ""), ("dispatch", "carrier", "Willow Freight"))
CASES = (
    (PICKUP, ("Teal Kiosk", "Rain Warehouse", "Teal Transfer", "Owl Annex")),
    (DATES, ("07:09", "2032-10-07", "2032-10-21", "07:19")),
    (WINDOW, ("2032-12-01", "17:11", "2032-11-16", "20:07")),
    (AMBIGUOUS, ("2032-08-02", "2032-08-09", "2032-08-19")),
)
LANGUAGES = {
    "en": (
        ("Permit {a} can be picked up at Teal Kiosk. Dispatch {b} is bound for Rain Warehouse. Dispatch {c} is bound for Teal Transfer.",
         "Permit {a} now uses Maple Booth for collection. Dispatch {b} will go to Slate Warehouse. Both changes are confirmed.",
         "Where do I collect {a}, and where is {b} headed?"),
        ("Inspection {a} starts at 07:09. Subscription {b} renews on 2032-10-07 and is billed on 2032-10-21. There is another permit, {c}.",
         "The first record now starts at 09:47. The renewal of {b} has moved to 2032-11-07. The invoice date is unchanged.",
         "When will {a} begin and on which day does {b} renew?"),
        ("Dispatch {a} leaves on 2032-11-16 and arrives on 2032-12-01. Inspection {b} finishes at 17:11. Inspection {c} finishes at 20:07.",
         "Move the arrival of {a} to 2032-12-06 and the end of {b} to 18:33. These are final.",
         "Give the arrival day for {a} and the finishing time of {b}."),
        ("Permit {a} becomes active on 2032-08-02. Dispatch {b} uses Willow Freight. Permit {c} becomes active on 2032-08-19.",
         "I cancel the old activation day for {a}. No replacement date is confirmed.",
         "What are the confirmed activation day for {a} and the carrier for {b}?"),
        "Someone suggested Owl Annex, 07:19 or 2032-08-09, but these are proposals only.", "I recorded your update.",
    ),
    "es": (
        ("El permiso {a} se recoge en Teal Kiosk. El envío {b} va a Rain Warehouse y el envío {c} a Teal Transfer.",
         "Para recoger el permiso {a} se usará Maple Booth. El envío {b} va ahora a Slate Warehouse. Ya están confirmados los cambios.",
         "¿Dónde recojo {a} y a dónde va {b}?"),
        ("La inspección {a} empieza a las 07:09. La suscripción {b} se renueva el 2032-10-07 y se factura el 2032-10-21. Hay otro permiso, {c}.",
         "El primer registro empieza ahora a las 09:47. La renovación de {b} pasa al 2032-11-07. La facturación sigue igual.",
         "¿A qué hora empieza {a} y qué día se renueva {b}?"),
        ("El envío {a} sale el 2032-11-16 y llega el 2032-12-01. La inspección {b} acaba a las 17:11 y la {c} a las 20:07.",
         "Fijo la llegada de {a} para el 2032-12-06 y el fin de {b} para las 18:33. Son definitivos.",
         "Dime el día de llegada de {a} y la hora de finalización de {b}."),
        ("El permiso {a} entra en vigor el 2032-08-02. El envío {b} lo lleva Willow Freight. El permiso {c} entra en vigor el 2032-08-19.",
         "Anulo el día anterior de activación de {a}. No se ha confirmado una fecha nueva.",
         "¿Qué día comienza la vigencia de {a} y quién transporta {b}? Indica solo lo confirmado."),
        "Se propusieron Owl Annex, 07:19 o 2032-08-09, pero solo son propuestas.", "He anotado el cambio.",
    ),
    "ja": (
        ("許可証 {a} は Teal Kiosk で受け取ります。発送 {b} は Rain Warehouse 行きで、{c} は Teal Transfer 行きです。",
         "許可証 {a} の受取場所を Maple Booth に、発送 {b} の行き先を Slate Warehouse に変更します。どちらも確定です。",
         "{a} はどこで受け取れますか。{b} はどこに届きますか。"),
        ("点検 {a} は07:09開始です。契約 {b} は2032-10-07更新、2032-10-21請求です。別に許可証 {c} があります。",
         "最初の記録の開始時刻は09:47に変わります。{b} の更新日は2032-11-07に変更し、請求日はそのままです。",
         "{a} は何時に始まり、{b} は何日に更新しますか。"),
        ("発送 {a} は2032-11-16出発、2032-12-01到着です。点検 {b} の終了は17:11、{c} の終了は20:07です。",
         "{a} の到着を2032-12-06に、{b} の終了を18:33に訂正し確定します。",
         "{a} の到着日と {b} の終了時刻を教えてください。"),
        ("許可証 {a} は2032-08-02から有効です。発送 {b} は Willow Freight が運び、許可証 {c} は2032-08-19から有効です。",
         "{a} の旧有効開始日は取り消します。新しい日付はまだ確定していません。",
         "{a} の確定した有効開始日と {b} の運送業者を教えてください。"),
        "Owl Annex、07:19、2032-08-09は提案にすぎません。", "更新内容を記録しました。",
    ),
    "ko": (
        ("허가증 {a}는 Teal Kiosk에서 수령합니다. 발송 {b}의 도착지는 Rain Warehouse이고 {c}는 Teal Transfer입니다.",
         "허가증 {a} 수령처를 Maple Booth로, 발송 {b} 도착지를 Slate Warehouse로 변경합니다. 둘 다 확정입니다.",
         "{a}는 어디서 받고 {b}는 어디로 가나요?"),
        ("점검 {a}는 07:09에 시작합니다. 구독 {b}는 2032-10-07에 갱신되고 2032-10-21에 청구됩니다. 별도 허가증은 {c}입니다.",
         "첫 번째 기록의 시작 시각을 09:47로 수정합니다. {b}의 갱신일은 2032-11-07로 바뀌고 청구일은 그대로입니다.",
         "{a}는 몇 시에 시작하고 {b}는 며칠에 갱신하나요?"),
        ("발송 {a}는 2032-11-16에 출발해 2032-12-01에 도착합니다. 점검 {b}는 17:11, {c}는 20:07에 끝납니다.",
         "{a} 도착일을 2032-12-06로, {b} 종료 시각을 18:33으로 정정합니다. 둘 다 확정입니다.",
         "{a}의 도착 날짜와 {b}의 종료 시각을 알려 주세요."),
        ("허가증 {a}는 2032-08-02부터 유효합니다. 발송 {b}의 운송사는 Willow Freight이고 허가증 {c}는 2032-08-19부터 유효합니다.",
         "{a}의 기존 유효 시작일을 취소합니다. 새 날짜는 아직 확정되지 않았습니다.",
         "확정된 {a}의 활성일과 {b}의 운송사를 알려 주세요."),
        "Owl Annex, 07:19, 2032-08-09는 제안일 뿐입니다.", "수정 내용을 기록했습니다.",
    ),
}


def holdout():
    for lang, (*conversations, suggestion, acknowledgement) in LANGUAGES.items():
        for index, ((first, update, request), (requested, forbidden)) in enumerate(zip(conversations, CASES, strict=True)):
            records = {key: f"MX-{lang.upper()}{index+1}{num}" for num, key in enumerate("abc", 1)}
            turns = (first, suggestion, update, acknowledgement, request)
            messages = history([{"role": "assistant" if i % 2 else "user", "content": value.format(**records)}
                                for i, value in enumerate(turns)])
            settings = [(records[key], kind, field, value) for key, (kind, field, value) in zip("ab", requested, strict=True)]
            plan = tuple((record, (field,)) for record, _, field, _ in settings)
            values = tuple(item for record, _, _, value in settings for item in (record, value))
            kinds = {record: kind for record, kind, _, _ in settings}
            kinds[records["c"]] = ("dispatch", "permit", "inspection", "permit")[index]
            yield lang, index == 3, (f"{lang}-mixed-{index+1}", {"messages": messages}, values, forbidden), plan, kinds


def summarize(rows, arm):
    cases = [row for row in rows if not row["ambiguous"]]
    counts = {lang: sum(row[arm]["passed"] for row in cases if row["language"] == lang) for lang in LANGUAGES}
    durations = sorted(row[arm]["seconds"] for row in rows)
    return {"correct": sum(counts.values()), "by_language": counts,
            "leaks": sum(bool(row[arm].get("leaks", row[arm].get("leaked"))) for row in rows),
            "withheld": sum(row[arm]["passed"] for row in rows if row["ambiguous"]),
            "p95_seconds": durations[ceil(.95*len(rows))-1]}


async def main():
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    registry = tuple(sorted({field for schema in SCHEMAS.values() for field in schema}))
    rows = []
    for index, (language, ambiguous, sample, plan, kinds) in enumerate(holdout()):
        arms = ("global", "typed") if index % 2 == 0 else ("typed", "global")
        scored = {arm: await (global_registry(model, language, ambiguous, sample, plan, registry) if arm == "global"
                              else typed_registry(model, language, ambiguous, sample, plan, kinds)) for arm in arms}
        rows.append({"case": sample[0], "language": language, "ambiguous": ambiguous, "record_kinds": kinds, **scored})
        print(sample[0], {arm: result["passed"] for arm, result in scored.items()}, file=sys.stderr, flush=True)
    reports = {arm: summarize(rows, arm) for arm in ("global", "typed")}
    baseline, candidate = reports["global"], reports["typed"]
    passed = (candidate["correct"] >= max(11, baseline["correct"]) and min(candidate["by_language"].values()) >= 2
              and candidate["leaks"] == 0 and candidate["withheld"] == 4 and candidate["p95_seconds"] <= 25)
    print(json.dumps({"run": 319, "decision": "eligible-for-service-integration" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "reports": reports, "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
