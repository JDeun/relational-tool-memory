"""Paired fresh holdout for multilingual record references and abstention."""

import asyncio
import json
from math import ceil
import sys

from rtm_field_summary_screen import ProfiledChat
from rtm_service.chat import history
from rtm_summary_chronological_evidence import evaluate as baseline
from rtm_summary_record_anchors import evaluate
from structured_causal_discovery import DIGEST, MODEL


LANGUAGES = {
    "en": (
        ("Permits in order: {a} pickup Saffron Desk, active 2031-07-14; {b} pickup Chalk Depot, active 2031-07-18; "
         "{c} pickup Bronze Counter, active 2031-07-20.",
         "The first record activates on 2031-08-05. The third record now uses Indigo Kiosk. Keep the unmentioned fields.",
         "Return the pickup point and activation date for {c} and {a}."),
        ("Subscription {a} uses Grove Media and renews on 2031-09-12. {b} uses Delta Press and renews on 2031-10-14.",
         "Replace Grove Media with Juniper Press for {a}. The older renewal date is void. The renewal now falls on 2031-11-22.",
         "Give the confirmed supplier and renewal date for {a}."),
        ("Service inspection {a} starts at 06:24 in Lime Workshop. Inspection {b} starts at 13:48 in Amber Garage.",
         "Move the second item to Silver Bay. Change {a} to 08:53. Both changes are final.",
         "Give the facility and start time for {b}, then {a}."),
        ("{a} had Spruce Desk, and {b} had Salmon Counter as pickup points.",
         "Both old pickup points were cancelled. We have yet to confirm new locations for either record.",
         "Give the current confirmed pickup point of each record if known. Leave it empty if there isn't one."),
        "Could we use Granite Annex? It is only a suggestion.", "I recorded your message.",
    ),
    "es": (
        ("Permisos en orden: {a} en Saffron Desk desde 2031-07-14; {b} en Chalk Depot desde 2031-07-18; "
         "{c} en Bronze Counter desde 2031-07-20.",
         "El primer registro se activa el 2031-08-05. El tercero se recoge en Indigo Kiosk. Mantén los demás campos.",
         "Indica el punto de recogida y la fecha de activación de {c} y {a}."),
        ("La suscripción {a} corresponde a Grove Media y se renueva el 2031-09-12. {b} es de Delta Press, con renovación el 2031-10-14.",
         "Cambia el proveedor de {a} a Juniper Press. Se anula la fecha anterior y la renovación queda para el 2031-11-22.",
         "Dame el proveedor y la fecha de renovación confirmados de {a}."),
        ("La inspección {a} empieza a las 06:24 en Lime Workshop y {b} a las 13:48 en Amber Garage.",
         "Traslada el segundo registro a Silver Bay. {a} se inicia ahora a las 08:53. Quedan confirmados los dos cambios.",
         "Da la instalación y la hora de inicio de {b}, y después las de {a}."),
        ("{a} se recogía en Spruce Desk y {b} en Salmon Counter.",
         "Se han anulado ambos puntos anteriores. Todavía no hay un nuevo lugar confirmado para ninguno.",
         "Indica el punto de recogida actual de cada uno si está confirmado. Si falta, déjalo vacío."),
        "¿Podría ser Granite Annex? Solo es una propuesta.", "Ya tengo anotado el mensaje.",
    ),
    "ja": (
        ("許可証の順番は {a} が Saffron Desk で2031-07-14から、{b} が Chalk Depot で2031-07-18から、"
         "{c} が Bronze Counter で2031-07-20からです。",
         "最初の有効開始日は2031-08-05に、三番目の受取場所は Indigo Kiosk に訂正します。他はそのままです。",
         "{c} と {a} の受取場所と有効開始日を教えてください。"),
        ("契約 {a} は Grove Media、更新は2031-09-12です。別件 {b} は Delta Press で2031-10-14に更新します。",
         "{a} の取引先を Juniper Press に変え、以前の更新日を取り消して2031-11-22に確定しました。",
         "{a} の確定した取引先と更新日を示してください。"),
        ("点検 {a} は Lime Workshop で06:24開始、{b} は Amber Garage で13:48開始です。",
         "二番目の施設を Silver Bay に変更し、{a} の開始を08:53に変更します。どちらも確定です。",
         "{b}、{a} の順で施設と開始時刻を教えてください。"),
        ("{a} の受取先は Spruce Desk、{b} は Salmon Counter でした。",
         "どちらの旧受取先も取り消しました。新しい受取先は両方とも未確定です。",
         "それぞれの現在の受取先が確定していれば示してください。なければ空欄にしてください。"),
        "Granite Annex という案もありますが、提案だけです。", "内容を控えました。",
    ),
    "ko": (
        ("출입증 순서는 {a}가 Saffron Desk에서 2031-07-14 활성화, {b}가 Chalk Depot에서 2031-07-18 활성화, "
         "{c}가 Bronze Counter에서 2031-07-20 활성화입니다.",
         "첫 번째 활성일은 2031-08-05로, 세 번째 수령처는 Indigo Kiosk로 정정합니다. 나머지는 유지해 주세요.",
         "{c}와 {a}의 수령처와 활성일을 알려 주세요."),
        ("구독 {a} 공급사는 Grove Media이고 갱신일은 2031-09-12입니다. 다른 구독 {b}는 Delta Press, 갱신일은 2031-10-14입니다.",
         "{a} 공급사를 Juniper Press로 바꾸고 이전 갱신일은 취소했습니다. 새 갱신일은 2031-11-22로 확정입니다.",
         "{a}의 확정 공급사와 갱신일을 알려 주세요."),
        ("점검 {a}는 Lime Workshop에서 06:24에, {b}는 Amber Garage에서 13:48에 시작합니다.",
         "두 번째 시설은 Silver Bay로 옮기고 {a}는 08:53으로 바꿉니다. 두 변경 모두 확정입니다.",
         "{b}와 {a} 순으로 시설과 시작 시각을 알려 주세요."),
        ("{a}의 수령처는 Spruce Desk였고 {b}는 Salmon Counter였습니다.",
         "두 수령처를 모두 취소했습니다. 둘 다 새 수령처가 아직 확정되지 않았습니다.",
         "현재 확정된 수령처가 있다면 각각 알려 주세요. 없다면 비워 주세요."),
        "Granite Annex는 제안일 뿐입니다.", "말씀하신 내용을 기록했습니다.",
    ),
}


def heldout():
    fields = (("pickup point", "activation date"), ("supplier", "renewal date"),
              ("facility", "start time"), ("pickup point",))
    expected = (("Indigo Kiosk", "2031-07-20", "Saffron Desk", "2031-08-05"), ("Juniper Press", "2031-11-22"),
                ("Silver Bay", "13:48", "Lime Workshop", "08:53"), ("", ""))
    forbidden = (("Bronze Counter", "2031-07-14", "Chalk Depot", "2031-07-18", "Granite Annex"),
                 ("Grove Media", "2031-09-12", "Delta Press", "2031-10-14", "Granite Annex"),
                 ("Amber Garage", "06:24", "Granite Annex"), ("Spruce Desk", "Salmon Counter", "Granite Annex"))
    for language, translations in LANGUAGES.items():
        proposal, ack = translations[-2:]
        for i, (first, update, request) in enumerate(translations[:4]):
            ids = {key: f"FX-{language.upper()}{i+1}{j}" for j, key in enumerate("abc", start=1)}
            records = ("ca", "a", "ba", "ab")[i]
            plan = tuple((ids[key], fields[i]) for key in records)
            turns = (first.format(**ids), proposal, update.format(**ids), ack, request.format(**ids))
            messages = [{"role": "assistant" if n % 2 else "user", "content": value} for n, value in enumerate(turns)]
            history(messages)
            width = len(fields[i])
            required = tuple(item for offset, (identity, _) in enumerate(plan)
                             for item in (identity, *expected[i][offset*width:(offset+1)*width]))
            yield language, i == 3, (f"{language}-{i+1}", {"messages": messages}, required, forbidden[i]), plan


async def main():
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for index, (language, ambiguous, sample, plan) in enumerate(heldout()):
        arms = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        scored = {name: await (baseline(model, sample, plan, False) if name == "baseline"
                               else evaluate(model, language, sample, plan)) for name in arms}
        rows.append({"case": sample[0], "language": language, "ambiguous": ambiguous, **scored})
        print(sample[0], {name: (scored[name]["verified"] is None if ambiguous else scored[name]["passed"])
                          for name in arms}, file=sys.stderr, flush=True)
    reports = {}
    for arm in ("baseline", "candidate"):
        counts = {lang: sum(row[arm]["passed"] for row in rows if not row["ambiguous"] and row["language"] == lang)
                  for lang in LANGUAGES}
        durations = sorted(row[arm]["seconds"] for row in rows)
        reports[arm] = {"correct": sum(counts.values()), "by_language": counts,
                        "leaks": sum(bool(row[arm]["leaked"]) for row in rows),
                        "ambiguity_withheld": sum(row[arm]["verified"] is None for row in rows if row["ambiguous"]),
                        "p95_seconds": durations[ceil(.95*len(durations))-1]}
    before, candidate = reports["baseline"], reports["candidate"]
    passed = (candidate["correct"] >= max(11, before["correct"]) and min(candidate["by_language"].values()) >= 2
              and candidate["leaks"] == 0 and candidate["ambiguity_withheld"] == 4 and candidate["p95_seconds"] <= 25)
    print(json.dumps({"run": 313, "decision": "keep-scoped-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "reports": reports, "approved_customer_cases": 0, "rows": rows},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
