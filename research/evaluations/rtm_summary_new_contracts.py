"""Hold out four new operator-declared record schemas from all earlier chat trials."""

import asyncio
import json
import sys

from rtm_field_summary_screen import ProfiledChat
from rtm_service.chat import history
from rtm_summary_cited_status import complete_cited
from rtm_summary_mixed_contracts import summarize
from rtm_summary_typed_plan import trial
from structured_causal_discovery import DIGEST, MODEL


SCHEMAS = {
    "maintenance": {"repair shop": ("text", "Workshop doing the maintenance work."),
                    "return time": ("time", "Clock time the repaired item will be returned."),
                    "service start": ("time", "Clock time the work begins."),
                    "service provider": ("text", "Company carrying out the repair.")},
    "training": {"venue": ("text", "Physical location where attendees will take the training."),
                 "session date": ("date", "Calendar day the training is held."),
                 "registration deadline": ("date", "Last day to register."),
                 "instructor": ("text", "Person teaching the training.")},
    "hold": {"release date": ("date", "Day the shipment is cleared to leave storage."),
             "holding depot": ("text", "Storage location while the shipment is held."),
             "storage operator": ("text", "Company managing the storage site.")},
    "incident": {"review date": ("date", "Scheduled day for reviewing the incident."),
                 "resolution time": ("time", "Clock time at which it was resolved."),
                 "response lead": ("text", "Person or team leading the response."),
                 "incident site": ("text", "Physical location where the incident happened.")},
}
CASES = (
    (("maintenance", "repair shop", "Orchid Workshop"), ("training", "venue", "Lantern Hall"), "training",
     ("Copper Workshop", "Harbor Hall", "Mint Hall", "Glacier Annex")),
    (("hold", "release date", "2034-04-26"), ("incident", "review date", "2034-05-11"), "hold",
     ("2034-04-22", "2034-05-08", "2034-05-17", "2034-04-30")),
    (("maintenance", "return time", "17:22"), ("training", "session date", "2034-06-16"), "maintenance",
     ("14:52", "2034-06-10", "2034-06-04", "07:18", "15:55")),
    (("hold", "release date", ""), ("incident", "response lead", "Iris Team"), "hold",
     ("2034-09-08", "2034-09-13", "2034-09-22")),
)
LANGUAGES = {
    "en": (
        ("Repair {a} was at Copper Workshop. Training {b} is at Lantern Hall, while training {c} is at Harbor Hall.",
         "Training won't move to Mint Hall after all. Send repair {a} to Orchid Workshop instead. Keep the other records as entered.",
         "Which shop has {a}, and where should people go for {b}?"),
        ("The shipping hold {a} releases on 2034-04-22. Incident {b} is reviewed on 2034-05-08. Hold {c} releases on 2034-05-17.",
         "Their final dates are 2034-04-26 for releasing {a} and 2034-05-11 for reviewing {b}.",
         "On what day can {a} leave storage, and on what day do we review {b}?"),
        ("Repair {a} starts at 07:18 and returns at 14:52. Training {b} runs on 2034-06-10 after registration closes on 2034-06-04. Repair {c} returns at 15:55.",
         "Update the first record so the item is returned at 17:22. The date of the second record's training itself is now 2034-06-16.",
         "When should I get {a} back and on which date is the actual training for {b}?"),
        ("The shipping hold {a} releases on 2034-09-08. Iris Team leads the response to incident {b}. Hold {c} releases on 2034-09-22.",
         "The release of {a} is on hold indefinitely. The former release day is invalid and there is no new date.",
         "Give the current release date for {a} and the response lead for {b}, if both are confirmed."),
        "Would Glacier Annex or 2034-04-30 or 2034-09-13 work? These are only suggestions.", "Your changes are recorded.",
    ),
    "es": (
        ("La reparación {a} iba a Copper Workshop. La formación {b} será en Lantern Hall y la {c} en Harbor Hall.",
         "La formación no se traslada a Mint Hall. Envía la reparación {a} a Orchid Workshop. El resto permanece igual.",
         "¿Qué taller tiene {a} y a qué lugar vamos para {b}?"),
        ("La retención del envío {a} termina el 2034-04-22. Se revisa el incidente {b} el 2034-05-08. La retención {c} termina el 2034-05-17.",
         "Confirmo las fechas nuevas: la salida de {a} el 2034-04-26 y la revisión de {b} el 2034-05-11.",
         "¿Qué día deja el depósito {a} y qué día revisamos {b}?"),
        ("La reparación {a} empieza a las 07:18 y se devuelve a las 14:52. La formación {b} se celebra el 2034-06-10 tras cerrar la inscripción el 2034-06-04. La reparación {c} se devuelve a las 15:55.",
         "Para el primer registro confirmo la devolución a las 17:22. Para el segundo, la fecha de la formación pasa al 2034-06-16.",
         "¿A qué hora se devuelve {a} y qué día se realiza la formación {b}?"),
        ("La retención de {a} acaba el 2034-09-08. Iris Team dirige la respuesta del incidente {b}. La retención de {c} acaba el 2034-09-22.",
         "Se suspende indefinidamente la salida de {a}. La fecha anunciada queda sin validez y no hay otra.",
         "Si están confirmados los dos datos, ¿cuál es la fecha de salida de {a} y quién dirige la respuesta de {b}?"),
        "¿Glacier Annex o 2034-04-30 o 2034-09-13? Son solo sugerencias.", "Quedan anotados los cambios.",
    ),
    "ja": (
        ("修理 {a} は Copper Workshop の予定で、研修 {b} の会場は Lantern Hall、研修 {c} は Harbor Hall です。",
         "研修を Mint Hall に移す話は中止です。修理 {a} の依頼先は Orchid Workshop に変えます。他は維持します。",
         "{a} の修理工場と {b} の会場はどこですか。"),
        ("保留中の発送 {a} は2034-04-22に解放され、事案 {b} の確認は2034-05-08です。別の保留 {c} の解放は2034-05-17です。",
         "確定した新しい日付は {a} の解放が2034-04-26、{b} の確認会が2034-05-11です。",
         "{a} は何日に倉庫から出られますか。{b} の確認は何日ですか。"),
        ("修理 {a} は07:18に開始し14:52に返却します。研修 {b} は2034-06-10開催、登録締切は2034-06-04です。別の修理 {c} は15:55返却です。",
         "最初の件は17:22返却に確定し、二番目の研修の開催日は2034-06-16に変えます。",
         "{a} の返却時刻と {b} の研修本番の日を教えてください。"),
        ("保留 {a} は2034-09-08に解除されます。事案 {b} の対応担当は Iris Team です。保留 {c} の解除は2034-09-22です。",
         "{a} の解除は無期限延期です。以前の日付を無効にし、次の日付は決めていません。",
         "両方が確定していれば {a} の解除日と {b} の対応担当を教えてください。"),
        "Glacier Annex、2034-04-30、2034-09-13は提案にすぎません。", "変更内容を承りました。",
    ),
    "ko": (
        ("수리 {a}는 Copper Workshop 예정이고 교육 {b}는 Lantern Hall, 다른 교육 {c}는 Harbor Hall에서 열립니다.",
         "교육을 Mint Hall로 옮기는 건 취소됐습니다. 수리 {a}는 Orchid Workshop으로 변경하고 나머지는 유지합니다.",
         "{a}를 맡은 공방과 {b}의 교육 장소는 어디인가요?"),
        ("보류 화물 {a}의 반출일은 2034-04-22, 사고 {b}의 검토일은 2034-05-08입니다. 별도 화물 {c}는 2034-05-17에 반출합니다.",
         "확정 변경은 {a} 반출일 2034-04-26과 {b} 검토일 2034-05-11입니다.",
         "{a}는 며칠에 보관소에서 나오고 {b}는 며칠에 검토하나요?"),
        ("수리 {a}는 07:18에 시작하고 14:52에 반환합니다. 교육 {b}는 2034-06-10에 열리고 등록 마감은 2034-06-04입니다. 수리 {c}는 15:55에 반환합니다.",
         "첫 번째 건의 반환 시각은 17:22로 확정하고 두 번째 교육의 실제 날짜는 2034-06-16으로 변경합니다.",
         "{a}를 돌려받는 시각과 {b}의 교육 당일 날짜를 알려 주세요."),
        ("보류 화물 {a}는 2034-09-08에 반출합니다. 사고 {b} 대응을 Iris Team이 이끌고 화물 {c}는 2034-09-22에 반출합니다.",
         "{a} 반출은 무기한 연기합니다. 기존 날짜는 무효이고 새 일정은 없습니다.",
         "두 항목이 확정된 경우 {a}의 반출일과 {b}의 대응 책임자를 알려 주세요."),
        "Glacier Annex, 2034-04-30, 2034-09-13은 제안일 뿐입니다.", "변경을 기록했습니다.",
    ),
}


def holdout():
    for language, (*conversations, suggestion, acknowledgement) in LANGUAGES.items():
        for index, ((first, update, request), (left, right, distractor, forbidden)) in enumerate(zip(conversations, CASES, strict=True)):
            ids = {key: f"HL-{language.upper()}{index+1}{number}" for number, key in enumerate("abc", 1)}
            turns = (first, suggestion, update, acknowledgement, request)
            messages = history([{"role": "assistant" if i % 2 else "user", "content": value.format(**ids)}
                                for i, value in enumerate(turns)])
            items = ((ids["a"], *left), (ids["b"], *right))
            plan = tuple((record, (field,)) for record, _, field, _ in items)
            values = tuple(item for record, _, _, value in items for item in (record, value))
            kinds = {record: kind for record, kind, _, _ in items}
            kinds[ids["c"]] = distractor
            yield language, index == 3, (f"{language}-new-{index+1}", {"messages": messages}, values, forbidden), plan, kinds


async def main():
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, ambiguous, sample, plan, kinds in holdout():
        result = await trial(model, language, ambiguous, sample, plan, kinds, complete_cited, schemas=SCHEMAS)
        rows.append({"case": sample[0], "language": language, "ambiguous": ambiguous, "cited": result})
        print(sample[0], result["passed"], file=sys.stderr, flush=True)
    score = summarize(rows, "cited")
    passed = (score["correct"] >= 11 and min(score["by_language"].values()) >= 2 and score["leaks"] == 0
              and score["withheld"] == 4 and score["p95_seconds"] <= 25)
    print(json.dumps({"run": 325, "decision": "eligible-for-service-integration" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "report": score, "approved_customer_cases": 0, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
