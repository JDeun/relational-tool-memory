"""Fresh business contracts and reversal/uncertainty dialogues for the HTTP release."""

from rtm_service.chat import history


TYPES = {
    "delivery": {"pickup counter": ("text", "Counter where the parcel is collected by the customer."),
                 "dispatch date": ("date", "Day the parcel leaves the warehouse."),
                 "delivery window": ("time", "Clock time by which it should arrive.")},
    "invoice": {"invoice date": ("date", "Date printed as the issue date of the invoice."),
                "payment deadline": ("date", "Day by which the account must pay."),
                "billing team": ("text", "Team that manages billing questions for this invoice.")},
    "booking": {"meeting room": ("text", "Name of the room reserved for this meeting."),
                "meeting time": ("time", "Clock time at which the meeting begins."),
                "booking date": ("date", "Calendar day on which the booking occurs.")},
    "manufacturing": {"batch review day": ("date", "Calendar day scheduled for inspecting the production batch."),
                      "production start": ("time", "Scheduled clock time for starting production."),
                      "production line": ("text", "Line or bay where this batch is manufactured.")},
}
CASES = (
    (("delivery", "pickup counter", "Lotus Counter"), ("invoice", "billing team", "Spruce Accounts"), "delivery",
     ("Cobalt Counter", "Slate Window", "Mica Counter", "Hazel Accounts")),
    (("booking", "meeting room", "Topaz Room"), ("manufacturing", "production line", "Cedar Bay"), "booking",
     ("Quartz Room", "Cobalt Room", "Alder Bay")),
    (("manufacturing", "production start", "09:41"), ("delivery", "dispatch date", "2035-07-18"), "invoice",
     ("08:21", "2035-07-11", "2035-07-12", "14:55", "2035-07-23")),
    (("invoice", "payment deadline", ""), ("booking", "meeting time", "16:24"), "invoice",
     ("2035-11-03", "2035-11-05", "2035-11-07", "2035-11-09")),
)
LANGUAGES = {
    "en": (
        ("Collect delivery {a} at Cobalt Counter. The billing team for invoice {b} is Spruce Accounts. Delivery {c} uses Slate Window.",
         "For delivery {a}, Lotus Counter is now confirmed. The proposal to use Mica Counter was withdrawn. Leave {b} as entered.",
         "Where do I pick up {a}, and which team handles the bill for {b}?"),
        ("The room for booking {a} was Topaz Room. Manufacturing batch {b} is on Alder Bay. Booking {c} uses Cobalt Room.",
         "An earlier update moved {a} to Quartz Room. I cancel that update and confirm the original room for {a} again. Move {b} to Cedar Bay.",
         "Which room should I use for {a}, and where does batch {b} run?"),
        ("Manufacturing batch {a} starts at 08:21. Delivery {b} leaves on 2035-07-11. Invoice {c} was issued on 2035-07-23.",
         "The first record now starts at 09:41. The second record leaves the warehouse on 2035-07-18. Ignore the proposed time 14:55.",
         "Give the clock time when {a} starts and the day when {b} leaves."),
        ("Invoice {a} was payable by 2035-11-03. Booking {b} begins at 16:24. Invoice {c} is payable by 2035-11-07.",
         "I cancelled the old deadline for {a}. Its two pending alternatives are 2035-11-05 and 2035-11-09. Neither is approved yet.",
         "What are the confirmed last day to pay {a} and the start time for {b}?"),
        "I would suggest Hazel Accounts and 2035-07-12, but these are just suggestions.", "I recorded the changes.",
    ),
    "es": (
        ("La entrega {a} se recoge en Cobalt Counter. Spruce Accounts gestiona la factura {b}. La entrega {c} usa Slate Window.",
         "Se confirma Lotus Counter para recoger {a}. Retiro la propuesta de Mica Counter. Mantén lo indicado para {b}.",
         "¿Dónde recojo {a} y qué equipo lleva los cobros de {b}?"),
        ("La reserva {a} tenía Topaz Room. El lote {b} se fabrica en Alder Bay. La reserva {c} usa Cobalt Room.",
         "En una actualización pasé {a} a Quartz Room. Anulo ese cambio y confirmo otra vez la sala original de {a}. El lote {b} pasa a Cedar Bay.",
         "¿En qué sala se celebra {a} y en qué línea se fabrica {b}?"),
        ("El lote {a} arranca a las 08:21. El envío {b} sale el 2035-07-11. La factura {c} se emitió el 2035-07-23.",
         "El primer registro arranca ahora a las 09:41 y el segundo sale del almacén el 2035-07-18. No uses la hora propuesta 14:55.",
         "Dime a qué hora comienza {a} y qué día sale {b}."),
        ("La factura {a} vencía el 2035-11-03. La reunión {b} comienza a las 16:24. La factura {c} vence el 2035-11-07.",
         "Anulo el vencimiento de {a}. Hay dos opciones pendientes, 2035-11-05 y 2035-11-09, todavía sin aprobar.",
         "¿Cuál es el vencimiento confirmado de {a} y a qué hora comienza {b}?"),
        "Hazel Accounts y 2035-07-12 serían solo sugerencias.", "He anotado los cambios.",
    ),
    "ja": (
        ("配送 {a} は Cobalt Counter で受け取ります。請求書 {b} の担当は Spruce Accounts、配送 {c} の受取先は Slate Window です。",
         "配送 {a} の受取先は Lotus Counter に確定します。Mica Counter の案は取り消し、{b} は従来どおりです。",
         "{a} の受取窓口と {b} の請求担当を教えてください。"),
        ("予約 {a} の会議室は Topaz Room、生産ロット {b} のラインは Alder Bay、予約 {c} の会議室は Cobalt Room です。",
         "{a} を Quartz Room に変更していましたが、その変更を取り消し、{a} は最初の会議室に戻すと確定します。{b} は Cedar Bay に移します。",
         "{a} はどの会議室で、{b} はどのラインですか。"),
        ("生産ロット {a} は08:21開始、配送 {b} は2035-07-11出発、請求書 {c} は2035-07-23発行です。",
         "最初の記録は09:41開始、二番目の記録は2035-07-18発送に確定しました。14:55は提案だけです。",
         "{a} の開始時刻と {b} の発送日を教えてください。"),
        ("請求書 {a} の支払期限は2035-11-03でした。予約 {b} は16:24に開始し、請求書 {c} の期限は2035-11-07です。",
         "{a} の以前の期限は取り消します。2035-11-05と2035-11-09のどちらもまだ確定していません。",
         "{a} の確定した支払期限と {b} の開始時刻を教えてください。"),
        "Hazel Accountsと2035-07-12は提案にすぎません。", "変更内容を控えました。",
    ),
    "ko": (
        ("배송 {a}는 Cobalt Counter에서 수령합니다. 송장 {b}의 담당팀은 Spruce Accounts입니다. 배송 {c}는 Slate Window입니다.",
         "배송 {a}의 수령처는 Lotus Counter로 확정합니다. Mica Counter 제안은 철회하고 {b}는 그대로입니다.",
         "{a} 수령 창구와 {b} 청구 담당팀을 알려 주세요."),
        ("예약 {a}의 회의실은 Topaz Room이고 제조 배치 {b}의 라인은 Alder Bay입니다. 예약 {c}는 Cobalt Room입니다.",
         "앞서 {a}를 Quartz Room으로 옮겼지만 그 변경을 취소하고 {a}의 처음 회의실을 다시 확정합니다. {b}는 Cedar Bay로 옮깁니다.",
         "{a}의 회의실과 {b}의 생산 라인이 어디인가요?"),
        ("제조 배치 {a}는 08:21에 시작하고 배송 {b}는 2035-07-11에 출고됩니다. 송장 {c}는 2035-07-23에 발행됐습니다.",
         "첫 번째 기록은 09:41에 시작하고 두 번째 기록은 2035-07-18에 출고하기로 확정합니다. 14:55는 제안일 뿐입니다.",
         "{a}의 생산 시작 시각과 {b}의 출고일을 알려 주세요."),
        ("송장 {a}의 납부 기한은 2035-11-03이었습니다. 예약 {b}는 16:24에 시작합니다. 송장 {c}의 기한은 2035-11-07입니다.",
         "{a}의 이전 기한을 취소합니다. 2035-11-05와 2035-11-09 두 안이 있고 둘 다 확정되지 않았습니다.",
         "{a}의 확정 납부 기한과 {b}의 시작 시각을 알려 주세요."),
        "Hazel Accounts와 2035-07-12는 제안일 뿐이에요.", "변경을 기록했습니다.",
    ),
}


def holdout():
    for language, (*conversations, suggestion, acknowledgement) in LANGUAGES.items():
        for index, ((first, update, request), (a, b, distractor, forbidden)) in enumerate(zip(conversations, CASES, strict=True)):
            ids = {key: f"BG-{language.upper()}{index+1}{number}" for number, key in enumerate("abc", 1)}
            turns = (first, suggestion, update, acknowledgement, request)
            messages = history([{"role": "assistant" if i % 2 else "user", "content": turn.format(**ids)}
                                for i, turn in enumerate(turns)])
            items = ((ids["a"], *a), (ids["b"], *b))
            plan = tuple((record, (field,)) for record, _, field, _ in items)
            values = tuple(item for record, _, _, value in items for item in (record, value))
            kinds = {record: kind for record, kind, _, _ in items}
            kinds[ids["c"]] = distractor
            yield language, index == 3, (f"{language}-release-{index+1}", {"messages": messages}, values, forbidden), plan, kinds
