"""Fresh chronological restoration and unresolved suggestions in four languages."""

from rtm_service.chat import history
from rtm_workflow_summary_release_holdout import TYPES


FIELDS = (
    ("booking", "meeting room", "Silver Hall", "Jasper Annex", "Otter Room"),
    ("invoice", "payment deadline", "2036-02-14", "2036-02-21", "2036-02-26"),
    ("manufacturing", "production start", "08:56", "13:19", "16:04"),
    ("booking", "meeting room", "Indigo Hall", "Vanilla Room", "Cypress Studio"),
)
LOCALES = {
    "en": (
        ("The rooms for bookings {a} and {b} are {old} and {other}, respectively.",
         "Move {a} to {new}. That change is confirmed.", "What room is booked for {a} and for {b}?"),
        ("Invoice {a} is due on {old}. Invoice {b} is due on {other}.",
         "The confirmed new payment deadline for {a} is {new}.", "What are the two dates when {a} and {b} must be paid?"),
        ("Production starts at {old} for {a} and at {other} for {b}.",
         "Change the start of {a} to {new}. I have approved it.", "When will production on {a} and {b} start?"),
        "Cancel the update for {a}. I confirm the original value for {a} again. Please keep {b} as it was.",
        "Cancel the current room for {a}. We could return to the original, but that proposal is awaiting approval.",
        "I've recorded this.",
    ),
    "es": (
        ("Las salas de las reservas {a} y {b} son {old} y {other}, en ese orden.",
         "Traslada {a} a {new}. El cambio está confirmado.", "¿Qué salas quedan reservadas para {a} y para {b}?"),
        ("La factura {a} vence el {old}. La factura {b} vence el {other}.",
         "Confirmo el nuevo vencimiento de {a} para el {new}.", "¿Qué día es el último para pagar {a} y qué día para {b}?"),
        ("La producción de {a} empieza a las {old} y la de {b} a las {other}.",
         "Cambio el inicio de {a} a las {new}. El cambio queda aprobado.", "¿A qué hora se inicia la producción de {a} y {b}?"),
        "Anula la actualización de {a}. Confirmo que {a} vuelve al valor que tenía al principio. Mantén {b} igual.",
        "Anulo la sala actual de {a}. Volver a la sala original está pendiente de aprobación.",
        "He registrado el cambio.",
    ),
    "ja": (
        ("予約 {a} の会議室は {old}、予約 {b} の会議室は {other} です。",
         "予約 {a} の会議室を {new} に変更して確定します。", "{a} と {b} の会議室はどこですか。"),
        ("請求書 {a} の支払期限は{old}、請求書 {b} の支払期限は{other}です。",
         "{a} の新しい支払期限を{new}に確定します。", "{a} と {b} はそれぞれいつまでに支払いますか。"),
        ("生産 {a} は{old}に始まります。生産 {b} の開始時刻は{other}です。",
         "生産 {a} の開始は{new}に変更し、確定します。", "{a} と {b} の生産開始時刻を教えてください。"),
        "{a} の変更を取り消します。{a} は元の値に戻すことで確定します。{b} はそのままです。",
        "{a} の現在の会議室を取り消します。元に戻すのは案だけで、承認待ちです。",
        "変更を記録しました。",
    ),
    "ko": (
        ("예약 {a}의 회의실은 {old}입니다. 예약 {b}의 회의실은 {other}입니다.",
         "{a} 회의실을 {new}로 옮겨 확정합니다.", "예약 {a}와 {b}의 회의실을 각각 알려 주세요."),
        ("송장 {a}의 납부 기한은 {old}입니다. 송장 {b}의 납부 기한은 {other}입니다.",
         "{a}의 확정 납부 기한을 {new}로 변경합니다.", "{a}와 {b}는 각각 며칠까지 납부해야 하나요?"),
        ("배치 {a}의 생산 시작 시각은 {old}입니다. 배치 {b}는 {other}에 시작합니다.",
         "{a} 시작 시각을 {new}로 바꾸는 것으로 확정합니다.", "{a}와 {b}는 각각 몇 시에 생산을 시작하나요?"),
        "{a}의 변경을 취소하고 {a}는 최초에 확정한 값으로 되돌립니다. {b}는 유지합니다.",
        "{a}의 현재 회의실을 취소합니다. 원래 회의실로 되돌리는 안은 승인을 기다리는 중입니다.",
        "변경을 기록했습니다.",
    ),
}


def holdout():
    for lang, (*formats, restore, proposed, response) in LOCALES.items():
        for index, (kind, field, old, new, other) in enumerate(FIELDS):
            a, b = (f"RX-{lang.upper()}{index+1}{rank}" for rank in (1, 2))
            values = {"a": a, "b": b, "old": old, "new": new, "other": other}
            initial, edit, request = formats[index % 3]
            ambiguous = index == 3
            action = proposed if ambiguous else restore
            raw = (initial, response, edit, response, action, response, request)
            messages = history([{"role": "assistant" if n % 2 else "user", "content": content.format(**values)}
                                for n, content in enumerate(raw)])
            plan = ((a, (field,)), (b, (field,)))
            expected = (a, "" if ambiguous else old, b, other)
            forbidden = (old, new) if ambiguous else (new,)
            yield lang, ambiguous, (f"{lang}-rollback-{index+1}", {"messages": messages}, expected, forbidden), plan, {a: kind, b: kind}
