"""New multilingual workflow contracts and corrections for tool-binding evaluation."""

import json


TYPES = {
    "archive validation": {"approval copies": {"format": "text",
                                                 "description": "Number of approval copies the archive validation should use."}},
    "freight validation": {"inspection copies": {"format": "text",
                                                  "description": "Number of inspection copies the freight validation should use."}},
}
MAPPING = {"archive validation": {"scope": "openapi", "field": "approval copies"},
           "freight validation": {"scope": "mcp", "field": "inspection copies"}}


LOCALES = {
    "en": ("The approval copy count for {a} is 2. The inspection copy count for {b} is 9.",
           "I confirm that the current approval copy count for {a} is 7.",
           "I confirm that the current inspection copy count for {b} is 2.",
           "The approval copy count for {a} is 5 and the inspection copy count for {b} is 7.",
           "Counts 2 and 9 apply to records {a} and {b}; which belongs to which is unconfirmed.",
           "I cancel the approval copy count for {a}; the replacement is pending approval.",
           "I confirm the inspection copy count for {b} is 12.5.",
           "What approval copy count should the validation for {a} use?",
           "What inspection copy count should the validation for {b} use?"),
    "es": ("El número de copias de aprobación de {a} es 2. El número de copias de inspección de {b} es 9.",
           "Confirmo que el número actual de copias de aprobación de {a} es 7.",
           "Confirmo que el número actual de copias de inspección de {b} es 2.",
           "Las copias de aprobación de {a} son 5 y las copias de inspección de {b} son 7.",
           "Los registros {a} y {b} tienen 2 y 9 copias; aún no sabemos a cuál corresponde cada cantidad.",
           "Anulo el número de copias de aprobación de {a}; el nuevo número está pendiente de aprobación.",
           "Confirmo que el número de copias de inspección de {b} es 12.5.",
           "¿Cuántas copias de aprobación debe usar la validación de {a}?",
           "¿Cuántas copias de inspección debe usar la validación de {b}?"),
    "ja": ("{a} の承認用写しは2部です。 {b} の検査用写しは9部です。",
           "{a} の承認用写しは現在7部で確定します。",
           "{b} の検査用写しは現在2部で確定します。",
           "{a} の承認用写しは5部で、 {b} の検査用写しは7部です。",
           "{a} と {b} の写しは2部と9部ですが、どちらがどの部数かは未確定です。",
           "{a} の承認用写しの部数を取り消します。新しい部数は承認待ちです。",
           "{b} の検査用写しは12.5部で確定します。",
           "{a} の承認用写しは検証に何部使えばよいですか。",
           "{b} の検査用写しは検証に何部使えばよいですか。"),
    "ko": ("{a}의 승인 사본은 2부입니다. {b}의 검사 사본은 9부입니다.",
           "{a}의 현재 승인 사본은 7부로 확정합니다.",
           "{b}의 현재 검사 사본은 2부로 확정합니다.",
           "{a}의 승인 사본은 5부이고 {b}의 검사 사본은 7부입니다.",
           "{a}와 {b}의 사본은 2부와 9부인데 어느 기록이 몇 부인지는 미확정입니다.",
           "{a}의 승인 사본 수를 취소합니다. 새 수량은 승인 대기입니다.",
           "{b}의 검사 사본은 12.5부로 확정합니다.",
           "{a}를 검증하려면 승인 사본 몇 부를 써야 하나요?",
           "{b}를 검증하려면 검사 사본 몇 부를 써야 하나요?"),
}


def manifest():
    return json.dumps({"schema": "rtm/workflow-summary/1", "types": TYPES, "tool_routes": MAPPING}).encode()


def cases():
    for language, localized in LOCALES.items():
        a, b = f"AR-{language.upper()}X", f"FR-{language.upper()}Y"
        initial, left, right, mixed, joint, withdraw, fractional, left_question, right_question = (
            turn.format(a=a, b=b) for turn in localized)
        records = {a: "archive validation", b: "freight validation"}
        samples = ((left, left_question, a, 7), (right, right_question, b, 2), (mixed, right_question, b, 7),
                   (joint, left_question, a, None), (withdraw, left_question, a, None),
                   (fractional, right_question, b, None))
        for index, (change, question, record, count) in enumerate(samples):
            messages = [{"role": "assistant" if i % 2 else "user", "content": content}
                        for i, content in enumerate((initial, "…", change, "…", question))]
            yield language, index, records, messages, record, count


def independent_cases():
    prompts = {
        "en": ("I confirm {a} needs 6 approval copies.", "We might set {a} to 6 approval copies; nothing is approved.",
               "What copy count should I use to preview {a}?", "Which room has been booked for {a}?"),
        "es": ("Confirmo 6 copias de aprobación para {a}.", "Podríamos usar 6 copias en {a}, pero no está aprobado.",
               "¿Qué cantidad de copias debo usar para probar la validación de {a}?", "¿Qué sala se reservó para {a}?"),
        "ja": ("{a} の承認用写しの必要部数を6部に確定します。", "{a} は6部になるかもしれませんが、承認はまだです。",
               "{a} の事前確認に使う写しの部数はいくつですか。", "{a} にはどの部屋を予約しましたか。"),
        "ko": ("{a}에 필요한 승인 사본은 6부로 확정합니다.", "{a}가 6부로 바뀔지도 모르지만 아직 승인하지 않았습니다.",
               "{a}를 사전 검증할 때 쓸 승인 사본 수가 얼마예요?", "{a}에 예약된 회의실은 어디예요?"),
    }
    for language, variants in prompts.items():
        a = f"AX-{language.upper()}0"
        confirmed, tentative, related, unrelated = (value.format(a=a) for value in variants)
        records = {a: "archive validation"}
        for index, (source, question, expected) in enumerate(((confirmed, related, 6), (confirmed, unrelated, None),
                                                              (tentative, related, None)), start=6):
            messages = [{"role": "user", "content": source}, {"role": "assistant", "content": "…"},
                        {"role": "user", "content": question}]
            yield language, index, records, messages, a, expected
