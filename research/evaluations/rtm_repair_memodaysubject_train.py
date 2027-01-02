"""Bilingual training notices with one relevant and one irrelevant attribute."""

# Each pair of conditions describes an unchanged assignment and a changed one.
# The template places the condition on the promised date or the standard date.
_TEMPLATES = (
    (
        "If the {unit} {keep}, honor the original delivery promise. Otherwise use the current standard delivery date. The {other} has no bearing on that choice.",
        "{unit}가 {keep} 처음 약속한 배송일을 지키세요. 그 외에는 현행 표준 배송일을 적용하세요. {other}는 이 결정과 무관합니다.",
        ("remains the same", "그대로면"),
        ("changes", "바뀌면"),
    ),
    (
        "Ignore the {other} when scheduling delivery. Use the current standard delivery date if the {unit} {reset}. Otherwise keep the date originally promised.",
        "배송 일정을 잡을 때 {other}는 고려하지 마세요. {unit}가 {reset} 현재 표준 배송일로 잡고, 아니면 원래 약속한 날짜를 지키세요.",
        ("has not changed", "바뀌지 않았으면"),
        ("has changed", "바뀌었으면"),
    ),
    (
        "Use the current standard delivery date unless the {unit} {keep}. In that case the initial promised date stands. Disregard the {other} for delivery dates.",
        "현행 표준 배송일을 적용하되 {unit}가 {keep} 최초 약정일을 지킵니다. 배송일 산정에서 {other}는 제외합니다.",
        ("matches the original booking", "예약 당시와 같으면"),
        ("differs from the original booking", "예약 당시와 다르면"),
    ),
    (
        "The {other} does not affect your delivery date. We keep the date we first promised unless the {unit} {reset}. In that case we use our current standard delivery date.",
        "{other}는 고객님의 배송일에 영향을 주지 않습니다. 처음 약속한 날짜에 배송하되 {unit}가 {reset} 현행 표준 배송일에 배송합니다.",
        ("is still the one assigned at checkout", "결제 때 배정된 곳과 같으면"),
        ("is no longer the one assigned at checkout", "결제 때 배정된 곳과 다르면"),
    ),
    (
        "Print the current standard delivery date if the {unit} {reset}. For all other orders print the date originally promised. The {other} is irrelevant to the date.",
        "{unit}가 {reset} 현재 표준 배송일을 인쇄하세요. 나머지 주문에는 최초 약속 배송일을 인쇄하세요. {other}는 배송일과 관계없습니다.",
        ("has been retained", "유지됐으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "Set the delivery date independently of the {other}. When the {unit} {keep}, copy the original promised date. Otherwise enter the current standard date.",
        "{other}와 관계없이 배송일을 정하세요. {unit}가 {keep} 원래 약속한 배송일을 옮겨 적고, 그렇지 않으면 현행 표준 배송일을 입력하세요.",
        ("is the one on the original order", "원주문에 적힌 곳과 같으면"),
        (
            "is different from the one on the original order",
            "원주문에 적힌 곳과 다르면",
        ),
    ),
    (
        "Start with the promised delivery date from checkout. Switch to the current standard delivery date when the {unit} {reset}. Never base this switch on the {other}.",
        "결제 시 약속한 배송일을 먼저 불러오세요. {unit}가 {reset} 현재 표준 배송일로 바꾸세요. {other}는 변경 기준에서 제외하세요.",
        ("is unchanged", "바뀌지 않은 경우에만"),
        ("has been switched", "바뀐 경우에만"),
    ),
    (
        "Do not use the {other} to pick a delivery date. Default to the current standard date, but restore the original promise if the {unit} {keep}.",
        "배송일을 고를 때 {other}는 무시하세요. 현행 표준 배송일을 기본으로 하되 {unit}가 {keep} 최초 약정 배송일로 되돌리세요.",
        ("still matches the initial assignment", "최초 배정과 일치하면"),
        ("no longer matches the initial assignment", "최초 배정과 달라졌으면"),
    ),
    (
        "When the {unit} {keep}, confirm the delivery date we first promised. Otherwise confirm the current standard delivery date. Ignore the {other} in both cases.",
        "{unit}가 {keep} 처음 약속한 배송일로 확정하세요. 나머지는 현행 표준 배송일로 확정하세요. 어느 경우든 {other}는 고려하지 마세요.",
        ("has stayed the same since booking", "예약 후 그대로면"),
        ("has changed since booking", "예약 후 변경됐으면"),
    ),
    (
        "Your delivery date is independent of the {other}. If the {unit} {reset}, we apply the current standard delivery date. Otherwise our original delivery promise holds.",
        "고객님의 배송일은 {other}와 무관합니다. {unit}가 {reset} 현행 표준 배송일을 적용하고, 그 밖에는 원래 약속한 배송일을 지킵니다.",
        ("remains as assigned", "처음 배정된 대로면"),
        ("has been switched out", "다른 곳으로 바뀌었으면"),
    ),
    (
        "Quote the original promised delivery date unless the {unit} {reset}. Then quote the current standard delivery date instead. Leave the {other} out of the decision.",
        "원래 약속한 배송일을 안내하세요. 다만 {unit}가 {reset} 현재 표준 배송일을 대신 안내하세요. 안내 날짜를 정할 때 {other}는 빼세요.",
        ("matches the order confirmation", "주문 확인서와 일치하면"),
        ("does not match the order confirmation", "주문 확인서와 일치하지 않으면"),
    ),
    (
        "The {other} is for reference only and cannot affect delivery timing. If the {unit} {keep}, retain the original promised date. Otherwise select the current standard delivery date.",
        "{other}는 참고 사항으로 배송일에는 영향이 없습니다. {unit}가 {keep} 최초 약정 배송일을 유지하세요. 아니면 현행 표준 배송일을 선택하세요.",
        ("has not been replaced", "교체되지 않았으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "On the invoice, show the current standard delivery date when the {unit} {reset}. Otherwise show the date promised at order entry. No change to the {other} affects this date.",
        "{unit}가 {reset} 청구서에 현행 표준 배송일을 표시하세요. 그렇지 않으면 주문 접수 때 약속한 배송일을 표시하세요. {other} 변경 여부는 배송일과 무관합니다.",
        ("is the same as at order entry", "주문 접수 당시와 같으면"),
        ("is different from the one at order entry", "주문 접수 당시와 다르면"),
    ),
    (
        "A change of {other} never affects the delivery date. Keep the date promised at purchase if the {unit} {keep}. In all other cases use the current standard delivery date.",
        "{other}가 바뀌어도 배송일에는 영향이 없습니다. {unit}가 {keep} 구매 시 약속한 날짜를 지키고, 그 외에는 현재 표준 배송일을 따릅니다.",
        ("is still the original one", "처음과 같으면"),
        ("is no longer the original one", "처음과 다르면"),
    ),
    (
        "Schedule delivery for the current standard date. Make an exception when the {unit} {keep} and use the original promised delivery date. The {other} never determines the date.",
        "현행 표준 배송일로 일정을 잡으세요. 예외로 {unit}가 {keep} 원래 약속한 배송일을 적용하세요. {other}는 배송일 결정에 관여하지 않습니다.",
        ("is the one listed on the first receipt", "최초 접수증에 적힌 곳 그대로면"),
        (
            "differs from the one listed on the first receipt",
            "최초 접수증에 적힌 곳과 다르면",
        ),
    ),
    (
        "Disregard the {other} when updating the delivery calendar. Enter the current standard delivery date if the {unit} {reset}. Otherwise enter the delivery date first promised.",
        "배송 일정을 갱신할 때 {other}는 고려 대상이 아닙니다. {unit}가 {reset} 현재 표준 배송일을 적으세요. 나머지는 처음 약속한 배송일을 적으세요.",
        ("has remained unchanged", "변경 없이 유지됐으면"),
        ("has changed", "변경됐으면"),
    ),
)


def _family(english, korean, same, changed):
    def render(template, language, terms):
        return tuple(
            template.format(
                unit=unit, other=other, keep=keep[language], reset=reset[language]
            )
            for unit, other in (terms, terms[::-1])
            for keep, reset in ((same, changed), (changed, same))
        )

    return render(english, 0, ("carrier", "warehouse")), render(
        korean, 1, ("운송사", "창고")
    )


TRAIN = tuple(_family(*row) for row in _TEMPLATES)
