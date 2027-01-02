"""Held-out dispatch desk instructions for the delivery date field."""

_CARRIERS = (
    ("carrier", "택배사"),
    ("courier", "운송사"),
    ("delivery company", "배송사"),
    ("shipping provider", "운송 업체"),
)
_WAREHOUSES = (
    ("warehouse", "창고"),
    ("dispatch center", "출고 센터"),
    ("fulfillment center", "물류 센터"),
    ("shipping depot", "출하 거점"),
)

# The two condition pairs always mean unchanged, then changed. The slot names
# indicate which date to use when that condition holds, in either language.
_INSTRUCTIONS = (
    (
        "If the {unit} {keep}, copy the promised delivery date from the original order. Otherwise enter the current standard delivery date.",
        "{subject} {keep} 원주문에 적힌 약속 배송일을 복사하세요. 그 외에는 현재 표준 배송일을 입력하세요.",
        ("matches the order record", "주문 기록과 일치하면"),
        ("differs from the order record", "주문 기록과 다르면"),
    ),
    (
        "Print the current standard delivery date on the label if the {unit} {reset}. In all other cases print the delivery date first promised.",
        "{subject} {reset} 라벨에 현행 표준 배송일을 인쇄하세요. 나머지는 처음 약속한 배송일을 인쇄하세요.",
        ("has stayed the same", "그대로면"),
        ("has changed", "바뀌었으면"),
    ),
    (
        "On the packing slip, use the current standard delivery date unless the {unit} {keep}. For that exception show the original promised delivery date.",
        "포장 명세서에는 현재 표준 배송일을 표시하세요. 단, {subject} {keep} 최초 약정 배송일을 표시하세요.",
        ("is still the original one", "처음과 같으면"),
        ("is different from the original one", "처음과 다르면"),
    ),
    (
        "For a {unit} that {keep}, leave the original delivery promise on the ticket. Otherwise switch the ticket to the current standard delivery date.",
        "{subject} {keep} 작업표에 원래 약속한 배송일을 남기세요. 그렇지 않으면 현행 표준 배송일로 바꾸세요.",
        ("has not been replaced", "교체되지 않았으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "If the {unit} {reset}, stamp the current standard delivery date on the form. Otherwise stamp the date originally promised for delivery.",
        "{subject} {reset} 전표에 현재 표준 배송일을 찍으세요. 그 외에는 처음 약속한 배송일을 찍으세요.",
        ("is the one booked at checkout", "결제 시 배정된 곳과 같으면"),
        ("is no longer the one booked at checkout", "결제 시 배정된 곳과 다르면"),
    ),
    (
        "Carry the original promised delivery date over to the handoff sheet when the {unit} {keep}. Use the current standard delivery date for the rest.",
        "{subject} {keep} 인계표에 최초 약정 배송일을 옮겨 적으세요. 나머지 건은 현재 표준 배송일로 기재하세요.",
        ("remains as assigned", "처음 배정된 대로면"),
        ("has been switched", "다른 곳으로 교체됐으면"),
    ),
    (
        "Keep the original delivery promise in the schedule unless the {unit} {reset}. For that exception, schedule delivery on the current standard date.",
        "배송 일정표에는 원래 약속한 배송일을 유지하세요. 다만 {subject} {reset} 현행 표준 배송일로 잡으세요.",
        ("is unchanged", "바뀌지 않았으면"),
        ("has changed", "변경됐으면"),
    ),
    (
        "On reprint, show the current standard delivery date when the {unit} {reset}. Otherwise reprint the delivery date promised at checkout.",
        "재출력 시 {subject} {reset} 현재 표준 배송일을 표시하세요. 그렇지 않으면 결제 때 약속한 배송일을 다시 인쇄하세요.",
        ("matches the checkout entry", "결제 기록과 같으면"),
        ("does not match the checkout entry", "결제 기록과 다르면"),
    ),
    (
        "When the {unit} {keep}, confirm the original promised delivery date in the app. Otherwise confirm the current standard delivery date.",
        "{subject} {keep} 앱에서 처음 약속한 배송일로 확정하세요. 다른 경우에는 현재 표준 배송일로 확정하세요.",
        ("is the same as at booking", "예약 당시와 같으면"),
        ("is different from the one at booking", "예약 당시와 다르면"),
    ),
    (
        "Enter the current standard delivery date in the release log for orders where the {unit} {reset}. For all others record the delivery date first promised.",
        "{subject} {reset} 출고 대장에 현행 표준 배송일을 적으세요. 그 밖의 주문은 처음 약속한 배송일을 적으세요.",
        ("has not changed since booking", "예약 후 바뀌지 않았으면"),
        ("has changed since booking", "예약 후 바뀌었으면"),
    ),
    (
        "Default to the current standard delivery date on the dispatch screen. Override it with the original promised delivery date if the {unit} {keep}.",
        "출고 화면의 기본값은 현재 표준 배송일로 두세요. {subject} {keep} 최초 약정 배송일로 덮어쓰세요.",
        ("still matches the initial assignment", "최초 배정과 일치하면"),
        ("no longer matches the initial assignment", "최초 배정과 달라졌으면"),
    ),
    (
        "Retain the promised delivery day from the first confirmation if the {unit} {keep}. Otherwise select the current standard delivery day from the menu.",
        "{subject} {keep} 첫 확인서의 약속 배송일을 유지하세요. 그렇지 않으면 메뉴에서 현행 표준 배송일을 고르세요.",
        ("is still the one assigned at intake", "접수 때 지정된 곳 그대로면"),
        ("is no longer the one assigned at intake", "접수 때 지정된 곳과 다르면"),
    ),
    (
        "If the {unit} {reset}, set the delivery field to the current standard date. If not, fill it with the delivery date originally promised.",
        "{subject} {reset} 배송일 칸에 현재 표준 배송일을 넣으세요. 아니면 처음 약속한 배송일로 채우세요.",
        ("is still the one on the booking slip", "예약표에 적힌 곳과 같으면"),
        ("differs from the one on the booking slip", "예약표에 적힌 곳과 다르면"),
    ),
    (
        "Use the original promised delivery date on the outgoing message when the {unit} {keep}. Otherwise send the current standard delivery date.",
        "{subject} {keep} 발송 메시지에 처음 약속한 배송일을 넣으세요. 그 외에는 현재 표준 배송일을 보내세요.",
        ("has been retained", "그대로 유지됐으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "Start with the delivery date promised at order entry. Switch to the current standard delivery date if the {unit} {reset}.",
        "먼저 주문 접수 때 약속한 배송일을 불러오세요. {subject} {reset} 현행 표준 배송일로 바꾸세요.",
        ("has not changed", "바뀌지 않은 경우에만"),
        ("has changed", "바뀐 경우에만"),
    ),
    (
        "Put the current standard delivery date in the dispatch file if the {unit} {reset}. Otherwise save the delivery date originally promised.",
        "{subject} {reset} 출고 파일에 현재 표준 배송일을 저장하세요. 나머지 건은 원래 약속한 배송일을 저장하세요.",
        ("is the same one we assigned initially", "최초 지정된 곳과 같으면"),
        ("is different from the one we assigned initially", "최초 지정된 곳과 다르면"),
    ),
    (
        "When the {unit} {reset}, quote the current standard delivery date in the reply. Otherwise quote the date first promised for delivery.",
        "{subject} {reset} 회신에 현재 표준 배송일을 명시하세요. 그렇지 않으면 처음 약속한 배송일을 명시하세요.",
        ("remains unchanged", "변경 없이 유지됐으면"),
        ("has been switched out", "다른 곳으로 바뀌었으면"),
    ),
    (
        "On the order card, mark the promised delivery date from checkout if the {unit} {keep}. Mark the current standard delivery date in all other cases.",
        "{subject} {keep} 주문 카드에 결제 시 약속한 배송일을 표시하세요. 그 외에는 현행 표준 배송일을 표시하세요.",
        ("matches the one recorded at checkout", "결제 내역과 일치하면"),
        ("does not match the one recorded at checkout", "결제 내역과 일치하지 않으면"),
    ),
    (
        "Send the original promised delivery date to print unless the {unit} {reset}. In that event print the current standard delivery date instead.",
        "원래 약속한 배송일을 출력하세요. 단, {subject} {reset} 현재 표준 배송일로 대체해 출력하세요.",
        ("is still the one first assigned", "처음 배정된 곳 그대로면"),
        ("is no longer the one first assigned", "처음 배정된 곳과 달라졌으면"),
    ),
    (
        "Record the current standard delivery date at sign-off for any order whose {unit} {reset}. Sign off all others with the original promised delivery date.",
        "마감 시 {subject} {reset} 현행 표준 배송일을 기록하세요. 나머지 주문은 최초 약정 배송일로 마감하세요.",
        ("stays as originally booked", "원래 예약한 곳 그대로면"),
        ("differs from the original booking", "원래 예약한 곳과 다르면"),
    ),
    (
        "For the next scan, display the delivery date we first promised if the {unit} {keep}. Otherwise display the current standard delivery date.",
        "다음 스캔 때 {subject} {keep} 처음 약속한 배송일을 띄우세요. 나머지는 현재 표준 배송일을 띄우세요.",
        ("is unchanged from the order sheet", "주문서에 적힌 곳과 같으면"),
        ("has changed from the one on the order sheet", "주문서에 적힌 곳과 다르면"),
    ),
    (
        "Choose the current standard delivery date for the summary when the {unit} {reset}. If that test fails, choose the original promised delivery date.",
        "{subject} {reset} 요약표에 현재 표준 배송일을 선택하세요. 이 조건에 맞지 않으면 원래 약속한 배송일을 고르세요.",
        ("has not been swapped", "교체되지 않았으면"),
        ("has been swapped", "교체됐으면"),
    ),
    (
        "Preselect the current standard delivery date for this order. Restore the original delivery promise if the {unit} {keep}.",
        "이 주문은 우선 현행 표준 배송일로 설정하세요. {subject} {keep} 처음 약속한 배송일로 되돌리세요.",
        ("is the one on the initial ticket", "최초 작업표에 적힌 곳과 같으면"),
        ("is not the one on the initial ticket", "최초 작업표에 적힌 곳과 다르면"),
    ),
    (
        "If the {unit} {keep}, transfer the original promised delivery day to the new form. Otherwise fill in the current standard delivery day.",
        "{subject} {keep} 새 양식에 최초 약정 배송일을 옮겨 쓰세요. 그 밖에는 현재 표준 배송일을 기입하세요.",
        ("has stayed the same since checkout", "결제 이후 그대로면"),
        ("has changed since checkout", "결제 이후 바뀌었으면"),
    ),
    (
        "Post the current standard delivery date to the order page when the {unit} {reset}. Otherwise post the delivery date promised on the original order.",
        "{subject} {reset} 주문 페이지에 현재 표준 배송일을 올리세요. 아니면 원주문에서 약속한 배송일을 올리세요.",
        ("still matches the original order", "원주문 내역과 같으면"),
        ("no longer matches the original order", "원주문 내역과 달라졌으면"),
    ),
    (
        "For orders where the {unit} {keep}, lock in the delivery date first promised. Finalize all other orders with the current standard delivery date.",
        "{subject} {keep} 처음 약속한 배송일로 고정하세요. 나머지 주문은 현행 표준 배송일로 확정하세요.",
        ("has not changed since assignment", "배정 후 그대로면"),
        ("has been replaced since assignment", "배정 후 교체됐으면"),
    ),
    (
        "Load the promised delivery date from the original receipt. Replace it with the current standard delivery date if the {unit} {reset}.",
        "영수증에서 처음 약속한 배송일을 불러오세요. {subject} {reset} 현재 표준 배송일로 교체하세요.",
        ("matches the one on the receipt", "영수증에 적힌 곳과 같으면"),
        ("differs from the one on the receipt", "영수증에 적힌 곳과 다르면"),
    ),
    (
        "In the batch report, list the current standard delivery day if the {unit} {reset}. For the remaining entries list the delivery day promised at booking.",
        "일괄 보고서에는 {subject} {reset} 현행 표준 배송일을 쓰세요. 나머지 항목은 예약할 때 약속한 배송일을 쓰세요.",
        ("is unchanged since booking", "예약 이후 바뀌지 않았으면"),
        ("has changed since booking", "예약 이후 바뀌었으면"),
    ),
    (
        "If the {unit} {keep}, tag the parcel with the original promised delivery date. Otherwise tag it with the current standard delivery date.",
        "{subject} {keep} 소포에 원래 약속한 배송일을 표시하세요. 그렇지 않으면 현재 표준 배송일을 표시하세요.",
        ("is still the one on the intake form", "접수증에 적힌 곳과 같으면"),
        ("is different from the one on the intake form", "접수증에 적힌 곳과 다르면"),
    ),
    (
        "Use the current standard delivery date on the final check sheet if the {unit} {reset}. Otherwise tick the original promised delivery date.",
        "{subject} {reset} 최종 점검표에서 현재 표준 배송일에 체크하세요. 그 외에는 최초 약정 배송일에 체크하세요.",
        ("remains the same", "그대로 유지되면"),
        ("has changed", "다른 곳으로 바뀌면"),
    ),
    (
        "Save the current standard delivery date as the default. Make an exception for orders where the {unit} {keep} and save the delivery date first promised.",
        "현재 표준 배송일을 기본값으로 저장하세요. 예외로 {subject} {keep} 처음 약속한 배송일을 저장하세요.",
        ("is the one originally listed", "처음 등록된 곳과 같으면"),
        ("is not the one originally listed", "처음 등록된 곳과 다르면"),
    ),
    (
        "At release, enter the original promised delivery date when the {unit} {keep}. In all other cases submit the current standard delivery date.",
        "출고 승인 시 {subject} {keep} 최초 약정 배송일을 입력하세요. 그 밖의 경우에는 현재 표준 배송일을 제출하세요.",
        ("has not been changed", "변경되지 않았으면"),
        ("has been changed", "변경됐으면"),
    ),
)


def _family(i, row):
    english, korean, same, different = row
    # Each combination of terms appears twice, with reversed date order.
    terms = (_CARRIERS[i % 4], _WAREHOUSES[(i // 4 + i) % 4])
    en, ko = [], []
    for unit, name in terms:
        subject = name + ("이" if name.endswith("점") else "가")
        for keep, reset in ((same, different), (different, same)):
            en.append(english.format(unit=unit, keep=keep[0], reset=reset[0]))
            ko.append(korean.format(subject=subject, keep=keep[1], reset=reset[1]))
    return tuple(en), tuple(ko)


TEST = tuple(_family(i, row) for i, row in enumerate(_INSTRUCTIONS))
