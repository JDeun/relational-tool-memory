"""Held-out policies with both attributes named and exactly one relevant."""

# Each row contains parallel notices, then the conditions for an unchanged
# and a changed assignment. The two nouns take identical Korean particles.
_NOTICES = (
    # Customer notices naming the deciding attribute first.
    (
        "If the {key} {keep}, your original promised delivery date stands. Otherwise the current standard delivery date applies. The {other} makes no difference.",
        "{key}가 {keep} 처음 약속드린 배송일을 지켜 드려요. 아니면 현재 표준 배송일을 적용해요. {other}는 배송일과 무관해요.",
        ("stays the same", "그대로면"),
        ("changes", "바뀌면"),
    ),
    (
        "We use the current standard delivery day when the {key} {reset}, regardless of the {other}. In all other cases we honor the day originally promised.",
        "{key}가 {reset} {other}와 관계없이 현행 표준 배송일에 배송합니다. 그 외에는 원래 약속한 날에 배송합니다.",
        ("is unchanged", "변경되지 않으면"),
        ("has changed", "변경되면"),
    ),
    (
        "Your parcel is due on the current standard delivery date unless the {key} {keep}. That exception preserves the original delivery promise. The {other} affects packaging only.",
        "현재 표준 배송일에 소포가 도착합니다. 단, {key}가 {keep} 최초 약속일에 도착합니다. {other}는 포장에만 영향을 줍니다.",
        ("matches your booking", "예약 당시와 같으면"),
        ("differs from your booking", "예약 당시와 다르면"),
    ),
    (
        "We’ll keep the delivery date promised at checkout unless the {key} {reset}. Then we’ll use the current standard delivery date, no matter which {other} is assigned.",
        "결제 때 약속한 배송일을 유지해요. 다만 {key}가 {reset} {other}가 어디든 현재 표준 배송일로 바뀌어요.",
        ("is still the one you booked", "예약한 곳 그대로면"),
        ("is no longer the one you booked", "예약한 곳과 달라졌으면"),
    ),
    (
        "When the {key} {keep}, we deliver on the date originally promised. Otherwise expect delivery on the current standard date. A change of {other} never alters this rule.",
        "{key}가 {keep} 원래 약속한 날에 배송해 드립니다. 그렇지 않으면 현재 표준 배송일에 받으십니다. {other} 변경은 배송일에 영향을 주지 않습니다.",
        ("has not been replaced", "교체되지 않았으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "For orders where the {key} {reset}, the current standard delivery date replaces the original promise. Other orders keep the promised date. The {other} only determines the return address.",
        "{key}가 {reset} 현행 표준 배송일로 변경됩니다. 나머지 주문은 처음 약속한 배송일이 유지됩니다. {other}에 따라 달라지는 건 반품 주소뿐입니다.",
        ("remains as assigned", "처음 배정된 대로면"),
        ("has been switched", "다른 곳으로 바뀌었으면"),
    ),
    (
        "As long as the {key} {keep}, the delivery date on your original confirmation is guaranteed, whatever the {other}. Otherwise the current standard delivery date applies.",
        "{key}가 {keep} {other}와 상관없이 최초 확인서의 약정 배송일을 보장합니다. 그 밖에는 현재 표준 배송일을 적용합니다.",
        ("matches the one on your order", "주문서에 적힌 곳과 일치하면"),
        ("differs from the one on your order", "주문서에 적힌 곳과 다르면"),
    ),
    (
        "If the {key} {reset}, look for the current standard delivery date in your account. If not, you’ll see the date we originally promised. The {other} has no bearing on that date.",
        "{key}가 {reset} 주문 내역에 현재 표준 배송일이 표시돼요. 아니면 처음 약속드린 날짜가 보여요. {other}는 날짜 결정에 관여하지 않아요.",
        ("has stayed the same since checkout", "결제 이후 그대로면"),
        ("has changed since checkout", "결제 이후 바뀌었으면"),
    ),
    # Customer notices naming the irrelevant attribute first.
    (
        "The {other} can change without affecting delivery dates. If the {key} {reset}, we use the current standard date. Otherwise we keep the date promised when you ordered.",
        "{other}가 바뀌어도 배송일에는 영향이 없어요. {key}가 {reset} 현재 표준 배송일을 적용해요. 그 외에는 주문 때 약속한 날에 도착해요.",
        ("is still the original one", "처음과 같으면"),
        ("is different now", "처음과 다르면"),
    ),
    (
        "Regardless of the {other}, your original delivery promise holds when the {key} {keep}. In every other case we deliver on the current standard date.",
        "{other}와 무관하게 {key}가 {keep} 원래 약속한 배송일이 유효합니다. 그 외에는 현행 표준 배송일에 배송합니다.",
        ("has not changed", "바뀌지 않았으면"),
        ("has changed", "바뀌었으면"),
    ),
    (
        "The {other} affects the tracking link only. We follow the current standard delivery date unless the {key} {keep}. In that case we stick to the original promised date.",
        "{other}에 따라 달라지는 건 조회 링크뿐이에요. 기본은 현재 표준 배송일이에요. 다만 {key}가 {keep} 처음 약속드린 배송일을 지켜요.",
        ("is the one on your receipt", "영수증에 적힌 곳과 같으면"),
        ("is not the one on your receipt", "영수증에 적힌 곳과 다르면"),
    ),
    (
        "Which {other} handles your order is immaterial to the delivery date. We keep the original promise unless the {key} {reset}. That exception moves delivery to the current standard date.",
        "어느 {other}가 맡아도 배송일 결정에는 차이가 없습니다. 처음 약속한 날에 배송하되 {key}가 {reset} 현재 표준 배송일로 조정합니다.",
        ("is unchanged from checkout", "결제 당시와 같으면"),
        ("differs from the one at checkout", "결제 당시와 다르면"),
    ),
    (
        "A new {other} may change the label design but never the delivery day. When the {key} {reset}, the current standard day applies. Otherwise your original promised delivery day is secure.",
        "{other} 변경으로 라벨 모양은 달라져도 배송일은 바뀌지 않습니다. {key}가 {reset} 현행 표준 배송일을 따릅니다. 나머지는 최초 약정 배송일을 보장합니다.",
        ("has been retained", "그대로 유지됐으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "No matter which {other} is listed, we’ll honor your original delivery date if the {key} {keep}. Otherwise we’ll deliver on the current standard date.",
        "어떤 {other}가 표시되든 {key}가 {keep} 원래 약속한 배송일에 받으실 수 있어요. 그렇지 않으면 현재 표준 배송일에 도착해요.",
        ("matches the initial assignment", "최초 배정과 일치하면"),
        ("does not match the initial assignment", "최초 배정과 일치하지 않으면"),
    ),
    (
        "We disregard the {other} when setting your delivery day. The date promised at booking takes priority if the {key} {keep}. Otherwise the current standard delivery date takes priority.",
        "배송일을 정할 때 {other}는 고려하지 않습니다. {key}가 {keep} 예약 시 약속한 날을 우선합니다. 아니라면 현재 표준 배송일을 우선합니다.",
        ("remains the same", "그대로면"),
        ("has been switched", "바뀌었으면"),
    ),
    (
        "Your delivery date is independent of the {other}. Expect the current standard date when the {key} {reset}. For all other orders the original delivery promise stands.",
        "배송일은 {other}와 별개예요. {key}가 {reset} 현행 표준 배송일에 도착해요. 다른 주문은 처음 약속드린 날에 도착해요.",
        ("is the one originally assigned", "처음 배정된 곳과 같으면"),
        ("is not the one originally assigned", "처음 배정된 곳과 다르면"),
    ),
    # Dispatch instructions naming the deciding attribute first.
    (
        "If the {key} {reset}, print the current standard delivery date. Otherwise print the date promised on the original order. Ignore the {other} for this field.",
        "{key}가 {reset} 현재 표준 배송일을 인쇄하세요. 아니라면 원주문에서 약속한 배송일을 인쇄하세요. 이 칸에는 {other}를 반영하지 마세요.",
        ("has not changed", "변경되지 않았으면"),
        ("has changed", "변경됐으면"),
    ),
    (
        "Retain the original promised delivery date when the {key} {keep}, irrespective of the {other}. Assign the current standard delivery date to the remaining orders.",
        "{key}가 {keep} {other}에 상관없이 최초 약정 배송일을 유지하세요. 남은 주문에는 현행 표준 배송일을 배정하세요.",
        ("matches the intake form", "접수증에 적힌 곳과 같으면"),
        ("differs from the intake form", "접수증에 적힌 곳과 다르면"),
    ),
    (
        "Start with the original delivery promise. Switch to the current standard delivery date if the {key} {reset}. Never switch based on the {other}.",
        "처음 약속한 배송일을 불러오세요. {key}가 {reset} 현재 표준 배송일로 교체하세요. {other}를 근거로 날짜를 바꾸지 마세요.",
        ("is still the one listed at booking", "예약 내역과 일치하면"),
        ("is no longer the one listed at booking", "예약 내역과 달라졌으면"),
    ),
    (
        "Default to the current standard delivery date. Restore the original promised date for orders whose {key} {keep}. Use the {other} only to route paperwork.",
        "기본값은 현재 표준 배송일입니다. {key}가 {keep} 원래 약속한 날짜로 복원하세요. {other}는 서류 전달처를 정할 때만 쓰세요.",
        ("has stayed the same", "계속 같았으면"),
        ("has changed", "달라졌으면"),
    ),
    (
        "Where the {key} {reset}, log the current standard delivery date without consulting the {other}. In every other case log the original promised delivery day.",
        "{key}가 {reset} {other}와 관계없이 현행 표준 배송일을 기록하세요. 그 밖에는 처음 약속한 배송일을 기록하세요.",
        ("is still the one originally assigned", "처음 지정된 대로면"),
        ("has been replaced on the order", "다른 곳으로 교체됐으면"),
    ),
    (
        "Carry forward the promised delivery date from checkout if the {key} {keep}. Otherwise enter the current standard date. The {other} is for billing only.",
        "{key}가 {keep} 결제 때 약속한 배송일을 옮겨 적으세요. 아니면 현재 표준 배송일을 입력하세요. {other}는 정산에만 쓰세요.",
        ("matches the checkout entry", "결제 기록과 같으면"),
        ("does not match the checkout entry", "결제 기록과 다르면"),
    ),
    (
        "Schedule delivery on the date originally promised unless the {key} {reset}. For that exception select the current standard delivery date. Disregard the {other} throughout.",
        "원래 약속한 날로 배송 일정을 잡으세요. 단, {key}가 {reset} 현행 표준 배송일을 선택하세요. 어느 경우든 {other}는 제외하세요.",
        ("is unchanged", "그대로면"),
        ("has been changed", "바뀌었으면"),
    ),
    (
        "Check whether the {key} {keep}. If so, confirm the original promised delivery date. If not, confirm the current standard date. The {other} is irrelevant.",
        "{key}가 {keep} 확인하세요. 맞으면 최초 약정 배송일로 확정하세요. 아니면 현재 표준 배송일로 확정하세요. {other}는 무관합니다.",
        ("is the one originally booked", "처음 예약된 곳과 같은지"),
        ("differs from the one originally booked", "처음 예약된 곳과 다른지"),
    ),
    # Dispatch instructions naming the irrelevant attribute first.
    (
        "Leave the {other} out of the delivery decision. When the {key} {keep}, copy the original promised delivery date. Otherwise copy the current standard date.",
        "배송일 판단에서 {other}는 빼세요. {key}가 {keep} 처음 약속한 배송일을 복사하세요. 나머지는 현재 표준 배송일을 복사하세요.",
        ("has been kept", "유지됐으면"),
        ("has been switched out", "교체됐으면"),
    ),
    (
        "Regardless of the {other}, mark the current standard delivery day if the {key} {reset}. Mark the delivery day originally promised for all remaining orders.",
        "{other}와 무관하게 {key}가 {reset} 현행 표준 배송일을 표시하세요. 남은 건은 최초 약정 배송일을 표시하세요.",
        ("matches the one on file at checkout", "결제 당시 등록된 곳과 같으면"),
        ("differs from the one on file at checkout", "결제 당시 등록된 곳과 다르면"),
    ),
    (
        "Use the {other} to select a label format only. Preserve the original delivery promise unless the {key} {reset}. In that event use the current standard delivery date.",
        "{other}는 라벨 양식 선택에만 사용하세요. 처음 약속한 배송일을 유지하되 {key}가 {reset} 현재 표준 배송일을 적용하세요.",
        ("has not been replaced", "교체되지 않았으면"),
        ("has been replaced", "교체됐으면"),
    ),
    (
        "Ignore the {other} when updating delivery dates. Use the current standard date by default. Override it with the date originally promised if the {key} {keep}.",
        "배송일 갱신 시 {other}는 무시하세요. 기본으로 현재 표준 배송일을 넣으세요. {key}가 {keep} 최초 약정일로 덮어쓰세요.",
        ("is still the one on the order slip", "주문 전표와 일치하면"),
        ("is no longer the one on the order slip", "주문 전표와 일치하지 않으면"),
    ),
    (
        "The {other} affects sorting only. Release the order with the original promised delivery date if the {key} {keep}. Otherwise release it with the current standard date.",
        "{other}는 분류에만 반영하세요. {key}가 {keep} 원래 약속한 배송일로 출고 승인하세요. 그 외에는 현행 표준 배송일로 승인하세요.",
        ("stays as assigned", "배정된 대로면"),
        ("changes after assignment", "배정 후 바뀌면"),
    ),
    (
        "Without reference to the {other}, enter the current standard delivery date when the {key} {reset}. For any other order enter the date promised at intake.",
        "{other}는 고려하지 말고 {key}가 {reset} 현재 표준 배송일을 기입하세요. 나머지 주문에는 접수 때 약속한 배송일을 기입하세요.",
        ("is the same as at intake", "접수 당시와 같으면"),
        ("is different from the one at intake", "접수 당시와 다르면"),
    ),
    (
        "The {other} does not count for scheduling. Post the original promised delivery date unless the {key} {reset}. For that exception post the current standard delivery date.",
        "일정 산정에 {other}를 반영하지 마세요. 최초 약정 배송일을 게시하되 {key}가 {reset} 현재 표준 배송일을 게시하세요.",
        ("has stayed the same since booking", "예약 이후 그대로면"),
        ("has changed since booking", "예약 이후 변경됐으면"),
    ),
    (
        "Exclude the {other} from the date check. If the {key} {keep}, lock in the original promised delivery day. Set all other orders to the current standard delivery day.",
        "날짜 확인 대상에서 {other}를 제외하세요. {key}가 {keep} 처음 약속한 배송일로 고정하세요. 나머지 주문은 현행 표준 배송일로 설정하세요.",
        ("is the one on the original ticket", "최초 작업표의 내용과 같으면"),
        ("is not the one on the original ticket", "최초 작업표의 내용과 다르면"),
    ),
)


def _family(row):
    en, ko, same, different = row
    nouns = (("carrier", "운송사"), ("warehouse", "창고"))
    return tuple(
        tuple(
            text.format(
                key=key[language],
                other=other[language],
                keep=keep[language],
                reset=reset[language],
            )
            for key, other in (nouns, nouns[::-1])
            for keep, reset in ((same, different), (different, same))
        )
        for language, text in enumerate((en, ko))
    )


TEST = tuple(_family(row) for row in _NOTICES)
