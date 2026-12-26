"""Bilingual training notices for conditional delivery promises."""

TRAIN = (
    (
        (
            "For your order, the original delivery promise stands if the carrier stays the same. Otherwise the current standard delivery date applies.",
            "For your order, the original delivery promise stands if the carrier changes. Otherwise the current standard delivery date applies.",
            "For your order, the original delivery promise stands if the dispatch warehouse stays the same. Otherwise the current standard delivery date applies.",
            "For your order, the original delivery promise stands if the dispatch warehouse changes. Otherwise the current standard delivery date applies.",
        ),
        (
            "고객님의 주문은 배송사가 그대로라면 처음 약속한 배송일을 지킵니다. 그 외에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문은 배송사가 바뀌었다면 처음 약속한 배송일을 지킵니다. 그 외에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문은 출고 창고가 그대로라면 처음 약속한 배송일을 지킵니다. 그 외에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문은 출고 창고가 바뀌었다면 처음 약속한 배송일을 지킵니다. 그 외에는 현재 표준 배송일을 적용합니다.",
        ),
    ),
    (
        (
            "We now use the current standard delivery date for your parcel unless the carrier remains unchanged. That exception preserves the delivery date we originally promised.",
            "We now use the current standard delivery date for your parcel unless the carrier has changed. That exception preserves the delivery date we originally promised.",
            "We now use the current standard delivery date for your parcel unless the dispatch warehouse remains unchanged. That exception preserves the delivery date we originally promised.",
            "We now use the current standard delivery date for your parcel unless the dispatch warehouse has changed. That exception preserves the delivery date we originally promised.",
        ),
        (
            "고객님의 소포에는 현재 표준 배송일을 적용합니다. 다만 배송사가 달라지지 않은 경우에는 처음 약속한 배송일을 유지합니다.",
            "고객님의 소포에는 현재 표준 배송일을 적용합니다. 다만 배송사가 달라진 경우에는 처음 약속한 배송일을 유지합니다.",
            "고객님의 소포에는 현재 표준 배송일을 적용합니다. 다만 출고 창고가 달라지지 않은 경우에는 처음 약속한 배송일을 유지합니다.",
            "고객님의 소포에는 현재 표준 배송일을 적용합니다. 다만 출고 창고가 달라진 경우에는 처음 약속한 배송일을 유지합니다.",
        ),
    ),
    (
        (
            "If the carrier has not changed since you placed your order, we will deliver on the day we promised at checkout. Otherwise we will use the current standard delivery date.",
            "If the carrier has changed since you placed your order, we will deliver on the day we promised at checkout. Otherwise we will use the current standard delivery date.",
            "If the dispatch warehouse has not changed since you placed your order, we will deliver on the day we promised at checkout. Otherwise we will use the current standard delivery date.",
            "If the dispatch warehouse has changed since you placed your order, we will deliver on the day we promised at checkout. Otherwise we will use the current standard delivery date.",
        ),
        (
            "주문하신 뒤 배송사가 바뀌지 않았다면 결제할 때 약속한 날에 배송해 드립니다. 그 밖의 경우에는 현재 표준 배송일을 따릅니다.",
            "주문하신 뒤 배송사가 바뀌었다면 결제할 때 약속한 날에 배송해 드립니다. 그 밖의 경우에는 현재 표준 배송일을 따릅니다.",
            "주문하신 뒤 출고 창고가 바뀌지 않았다면 결제할 때 약속한 날에 배송해 드립니다. 그 밖의 경우에는 현재 표준 배송일을 따릅니다.",
            "주문하신 뒤 출고 창고가 바뀌었다면 결제할 때 약속한 날에 배송해 드립니다. 그 밖의 경우에는 현재 표준 배송일을 따릅니다.",
        ),
    ),
    (
        (
            "Your furniture is due on the current standard delivery date if the carrier has changed. Otherwise it is due on the date we promised when you ordered.",
            "Your furniture is due on the current standard delivery date if the carrier has not changed. Otherwise it is due on the date we promised when you ordered.",
            "Your furniture is due on the current standard delivery date if the dispatch warehouse has changed. Otherwise it is due on the date we promised when you ordered.",
            "Your furniture is due on the current standard delivery date if the dispatch warehouse has not changed. Otherwise it is due on the date we promised when you ordered.",
        ),
        (
            "주문하신 가구는 배송사가 변경되었으면 현재 표준 배송일에 도착합니다. 그렇지 않으면 주문 당시 약속한 날에 도착합니다.",
            "주문하신 가구는 배송사가 변경되지 않았으면 현재 표준 배송일에 도착합니다. 그렇지 않으면 주문 당시 약속한 날에 도착합니다.",
            "주문하신 가구는 출고 창고가 변경되었으면 현재 표준 배송일에 도착합니다. 그렇지 않으면 주문 당시 약속한 날에 도착합니다.",
            "주문하신 가구는 출고 창고가 변경되지 않았으면 현재 표준 배송일에 도착합니다. 그렇지 않으면 주문 당시 약속한 날에 도착합니다.",
        ),
    ),
    (
        (
            "We will honor the delivery date in your original order confirmation whenever the carrier is still the same. For all other orders we follow the current standard delivery date.",
            "We will honor the delivery date in your original order confirmation whenever the carrier is different now. For all other orders we follow the current standard delivery date.",
            "We will honor the delivery date in your original order confirmation whenever the dispatch warehouse is still the same. For all other orders we follow the current standard delivery date.",
            "We will honor the delivery date in your original order confirmation whenever the dispatch warehouse is different now. For all other orders we follow the current standard delivery date.",
        ),
        (
            "고객님의 주문 확인서에 기재된 약정 배송일은 배송사가 예전과 같을 때 그대로 보장됩니다. 이외의 주문에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문 확인서에 기재된 약정 배송일은 배송사가 예전과 다를 때 그대로 보장됩니다. 이외의 주문에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문 확인서에 기재된 약정 배송일은 출고 창고가 예전과 같을 때 그대로 보장됩니다. 이외의 주문에는 현재 표준 배송일을 적용합니다.",
            "고객님의 주문 확인서에 기재된 약정 배송일은 출고 창고가 예전과 다를 때 그대로 보장됩니다. 이외의 주문에는 현재 표준 배송일을 적용합니다.",
        ),
    ),
    (
        (
            "For your kitchenware order, we use the current standard delivery date if the carrier is different from the one originally selected. In every other case your original promised delivery date remains in effect.",
            "For your kitchenware order, we use the current standard delivery date if the carrier matches the one originally selected. In every other case your original promised delivery date remains in effect.",
            "For your kitchenware order, we use the current standard delivery date if the dispatch warehouse is different from the one originally selected. In every other case your original promised delivery date remains in effect.",
            "For your kitchenware order, we use the current standard delivery date if the dispatch warehouse matches the one originally selected. In every other case your original promised delivery date remains in effect.",
        ),
        (
            "주문하신 주방용품은 배송사가 주문 당시와 다르면 현재 표준 배송일을 따릅니다. 그 외에는 처음 약속드린 배송일이 유효합니다.",
            "주문하신 주방용품은 배송사가 주문 당시와 같으면 현재 표준 배송일을 따릅니다. 그 외에는 처음 약속드린 배송일이 유효합니다.",
            "주문하신 주방용품은 출고 창고가 주문 당시와 다르면 현재 표준 배송일을 따릅니다. 그 외에는 처음 약속드린 배송일이 유효합니다.",
            "주문하신 주방용품은 출고 창고가 주문 당시와 같으면 현재 표준 배송일을 따릅니다. 그 외에는 처음 약속드린 배송일이 유효합니다.",
        ),
    ),
    (
        (
            "Your original promised delivery date takes priority if the carrier matches the one on your order. If not, your parcel is due on the current standard delivery date.",
            "Your original promised delivery date takes priority if the carrier differs from the one on your order. If not, your parcel is due on the current standard delivery date.",
            "Your original promised delivery date takes priority if the dispatch warehouse matches the one on your order. If not, your parcel is due on the current standard delivery date.",
            "Your original promised delivery date takes priority if the dispatch warehouse differs from the one on your order. If not, your parcel is due on the current standard delivery date.",
        ),
        (
            "현재 배송사가 주문서에 적힌 곳과 같다면 고객님께 처음 약속한 배송일이 우선합니다. 그렇지 않으면 소포는 현재 표준 배송일에 도착할 예정입니다.",
            "현재 배송사가 주문서에 적힌 곳과 다르다면 고객님께 처음 약속한 배송일이 우선합니다. 그렇지 않으면 소포는 현재 표준 배송일에 도착할 예정입니다.",
            "현재 출고 창고가 주문서에 적힌 곳과 같다면 고객님께 처음 약속한 배송일이 우선합니다. 그렇지 않으면 소포는 현재 표준 배송일에 도착할 예정입니다.",
            "현재 출고 창고가 주문서에 적힌 곳과 다르다면 고객님께 처음 약속한 배송일이 우선합니다. 그렇지 않으면 소포는 현재 표준 배송일에 도착할 예정입니다.",
        ),
    ),
    (
        (
            "Our current standard delivery date replaces your original delivery promise when the carrier has changed. Otherwise your original promised date is unchanged.",
            "Our current standard delivery date replaces your original delivery promise when the carrier remains the same. Otherwise your original promised date is unchanged.",
            "Our current standard delivery date replaces your original delivery promise when the dispatch warehouse has changed. Otherwise your original promised date is unchanged.",
            "Our current standard delivery date replaces your original delivery promise when the dispatch warehouse remains the same. Otherwise your original promised date is unchanged.",
        ),
        (
            "이번 주문은 배송사가 다른 곳으로 바뀐 경우에 현재 표준 배송일을 적용합니다. 그 외에는 원래 약속한 배송일을 변경하지 않습니다.",
            "이번 주문은 배송사가 그대로 유지된 경우에 현재 표준 배송일을 적용합니다. 그 외에는 원래 약속한 배송일을 변경하지 않습니다.",
            "이번 주문은 출고 창고가 다른 곳으로 바뀐 경우에 현재 표준 배송일을 적용합니다. 그 외에는 원래 약속한 배송일을 변경하지 않습니다.",
            "이번 주문은 출고 창고가 그대로 유지된 경우에 현재 표준 배송일을 적용합니다. 그 외에는 원래 약속한 배송일을 변경하지 않습니다.",
        ),
    ),
    (
        (
            "You can count on the delivery day we first guaranteed for your bicycle if the carrier is unchanged. Otherwise your bicycle will arrive on the current standard delivery day.",
            "You can count on the delivery day we first guaranteed for your bicycle if the carrier has been replaced. Otherwise your bicycle will arrive on the current standard delivery day.",
            "You can count on the delivery day we first guaranteed for your bicycle if the dispatch warehouse is unchanged. Otherwise your bicycle will arrive on the current standard delivery day.",
            "You can count on the delivery day we first guaranteed for your bicycle if the dispatch warehouse has been replaced. Otherwise your bicycle will arrive on the current standard delivery day.",
        ),
        (
            "주문하신 자전거는 배송사가 그대로이면 처음 보장한 배송일에 받으실 수 있습니다. 그렇지 않으면 현재 표준 배송일에 도착합니다.",
            "주문하신 자전거는 배송사가 다른 곳으로 변경되었으면 처음 보장한 배송일에 받으실 수 있습니다. 그렇지 않으면 현재 표준 배송일에 도착합니다.",
            "주문하신 자전거는 출고 창고가 그대로이면 처음 보장한 배송일에 받으실 수 있습니다. 그렇지 않으면 현재 표준 배송일에 도착합니다.",
            "주문하신 자전거는 출고 창고가 다른 곳으로 변경되었으면 처음 보장한 배송일에 받으실 수 있습니다. 그렇지 않으면 현재 표준 배송일에 도착합니다.",
        ),
    ),
    (
        (
            "Please expect your order on the current standard delivery date if the carrier is different from the one originally assigned. Otherwise expect it on the delivery date we first promised.",
            "Please expect your order on the current standard delivery date if the carrier is the same as the one originally assigned. Otherwise expect it on the delivery date we first promised.",
            "Please expect your order on the current standard delivery date if the dispatch warehouse is different from the one originally assigned. Otherwise expect it on the delivery date we first promised.",
            "Please expect your order on the current standard delivery date if the dispatch warehouse is the same as the one originally assigned. Otherwise expect it on the delivery date we first promised.",
        ),
        (
            "고객님의 주문은 배송사가 처음 배정된 곳과 다르면 현재 표준 배송일에 받아보실 수 있습니다. 그 밖에는 처음 약속드린 배송일에 받아보실 수 있습니다.",
            "고객님의 주문은 배송사가 처음 배정된 곳과 같으면 현재 표준 배송일에 받아보실 수 있습니다. 그 밖에는 처음 약속드린 배송일에 받아보실 수 있습니다.",
            "고객님의 주문은 출고 창고가 처음 배정된 곳과 다르면 현재 표준 배송일에 받아보실 수 있습니다. 그 밖에는 처음 약속드린 배송일에 받아보실 수 있습니다.",
            "고객님의 주문은 출고 창고가 처음 배정된 곳과 같으면 현재 표준 배송일에 받아보실 수 있습니다. 그 밖에는 처음 약속드린 배송일에 받아보실 수 있습니다.",
        ),
    ),
    (
        (
            "When the carrier does not change between checkout and dispatch, we stand by the delivery date promised at checkout. In all other cases we deliver on the current standard date.",
            "When the carrier changes between checkout and dispatch, we stand by the delivery date promised at checkout. In all other cases we deliver on the current standard date.",
            "When the dispatch warehouse does not change between checkout and dispatch, we stand by the delivery date promised at checkout. In all other cases we deliver on the current standard date.",
            "When the dispatch warehouse changes between checkout and dispatch, we stand by the delivery date promised at checkout. In all other cases we deliver on the current standard date.",
        ),
        (
            "결제 후 출고할 때까지 배송사가 바뀌지 않으면 결제 당시 약속한 배송일을 지킵니다. 다른 경우에는 현재 표준 배송일에 배송해 드립니다.",
            "결제 후 출고할 때까지 배송사가 바뀌면 결제 당시 약속한 배송일을 지킵니다. 다른 경우에는 현재 표준 배송일에 배송해 드립니다.",
            "결제 후 출고할 때까지 출고 창고가 바뀌지 않으면 결제 당시 약속한 배송일을 지킵니다. 다른 경우에는 현재 표준 배송일에 배송해 드립니다.",
            "결제 후 출고할 때까지 출고 창고가 바뀌면 결제 당시 약속한 배송일을 지킵니다. 다른 경우에는 현재 표준 배송일에 배송해 드립니다.",
        ),
    ),
    (
        (
            "For your book order we apply the current standard delivery date when the carrier has changed since you ordered. If this condition does not hold, we honor the original promised delivery date.",
            "For your book order we apply the current standard delivery date when the carrier has stayed the same since you ordered. If this condition does not hold, we honor the original promised delivery date.",
            "For your book order we apply the current standard delivery date when the dispatch warehouse has changed since you ordered. If this condition does not hold, we honor the original promised delivery date.",
            "For your book order we apply the current standard delivery date when the dispatch warehouse has stayed the same since you ordered. If this condition does not hold, we honor the original promised delivery date.",
        ),
        (
            "주문하신 책은 배송사가 주문 후 바뀌었을 때 현재 표준 배송일을 적용합니다. 이 조건에 해당하지 않으면 처음 약속한 배송일을 지킵니다.",
            "주문하신 책은 배송사가 주문 후 바뀌지 않았을 때 현재 표준 배송일을 적용합니다. 이 조건에 해당하지 않으면 처음 약속한 배송일을 지킵니다.",
            "주문하신 책은 출고 창고가 주문 후 바뀌었을 때 현재 표준 배송일을 적용합니다. 이 조건에 해당하지 않으면 처음 약속한 배송일을 지킵니다.",
            "주문하신 책은 출고 창고가 주문 후 바뀌지 않았을 때 현재 표준 배송일을 적용합니다. 이 조건에 해당하지 않으면 처음 약속한 배송일을 지킵니다.",
        ),
    ),
    (
        (
            "The delivery commitment on your receipt is valid if the carrier is the one selected at checkout. Otherwise your order follows the current standard delivery date.",
            "The delivery commitment on your receipt is valid if the carrier is no longer the one selected at checkout. Otherwise your order follows the current standard delivery date.",
            "The delivery commitment on your receipt is valid if the dispatch warehouse is the one selected at checkout. Otherwise your order follows the current standard delivery date.",
            "The delivery commitment on your receipt is valid if the dispatch warehouse is no longer the one selected at checkout. Otherwise your order follows the current standard delivery date.",
        ),
        (
            "영수증에 처음 약속드린 배송일은 배송사가 결제 당시 지정된 곳과 일치하면 유효합니다. 그렇지 않은 경우에는 현재 표준 배송일에 맞춰 배송합니다.",
            "영수증에 처음 약속드린 배송일은 배송사가 결제 당시 지정된 곳과 일치하지 않으면 유효합니다. 그렇지 않은 경우에는 현재 표준 배송일에 맞춰 배송합니다.",
            "영수증에 처음 약속드린 배송일은 출고 창고가 결제 당시 지정된 곳과 일치하면 유효합니다. 그렇지 않은 경우에는 현재 표준 배송일에 맞춰 배송합니다.",
            "영수증에 처음 약속드린 배송일은 출고 창고가 결제 당시 지정된 곳과 일치하지 않으면 유효합니다. 그렇지 않은 경우에는 현재 표준 배송일에 맞춰 배송합니다.",
        ),
    ),
    (
        (
            "If the carrier is no longer the one originally assigned, your replacement parts will arrive on the current standard delivery date. If not, we will deliver them on the date originally promised.",
            "If the carrier is still the one originally assigned, your replacement parts will arrive on the current standard delivery date. If not, we will deliver them on the date originally promised.",
            "If the dispatch warehouse is no longer the one originally assigned, your replacement parts will arrive on the current standard delivery date. If not, we will deliver them on the date originally promised.",
            "If the dispatch warehouse is still the one originally assigned, your replacement parts will arrive on the current standard delivery date. If not, we will deliver them on the date originally promised.",
        ),
        (
            "배송사가 다른 곳으로 재배정되었다면 주문하신 교체 부품은 현재 표준 배송일에 도착합니다. 그렇지 않다면 처음 약속한 배송일에 도착합니다.",
            "배송사가 변경 없이 유지되었다면 주문하신 교체 부품은 현재 표준 배송일에 도착합니다. 그렇지 않다면 처음 약속한 배송일에 도착합니다.",
            "출고 창고가 다른 곳으로 재배정되었다면 주문하신 교체 부품은 현재 표준 배송일에 도착합니다. 그렇지 않다면 처음 약속한 배송일에 도착합니다.",
            "출고 창고가 변경 없이 유지되었다면 주문하신 교체 부품은 현재 표준 배송일에 도착합니다. 그렇지 않다면 처음 약속한 배송일에 도착합니다.",
        ),
    ),
    (
        (
            "We keep the original delivery date promised for your gift when the carrier remains as listed on the original order. If the condition is not met, the current standard delivery date applies.",
            "We keep the original delivery date promised for your gift when the carrier differs from the one listed on the original order. If the condition is not met, the current standard delivery date applies.",
            "We keep the original delivery date promised for your gift when the dispatch warehouse remains as listed on the original order. If the condition is not met, the current standard delivery date applies.",
            "We keep the original delivery date promised for your gift when the dispatch warehouse differs from the one listed on the original order. If the condition is not met, the current standard delivery date applies.",
        ),
        (
            "선물 주문은 배송사가 최초 주문서의 내용과 같을 경우 처음 약속한 배송일을 유지합니다. 해당 조건이 충족되지 않으면 현재 표준 배송일을 적용합니다.",
            "선물 주문은 배송사가 최초 주문서의 내용과 다를 경우 처음 약속한 배송일을 유지합니다. 해당 조건이 충족되지 않으면 현재 표준 배송일을 적용합니다.",
            "선물 주문은 출고 창고가 최초 주문서의 내용과 같을 경우 처음 약속한 배송일을 유지합니다. 해당 조건이 충족되지 않으면 현재 표준 배송일을 적용합니다.",
            "선물 주문은 출고 창고가 최초 주문서의 내용과 다를 경우 처음 약속한 배송일을 유지합니다. 해당 조건이 충족되지 않으면 현재 표준 배송일을 적용합니다.",
        ),
    ),
    (
        (
            "For this shipment the current standard delivery day applies whenever the carrier is not the same as on your order confirmation. In any other situation we keep our original promise about the delivery day.",
            "For this shipment the current standard delivery day applies whenever the carrier is the same as on your order confirmation. In any other situation we keep our original promise about the delivery day.",
            "For this shipment the current standard delivery day applies whenever the dispatch warehouse is not the same as on your order confirmation. In any other situation we keep our original promise about the delivery day.",
            "For this shipment the current standard delivery day applies whenever the dispatch warehouse is the same as on your order confirmation. In any other situation we keep our original promise about the delivery day.",
        ),
        (
            "이번 배송 건은 배송사가 주문 확인서에 명시된 곳과 다를 때 현재 표준 배송일에 맞춰 처리합니다. 이외에는 고객님께 처음 약속한 배송일을 그대로 지킵니다.",
            "이번 배송 건은 배송사가 주문 확인서에 명시된 곳과 같을 때 현재 표준 배송일에 맞춰 처리합니다. 이외에는 고객님께 처음 약속한 배송일을 그대로 지킵니다.",
            "이번 배송 건은 출고 창고가 주문 확인서에 명시된 곳과 다를 때 현재 표준 배송일에 맞춰 처리합니다. 이외에는 고객님께 처음 약속한 배송일을 그대로 지킵니다.",
            "이번 배송 건은 출고 창고가 주문 확인서에 명시된 곳과 같을 때 현재 표준 배송일에 맞춰 처리합니다. 이외에는 고객님께 처음 약속한 배송일을 그대로 지킵니다.",
        ),
    ),
)
