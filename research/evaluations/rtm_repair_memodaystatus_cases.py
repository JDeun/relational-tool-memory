"""Held-out order policies in customer-service and contract language.

Within each language, the promised date is honored for an unchanged carrier,
a changed carrier, an unchanged dispatch warehouse, or a changed dispatch warehouse.
"""

TEST = (
    # Customer service notices.
    (
        (
            "If your carrier stays the same, we’ll keep the delivery date we originally promised. Otherwise, we’ll use our current standard delivery date.",
            "If your carrier changes, we’ll keep the delivery date we originally promised. Otherwise, we’ll use our current standard delivery date.",
            "If your dispatch warehouse stays the same, we’ll keep the delivery date we originally promised. Otherwise, we’ll use our current standard delivery date.",
            "If your dispatch warehouse changes, we’ll keep the delivery date we originally promised. Otherwise, we’ll use our current standard delivery date.",
        ),
        (
            "주문하신 상품의 운송사가 그대로면 처음 약속드린 배송일을 지켜 드려요. 그 외에는 현재 표준 배송일에 맞춰 배송해 드려요.",
            "주문하신 상품의 운송사가 바뀌면 처음 약속드린 배송일을 지켜 드려요. 그 외에는 현재 표준 배송일에 맞춰 배송해 드려요.",
            "주문하신 상품의 출고 창고가 그대로면 처음 약속드린 배송일을 지켜 드려요. 그 외에는 현재 표준 배송일에 맞춰 배송해 드려요.",
            "주문하신 상품의 출고 창고가 바뀌면 처음 약속드린 배송일을 지켜 드려요. 그 외에는 현재 표준 배송일에 맞춰 배송해 드려요.",
        ),
    ),
    (
        (
            "We’ll use the current standard delivery date if your carrier changes. If there’s no change, we’ll keep the delivery date we promised you.",
            "We’ll use the current standard delivery date if your carrier remains the same. If there’s a change, we’ll keep the delivery date we promised you.",
            "We’ll use the current standard delivery date if your dispatch warehouse changes. If there’s no change, we’ll keep the delivery date we promised you.",
            "We’ll use the current standard delivery date if your dispatch warehouse remains the same. If there’s a change, we’ll keep the delivery date we promised you.",
        ),
        (
            "운송사가 변경되면 현재 표준 배송일을 적용합니다. 변경이 없으면 처음에 약속드린 배송일이 그대로 유효합니다.",
            "운송사가 유지되면 현재 표준 배송일을 적용합니다. 변경이 있으면 처음에 약속드린 배송일이 그대로 유효합니다.",
            "출고 창고가 변경되면 현재 표준 배송일을 적용합니다. 변경이 없으면 처음에 약속드린 배송일이 그대로 유효합니다.",
            "출고 창고가 유지되면 현재 표준 배송일을 적용합니다. 변경이 있으면 처음에 약속드린 배송일이 그대로 유효합니다.",
        ),
    ),
    (
        (
            "You can count on your original promised delivery date as long as we keep the same carrier. In all other cases, the current standard delivery date applies.",
            "You can count on your original promised delivery date as long as we switch to a different carrier. In all other cases, the current standard delivery date applies.",
            "You can count on your original promised delivery date as long as we keep the same dispatch warehouse. In all other cases, the current standard delivery date applies.",
            "You can count on your original promised delivery date as long as we switch to a different dispatch warehouse. In all other cases, the current standard delivery date applies.",
        ),
        (
            "저희가 같은 운송사를 계속 이용하면 처음 약속드린 날에 받아 보실 수 있어요. 그렇지 않으면 지금 적용되는 표준 배송일에 맞춰 드립니다.",
            "저희가 다른 운송사로 변경하면 처음 약속드린 날에 받아 보실 수 있어요. 그렇지 않으면 지금 적용되는 표준 배송일에 맞춰 드립니다.",
            "저희가 같은 출고 창고를 계속 이용하면 처음 약속드린 날에 받아 보실 수 있어요. 그렇지 않으면 지금 적용되는 표준 배송일에 맞춰 드립니다.",
            "저희가 다른 출고 창고로 변경하면 처음 약속드린 날에 받아 보실 수 있어요. 그렇지 않으면 지금 적용되는 표준 배송일에 맞춰 드립니다.",
        ),
    ),
    (
        (
            "Our current standard delivery date normally applies to your order. We make an exception when the carrier hasn’t changed and honor the delivery date we originally promised instead.",
            "Our current standard delivery date normally applies to your order. We make an exception when the carrier has changed and honor the delivery date we originally promised instead.",
            "Our current standard delivery date normally applies to your order. We make an exception when the dispatch warehouse hasn’t changed and honor the delivery date we originally promised instead.",
            "Our current standard delivery date normally applies to your order. We make an exception when the dispatch warehouse has changed and honor the delivery date we originally promised instead.",
        ),
        (
            "이 주문에는 보통 현행 표준 배송일이 적용돼요. 다만 운송사가 바뀌지 않은 경우에는 예외로 처음 약속드린 배송일을 지켜 드립니다.",
            "이 주문에는 보통 현행 표준 배송일이 적용돼요. 다만 운송사가 바뀐 경우에는 예외로 처음 약속드린 배송일을 지켜 드립니다.",
            "이 주문에는 보통 현행 표준 배송일이 적용돼요. 다만 출고 창고가 바뀌지 않은 경우에는 예외로 처음 약속드린 배송일을 지켜 드립니다.",
            "이 주문에는 보통 현행 표준 배송일이 적용돼요. 다만 출고 창고가 바뀐 경우에는 예외로 처음 약속드린 배송일을 지켜 드립니다.",
        ),
    ),
    (
        (
            "For your order, staying with the original carrier means keeping the promised delivery date. A different carrier means we’ll use the current standard delivery date.",
            "For your order, moving to a different carrier means keeping the promised delivery date. The original carrier means we’ll use the current standard delivery date.",
            "For your order, staying with the original dispatch warehouse means keeping the promised delivery date. A different dispatch warehouse means we’ll use the current standard delivery date.",
            "For your order, moving to a different dispatch warehouse means keeping the promised delivery date. The original dispatch warehouse means we’ll use the current standard delivery date.",
        ),
        (
            "이번 주문은 원래 운송사를 이용할 때 약속드린 배송일을 유지해요. 다른 운송사를 이용할 때는 현재 표준 배송일을 적용해요.",
            "이번 주문은 다른 운송사를 이용할 때 약속드린 배송일을 유지해요. 원래 운송사를 이용할 때는 현재 표준 배송일을 적용해요.",
            "이번 주문은 원래 출고 창고를 이용할 때 약속드린 배송일을 유지해요. 다른 출고 창고를 이용할 때는 현재 표준 배송일을 적용해요.",
            "이번 주문은 다른 출고 창고를 이용할 때 약속드린 배송일을 유지해요. 원래 출고 창고를 이용할 때는 현재 표준 배송일을 적용해요.",
        ),
    ),
    (
        (
            "The current standard delivery date replaces our original promise if we change the carrier for your order. Otherwise, we’ll deliver on the date we originally promised.",
            "The current standard delivery date replaces our original promise if we retain the carrier for your order. Otherwise, we’ll deliver on the date we originally promised.",
            "The current standard delivery date replaces our original promise if we change the dispatch warehouse for your order. Otherwise, we’ll deliver on the date we originally promised.",
            "The current standard delivery date replaces our original promise if we retain the dispatch warehouse for your order. Otherwise, we’ll deliver on the date we originally promised.",
        ),
        (
            "이번 주문의 운송사를 바꿀 때만 당초 약속 대신 현재 표준 배송일을 적용합니다. 그 밖의 경우에는 처음에 약속한 날에 배송해 드립니다.",
            "이번 주문의 운송사를 그대로 유지할 때만 당초 약속 대신 현재 표준 배송일을 적용합니다. 그 밖의 경우에는 처음에 약속한 날에 배송해 드립니다.",
            "이번 주문의 출고 창고를 바꿀 때만 당초 약속 대신 현재 표준 배송일을 적용합니다. 그 밖의 경우에는 처음에 약속한 날에 배송해 드립니다.",
            "이번 주문의 출고 창고를 그대로 유지할 때만 당초 약속 대신 현재 표준 배송일을 적용합니다. 그 밖의 경우에는 처음에 약속한 날에 배송해 드립니다.",
        ),
    ),
    (
        (
            "Here’s how we handle your delivery. We stick to the date we promised you if the carrier matches the original assignment. If it differs, we go by the current standard delivery date.",
            "Here’s how we handle your delivery. We stick to the date we promised you if the carrier differs from the original assignment. If it matches, we go by the current standard delivery date.",
            "Here’s how we handle your delivery. We stick to the date we promised you if the dispatch warehouse matches the original assignment. If it differs, we go by the current standard delivery date.",
            "Here’s how we handle your delivery. We stick to the date we promised you if the dispatch warehouse differs from the original assignment. If it matches, we go by the current standard delivery date.",
        ),
        (
            "배송일을 정하는 방법을 안내해 드려요. 운송사가 처음 배정된 곳과 같으면 약속드린 배송일을 그대로 지켜요. 다르면 지금의 표준 배송일을 따라요.",
            "배송일을 정하는 방법을 안내해 드려요. 운송사가 처음 배정된 곳과 다르면 약속드린 배송일을 그대로 지켜요. 같으면 지금의 표준 배송일을 따라요.",
            "배송일을 정하는 방법을 안내해 드려요. 출고 창고가 처음 배정된 곳과 같으면 약속드린 배송일을 그대로 지켜요. 다르면 지금의 표준 배송일을 따라요.",
            "배송일을 정하는 방법을 안내해 드려요. 출고 창고가 처음 배정된 곳과 다르면 약속드린 배송일을 그대로 지켜요. 같으면 지금의 표준 배송일을 따라요.",
        ),
    ),
    (
        (
            "Please plan on the current standard delivery date whenever the carrier is replaced. Otherwise, you can expect your order on the date we originally promised.",
            "Please plan on the current standard delivery date whenever the carrier is left unchanged. Otherwise, you can expect your order on the date we originally promised.",
            "Please plan on the current standard delivery date whenever the dispatch warehouse is replaced. Otherwise, you can expect your order on the date we originally promised.",
            "Please plan on the current standard delivery date whenever the dispatch warehouse is left unchanged. Otherwise, you can expect your order on the date we originally promised.",
        ),
        (
            "운송사가 다른 곳으로 교체되면 현재 표준 배송일에 맞춰 상품을 받아 보실 수 있습니다. 그 외에는 처음에 약속드린 날에 배송됩니다.",
            "운송사가 그대로 유지되면 현재 표준 배송일에 맞춰 상품을 받아 보실 수 있습니다. 그 외에는 처음에 약속드린 날에 배송됩니다.",
            "출고 창고가 다른 곳으로 교체되면 현재 표준 배송일에 맞춰 상품을 받아 보실 수 있습니다. 그 외에는 처음에 약속드린 날에 배송됩니다.",
            "출고 창고가 그대로 유지되면 현재 표준 배송일에 맞춰 상품을 받아 보실 수 있습니다. 그 외에는 처음에 약속드린 날에 배송됩니다.",
        ),
    ),
    (
        (
            "We won’t change the delivery date we originally promised if there’s no change to the carrier. Otherwise, we’ll apply our current standard delivery date.",
            "We won’t change the delivery date we originally promised if there’s a change to the carrier. Otherwise, we’ll apply our current standard delivery date.",
            "We won’t change the delivery date we originally promised if there’s no change to the dispatch warehouse. Otherwise, we’ll apply our current standard delivery date.",
            "We won’t change the delivery date we originally promised if there’s a change to the dispatch warehouse. Otherwise, we’ll apply our current standard delivery date.",
        ),
        (
            "운송사에 변경이 없을 때는 처음 약속한 배송일을 바꾸지 않아요. 그 외에는 현재 표준 배송일을 적용해요.",
            "운송사에 변경이 있을 때는 처음 약속한 배송일을 바꾸지 않아요. 그 외에는 현재 표준 배송일을 적용해요.",
            "출고 창고에 변경이 없을 때는 처음 약속한 배송일을 바꾸지 않아요. 그 외에는 현재 표준 배송일을 적용해요.",
            "출고 창고에 변경이 있을 때는 처음 약속한 배송일을 바꾸지 않아요. 그 외에는 현재 표준 배송일을 적용해요.",
        ),
    ),
    (
        (
            "For deliveries like yours, we use the current standard delivery date when the carrier isn’t the same as before. If that condition doesn’t hold, we keep the date promised at checkout.",
            "For deliveries like yours, we use the current standard delivery date when the carrier is the same as before. If that condition doesn’t hold, we keep the date promised at checkout.",
            "For deliveries like yours, we use the current standard delivery date when the dispatch warehouse isn’t the same as before. If that condition doesn’t hold, we keep the date promised at checkout.",
            "For deliveries like yours, we use the current standard delivery date when the dispatch warehouse is the same as before. If that condition doesn’t hold, we keep the date promised at checkout.",
        ),
        (
            "이번과 같은 주문은 운송사가 이전과 같지 않을 때 현재 표준 배송일을 따릅니다. 이 조건에 해당하지 않으면 결제 시 약속드린 배송일을 유지합니다.",
            "이번과 같은 주문은 운송사가 이전과 같을 때 현재 표준 배송일을 따릅니다. 이 조건에 해당하지 않으면 결제 시 약속드린 배송일을 유지합니다.",
            "이번과 같은 주문은 출고 창고가 이전과 같지 않을 때 현재 표준 배송일을 따릅니다. 이 조건에 해당하지 않으면 결제 시 약속드린 배송일을 유지합니다.",
            "이번과 같은 주문은 출고 창고가 이전과 같을 때 현재 표준 배송일을 따릅니다. 이 조건에 해당하지 않으면 결제 시 약속드린 배송일을 유지합니다.",
        ),
    ),
    (
        (
            "The delivery date we promised you takes priority if we’re still using the original carrier. Outside that situation, the current standard delivery date takes priority.",
            "The delivery date we promised you takes priority if we’re now using a different carrier. Outside that situation, the current standard delivery date takes priority.",
            "The delivery date we promised you takes priority if we’re still using the original dispatch warehouse. Outside that situation, the current standard delivery date takes priority.",
            "The delivery date we promised you takes priority if we’re now using a different dispatch warehouse. Outside that situation, the current standard delivery date takes priority.",
        ),
        (
            "저희가 처음 정한 운송사를 이용하는 경우에는 원래 약속드린 배송일이 우선이에요. 그 외에는 현재 표준 배송일이 우선입니다.",
            "저희가 새로 바뀐 운송사를 이용하는 경우에는 원래 약속드린 배송일이 우선이에요. 그 외에는 현재 표준 배송일이 우선입니다.",
            "저희가 처음 정한 출고 창고를 이용하는 경우에는 원래 약속드린 배송일이 우선이에요. 그 외에는 현재 표준 배송일이 우선입니다.",
            "저희가 새로 바뀐 출고 창고를 이용하는 경우에는 원래 약속드린 배송일이 우선이에요. 그 외에는 현재 표준 배송일이 우선입니다.",
        ),
    ),
    (
        (
            "When the carrier changes, we use our current standard delivery date for your order. When it doesn’t change, we honor the delivery date we promised at the time of purchase.",
            "When the carrier doesn’t change, we use our current standard delivery date for your order. When it changes, we honor the delivery date we promised at the time of purchase.",
            "When the dispatch warehouse changes, we use our current standard delivery date for your order. When it doesn’t change, we honor the delivery date we promised at the time of purchase.",
            "When the dispatch warehouse doesn’t change, we use our current standard delivery date for your order. When it changes, we honor the delivery date we promised at the time of purchase.",
        ),
        (
            "운송사가 바뀌면 지금의 표준 배송일에 맞춰 주문하신 상품을 배송해 드립니다. 운송사가 바뀌지 않으면 구매하실 때 약속드린 배송일을 지켜 드립니다.",
            "운송사가 바뀌지 않으면 지금의 표준 배송일에 맞춰 주문하신 상품을 배송해 드립니다. 운송사가 바뀌면 구매하실 때 약속드린 배송일을 지켜 드립니다.",
            "출고 창고가 바뀌면 지금의 표준 배송일에 맞춰 주문하신 상품을 배송해 드립니다. 출고 창고가 바뀌지 않으면 구매하실 때 약속드린 배송일을 지켜 드립니다.",
            "출고 창고가 바뀌지 않으면 지금의 표준 배송일에 맞춰 주문하신 상품을 배송해 드립니다. 출고 창고가 바뀌면 구매하실 때 약속드린 배송일을 지켜 드립니다.",
        ),
    ),
    (
        (
            "We’ll honor the delivery date we originally promised unless the following exception applies. If your carrier changes, the current standard delivery date applies instead.",
            "We’ll honor the delivery date we originally promised unless the following exception applies. If your carrier stays the same, the current standard delivery date applies instead.",
            "We’ll honor the delivery date we originally promised unless the following exception applies. If your dispatch warehouse changes, the current standard delivery date applies instead.",
            "We’ll honor the delivery date we originally promised unless the following exception applies. If your dispatch warehouse stays the same, the current standard delivery date applies instead.",
        ),
        (
            "처음 약속드린 배송일을 지켜 드리는 것이 원칙입니다. 다만 운송사가 달라질 때는 현재 표준 배송일로 변경해 드립니다.",
            "처음 약속드린 배송일을 지켜 드리는 것이 원칙입니다. 다만 운송사가 그대로일 때는 현재 표준 배송일로 변경해 드립니다.",
            "처음 약속드린 배송일을 지켜 드리는 것이 원칙입니다. 다만 출고 창고가 달라질 때는 현재 표준 배송일로 변경해 드립니다.",
            "처음 약속드린 배송일을 지켜 드리는 것이 원칙입니다. 다만 출고 창고가 그대로일 때는 현재 표준 배송일로 변경해 드립니다.",
        ),
    ),
    (
        (
            "We apply the current standard delivery date to orders where the carrier has been changed. For all other orders, the promised delivery date stays as agreed.",
            "We apply the current standard delivery date to orders where the carrier has been kept in place. For all other orders, the promised delivery date stays as agreed.",
            "We apply the current standard delivery date to orders where the dispatch warehouse has been changed. For all other orders, the promised delivery date stays as agreed.",
            "We apply the current standard delivery date to orders where the dispatch warehouse has been kept in place. For all other orders, the promised delivery date stays as agreed.",
        ),
        (
            "운송사가 변경된 주문에는 현재 표준 배송일을 적용합니다. 나머지 주문은 처음에 약속한 배송일대로 진행해 드립니다.",
            "운송사가 유지된 주문에는 현재 표준 배송일을 적용합니다. 나머지 주문은 처음에 약속한 배송일대로 진행해 드립니다.",
            "출고 창고가 변경된 주문에는 현재 표준 배송일을 적용합니다. 나머지 주문은 처음에 약속한 배송일대로 진행해 드립니다.",
            "출고 창고가 유지된 주문에는 현재 표준 배송일을 적용합니다. 나머지 주문은 처음에 약속한 배송일대로 진행해 드립니다.",
        ),
    ),
    (
        (
            "To set your delivery date, we check the carrier on the order. If it still matches the original booking, we keep the delivery date we promised you. If not, we use the current standard delivery date.",
            "To set your delivery date, we check the carrier on the order. If it no longer matches the original booking, we keep the delivery date we promised you. If not, we use the current standard delivery date.",
            "To set your delivery date, we check the dispatch warehouse on the order. If it still matches the original booking, we keep the delivery date we promised you. If not, we use the current standard delivery date.",
            "To set your delivery date, we check the dispatch warehouse on the order. If it no longer matches the original booking, we keep the delivery date we promised you. If not, we use the current standard delivery date.",
        ),
        (
            "배송일을 정할 때 주문에 등록된 운송사를 확인해요. 처음 예약한 곳과 여전히 같다면 약속드린 날에 배송해 드려요. 그렇지 않다면 현재 표준 배송일을 적용해요.",
            "배송일을 정할 때 주문에 등록된 운송사를 확인해요. 처음 예약한 곳과 이제 다르다면 약속드린 날에 배송해 드려요. 그렇지 않다면 현재 표준 배송일을 적용해요.",
            "배송일을 정할 때 주문에 등록된 출고 창고를 확인해요. 처음 예약한 곳과 여전히 같다면 약속드린 날에 배송해 드려요. 그렇지 않다면 현재 표준 배송일을 적용해요.",
            "배송일을 정할 때 주문에 등록된 출고 창고를 확인해요. 처음 예약한 곳과 이제 다르다면 약속드린 날에 배송해 드려요. 그렇지 않다면 현재 표준 배송일을 적용해요.",
        ),
    ),
    (
        (
            "Our team will use the current standard delivery date for your order if the carrier is different from the original choice. Otherwise we’ll deliver on the date originally promised.",
            "Our team will use the current standard delivery date for your order if the carrier is identical to the original choice. Otherwise we’ll deliver on the date originally promised.",
            "Our team will use the current standard delivery date for your order if the dispatch warehouse is different from the original choice. Otherwise we’ll deliver on the date originally promised.",
            "Our team will use the current standard delivery date for your order if the dispatch warehouse is identical to the original choice. Otherwise we’ll deliver on the date originally promised.",
        ),
        (
            "현재 운송사가 주문 당시 지정한 곳과 다르면 저희는 현재 표준 배송일을 적용해 드립니다. 그렇지 않은 경우에는 처음 약속드린 배송일을 지킵니다.",
            "현재 운송사가 주문 당시 지정한 곳과 같으면 저희는 현재 표준 배송일을 적용해 드립니다. 그렇지 않은 경우에는 처음 약속드린 배송일을 지킵니다.",
            "현재 출고 창고가 주문 당시 지정한 곳과 다르면 저희는 현재 표준 배송일을 적용해 드립니다. 그렇지 않은 경우에는 처음 약속드린 배송일을 지킵니다.",
            "현재 출고 창고가 주문 당시 지정한 곳과 같으면 저희는 현재 표준 배송일을 적용해 드립니다. 그렇지 않은 경우에는 처음 약속드린 배송일을 지킵니다.",
        ),
    ),
    # Contract terms.
    (
        (
            "The delivery date originally promised to the customer shall remain binding if the carrier remains unchanged. In all other circumstances the current standard delivery date shall govern.",
            "The delivery date originally promised to the customer shall remain binding if the carrier changes. In all other circumstances the current standard delivery date shall govern.",
            "The delivery date originally promised to the customer shall remain binding if the dispatch warehouse remains unchanged. In all other circumstances the current standard delivery date shall govern.",
            "The delivery date originally promised to the customer shall remain binding if the dispatch warehouse changes. In all other circumstances the current standard delivery date shall govern.",
        ),
        (
            "운송사가 변경되지 않으면 고객에게 최초로 약정한 배송일의 효력이 유지된다. 그 밖의 경우에는 현행 표준 배송일에 따른다.",
            "운송사가 변경되면 고객에게 최초로 약정한 배송일의 효력이 유지된다. 그 밖의 경우에는 현행 표준 배송일에 따른다.",
            "출고 창고가 변경되지 않으면 고객에게 최초로 약정한 배송일의 효력이 유지된다. 그 밖의 경우에는 현행 표준 배송일에 따른다.",
            "출고 창고가 변경되면 고객에게 최초로 약정한 배송일의 효력이 유지된다. 그 밖의 경우에는 현행 표준 배송일에 따른다.",
        ),
    ),
    (
        (
            "Where the carrier differs from that designated upon acceptance of the order, the current standard delivery date shall apply. In all other cases, the delivery date promised on acceptance shall apply.",
            "Where the carrier is the same as that designated upon acceptance of the order, the current standard delivery date shall apply. In all other cases, the delivery date promised on acceptance shall apply.",
            "Where the dispatch warehouse differs from that designated upon acceptance of the order, the current standard delivery date shall apply. In all other cases, the delivery date promised on acceptance shall apply.",
            "Where the dispatch warehouse is the same as that designated upon acceptance of the order, the current standard delivery date shall apply. In all other cases, the delivery date promised on acceptance shall apply.",
        ),
        (
            "주문 승낙 시 지정한 운송사와 실제 이용하는 운송사가 다른 경우 현행 표준 배송일을 적용한다. 이에 해당하지 않는 경우에는 승낙 시 약정한 배송일을 적용한다.",
            "주문 승낙 시 지정한 운송사와 실제 이용하는 운송사가 같은 경우 현행 표준 배송일을 적용한다. 이에 해당하지 않는 경우에는 승낙 시 약정한 배송일을 적용한다.",
            "주문 승낙 시 지정한 출고 창고와 실제 이용하는 출고 창고가 다른 경우 현행 표준 배송일을 적용한다. 이에 해당하지 않는 경우에는 승낙 시 약정한 배송일을 적용한다.",
            "주문 승낙 시 지정한 출고 창고와 실제 이용하는 출고 창고가 같은 경우 현행 표준 배송일을 적용한다. 이에 해당하지 않는 경우에는 승낙 시 약정한 배송일을 적용한다.",
        ),
    ),
    (
        (
            "Retention of the originally promised delivery date is conditional upon continued use of the original carrier. If that condition is not met, the current standard delivery date shall supersede the original date.",
            "Retention of the originally promised delivery date is conditional upon a switch to a different carrier. If that condition is not met, the current standard delivery date shall supersede the original date.",
            "Retention of the originally promised delivery date is conditional upon continued use of the original dispatch warehouse. If that condition is not met, the current standard delivery date shall supersede the original date.",
            "Retention of the originally promised delivery date is conditional upon a switch to a different dispatch warehouse. If that condition is not met, the current standard delivery date shall supersede the original date.",
        ),
        (
            "최초 약정 배송일의 유지 조건은 기존 운송사의 이용으로 한다. 해당 조건을 충족하지 못하면 현행 표준 배송일이 원래 날짜를 대체한다.",
            "최초 약정 배송일의 유지 조건은 변경된 운송사의 이용으로 한다. 해당 조건을 충족하지 못하면 현행 표준 배송일이 원래 날짜를 대체한다.",
            "최초 약정 배송일의 유지 조건은 기존 출고 창고의 이용으로 한다. 해당 조건을 충족하지 못하면 현행 표준 배송일이 원래 날짜를 대체한다.",
            "최초 약정 배송일의 유지 조건은 변경된 출고 창고의 이용으로 한다. 해당 조건을 충족하지 못하면 현행 표준 배송일이 원래 날짜를 대체한다.",
        ),
    ),
    (
        (
            "The current standard delivery date governs except where the carrier remains as initially assigned. In that event the original promised delivery date governs.",
            "The current standard delivery date governs except where the carrier is replaced. In that event the original promised delivery date governs.",
            "The current standard delivery date governs except where the dispatch warehouse remains as initially assigned. In that event the original promised delivery date governs.",
            "The current standard delivery date governs except where the dispatch warehouse is replaced. In that event the original promised delivery date governs.",
        ),
        (
            "현행 표준 배송일을 적용하되, 운송사가 최초 배정 당시와 동일한 경우는 제외한다. 예외에 해당하는 경우에는 최초 약정 배송일을 적용한다.",
            "현행 표준 배송일을 적용하되, 운송사가 최초 배정 당시와 다른 경우는 제외한다. 예외에 해당하는 경우에는 최초 약정 배송일을 적용한다.",
            "현행 표준 배송일을 적용하되, 출고 창고가 최초 배정 당시와 동일한 경우는 제외한다. 예외에 해당하는 경우에는 최초 약정 배송일을 적용한다.",
            "현행 표준 배송일을 적용하되, 출고 창고가 최초 배정 당시와 다른 경우는 제외한다. 예외에 해당하는 경우에는 최초 약정 배송일을 적용한다.",
        ),
    ),
    (
        (
            "For purposes of this order, the delivery date promised at formation of the contract is enforceable when no substitution is made for the original carrier. Otherwise delivery is due on the current standard delivery date.",
            "For purposes of this order, the delivery date promised at formation of the contract is enforceable when a substitution is made for the original carrier. Otherwise delivery is due on the current standard delivery date.",
            "For purposes of this order, the delivery date promised at formation of the contract is enforceable when no substitution is made for the original dispatch warehouse. Otherwise delivery is due on the current standard delivery date.",
            "For purposes of this order, the delivery date promised at formation of the contract is enforceable when a substitution is made for the original dispatch warehouse. Otherwise delivery is due on the current standard delivery date.",
        ),
        (
            "본 주문에서 계약 체결 시 약정한 배송일은 당초 운송사가 교체되지 않은 때에 구속력을 갖는다. 그 외의 경우 배송 기한은 현행 표준 배송일로 한다.",
            "본 주문에서 계약 체결 시 약정한 배송일은 당초 운송사가 교체된 때에 구속력을 갖는다. 그 외의 경우 배송 기한은 현행 표준 배송일로 한다.",
            "본 주문에서 계약 체결 시 약정한 배송일은 당초 출고 창고가 교체되지 않은 때에 구속력을 갖는다. 그 외의 경우 배송 기한은 현행 표준 배송일로 한다.",
            "본 주문에서 계약 체결 시 약정한 배송일은 당초 출고 창고가 교체된 때에 구속력을 갖는다. 그 외의 경우 배송 기한은 현행 표준 배송일로 한다.",
        ),
    ),
    (
        (
            "A change of carrier triggers application of the current standard delivery date. Otherwise, the parties shall adhere to the delivery date originally promised.",
            "Retention of the original carrier triggers application of the current standard delivery date. Otherwise, the parties shall adhere to the delivery date originally promised.",
            "A change of dispatch warehouse triggers application of the current standard delivery date. Otherwise, the parties shall adhere to the delivery date originally promised.",
            "Retention of the original dispatch warehouse triggers application of the current standard delivery date. Otherwise, the parties shall adhere to the delivery date originally promised.",
        ),
        (
            "운송사를 변경할 경우 현행 표준 배송일이 적용된다. 그 밖의 경우 당사자는 원래 약정한 배송일을 준수하여야 한다.",
            "운송사를 유지할 경우 현행 표준 배송일이 적용된다. 그 밖의 경우 당사자는 원래 약정한 배송일을 준수하여야 한다.",
            "출고 창고를 변경할 경우 현행 표준 배송일이 적용된다. 그 밖의 경우 당사자는 원래 약정한 배송일을 준수하여야 한다.",
            "출고 창고를 유지할 경우 현행 표준 배송일이 적용된다. 그 밖의 경우 당사자는 원래 약정한 배송일을 준수하여야 한다.",
        ),
    ),
    (
        (
            "For orders with an unchanged carrier, the seller shall deliver on the originally promised date. For orders with a changed carrier, the seller shall deliver on the current standard delivery date.",
            "For orders with a changed carrier, the seller shall deliver on the originally promised date. For orders with an unchanged carrier, the seller shall deliver on the current standard delivery date.",
            "For orders with an unchanged dispatch warehouse, the seller shall deliver on the originally promised date. For orders with a changed dispatch warehouse, the seller shall deliver on the current standard delivery date.",
            "For orders with a changed dispatch warehouse, the seller shall deliver on the originally promised date. For orders with an unchanged dispatch warehouse, the seller shall deliver on the current standard delivery date.",
        ),
        (
            "운송사가 유지되는 주문의 경우 판매자는 최초 약정일에 배송하여야 한다. 운송사가 변경되는 주문의 경우 판매자는 현행 표준 배송일에 배송하여야 한다.",
            "운송사가 변경되는 주문의 경우 판매자는 최초 약정일에 배송하여야 한다. 운송사가 유지되는 주문의 경우 판매자는 현행 표준 배송일에 배송하여야 한다.",
            "출고 창고가 유지되는 주문의 경우 판매자는 최초 약정일에 배송하여야 한다. 출고 창고가 변경되는 주문의 경우 판매자는 현행 표준 배송일에 배송하여야 한다.",
            "출고 창고가 변경되는 주문의 경우 판매자는 최초 약정일에 배송하여야 한다. 출고 창고가 유지되는 주문의 경우 판매자는 현행 표준 배송일에 배송하여야 한다.",
        ),
    ),
    (
        (
            "The current standard delivery date takes precedence if the carrier in use is not the carrier specified in the original order. In all remaining cases, the prior delivery promise shall be honored.",
            "The current standard delivery date takes precedence if the carrier in use is the carrier specified in the original order. In all remaining cases, the prior delivery promise shall be honored.",
            "The current standard delivery date takes precedence if the dispatch warehouse in use is not the dispatch warehouse specified in the original order. In all remaining cases, the prior delivery promise shall be honored.",
            "The current standard delivery date takes precedence if the dispatch warehouse in use is the dispatch warehouse specified in the original order. In all remaining cases, the prior delivery promise shall be honored.",
        ),
        (
            "이용 중인 운송사가 최초 주문서에 기재된 운송사와 일치하지 않으면 현행 표준 배송일이 우선한다. 이외의 경우에는 기존에 약정한 배송일을 지켜야 한다.",
            "이용 중인 운송사가 최초 주문서에 기재된 운송사와 일치하면 현행 표준 배송일이 우선한다. 이외의 경우에는 기존에 약정한 배송일을 지켜야 한다.",
            "이용 중인 출고 창고가 최초 주문서에 기재된 출고 창고와 일치하지 않으면 현행 표준 배송일이 우선한다. 이외의 경우에는 기존에 약정한 배송일을 지켜야 한다.",
            "이용 중인 출고 창고가 최초 주문서에 기재된 출고 창고와 일치하면 현행 표준 배송일이 우선한다. 이외의 경우에는 기존에 약정한 배송일을 지켜야 한다.",
        ),
    ),
    (
        (
            "Under the delivery terms, the original promised date applies if the carrier is retained. The current standard delivery date applies in all other cases.",
            "Under the delivery terms, the original promised date applies if the carrier is changed. The current standard delivery date applies in all other cases.",
            "Under the delivery terms, the original promised date applies if the dispatch warehouse is retained. The current standard delivery date applies in all other cases.",
            "Under the delivery terms, the original promised date applies if the dispatch warehouse is changed. The current standard delivery date applies in all other cases.",
        ),
        (
            "배송 조건에 따라 운송사를 그대로 이용하는 경우에 한하여 최초 약정 배송일을 적용한다. 이외 모든 경우에는 현행 표준 배송일을 적용한다.",
            "배송 조건에 따라 운송사를 다른 곳으로 변경하는 경우에 한하여 최초 약정 배송일을 적용한다. 이외 모든 경우에는 현행 표준 배송일을 적용한다.",
            "배송 조건에 따라 출고 창고를 그대로 이용하는 경우에 한하여 최초 약정 배송일을 적용한다. 이외 모든 경우에는 현행 표준 배송일을 적용한다.",
            "배송 조건에 따라 출고 창고를 다른 곳으로 변경하는 경우에 한하여 최초 약정 배송일을 적용한다. 이외 모든 경우에는 현행 표준 배송일을 적용한다.",
        ),
    ),
    (
        (
            "For any order on which the carrier has changed since confirmation, delivery shall be made on the current standard delivery date. The original promised delivery date applies to all other orders.",
            "For any order on which the carrier has not changed since confirmation, delivery shall be made on the current standard delivery date. The original promised delivery date applies to all other orders.",
            "For any order on which the dispatch warehouse has changed since confirmation, delivery shall be made on the current standard delivery date. The original promised delivery date applies to all other orders.",
            "For any order on which the dispatch warehouse has not changed since confirmation, delivery shall be made on the current standard delivery date. The original promised delivery date applies to all other orders.",
        ),
        (
            "주문 확정 이후 운송사가 변경된 주문은 현행 표준 배송일에 배송한다. 그 외의 주문에는 최초 약정 배송일을 적용한다.",
            "주문 확정 이후 운송사가 변경되지 않은 주문은 현행 표준 배송일에 배송한다. 그 외의 주문에는 최초 약정 배송일을 적용한다.",
            "주문 확정 이후 출고 창고가 변경된 주문은 현행 표준 배송일에 배송한다. 그 외의 주문에는 최초 약정 배송일을 적용한다.",
            "주문 확정 이후 출고 창고가 변경되지 않은 주문은 현행 표준 배송일에 배송한다. 그 외의 주문에는 최초 약정 배송일을 적용한다.",
        ),
    ),
    (
        (
            "The seller must honor the promised delivery date when the final carrier assignment agrees with the initial assignment. Otherwise, the seller must use the current standard delivery date.",
            "The seller must honor the promised delivery date when the final carrier assignment departs from the initial assignment. Otherwise, the seller must use the current standard delivery date.",
            "The seller must honor the promised delivery date when the final dispatch warehouse assignment agrees with the initial assignment. Otherwise, the seller must use the current standard delivery date.",
            "The seller must honor the promised delivery date when the final dispatch warehouse assignment departs from the initial assignment. Otherwise, the seller must use the current standard delivery date.",
        ),
        (
            "운송사의 최종 배정이 최초 배정과 일치할 때에는 판매자가 원래 약속한 배송일을 준수하여야 한다. 그렇지 않으면 판매자가 현행 표준 배송일을 적용하여야 한다.",
            "운송사의 최종 배정이 최초 배정과 다를 때에는 판매자가 원래 약속한 배송일을 준수하여야 한다. 그렇지 않으면 판매자가 현행 표준 배송일을 적용하여야 한다.",
            "출고 창고의 최종 배정이 최초 배정과 일치할 때에는 판매자가 원래 약속한 배송일을 준수하여야 한다. 그렇지 않으면 판매자가 현행 표준 배송일을 적용하여야 한다.",
            "출고 창고의 최종 배정이 최초 배정과 다를 때에는 판매자가 원래 약속한 배송일을 준수하여야 한다. 그렇지 않으면 판매자가 현행 표준 배송일을 적용하여야 한다.",
        ),
    ),
    (
        (
            "The applicable date shall be the current standard delivery date if the carrier differs from the selection recorded in the original order. Absent that condition, the applicable date shall be the delivery date promised when the order was placed.",
            "The applicable date shall be the current standard delivery date if the carrier matches the selection recorded in the original order. Absent that condition, the applicable date shall be the delivery date promised when the order was placed.",
            "The applicable date shall be the current standard delivery date if the dispatch warehouse differs from the selection recorded in the original order. Absent that condition, the applicable date shall be the delivery date promised when the order was placed.",
            "The applicable date shall be the current standard delivery date if the dispatch warehouse matches the selection recorded in the original order. Absent that condition, the applicable date shall be the delivery date promised when the order was placed.",
        ),
        (
            "배송에 이용하는 운송사가 주문서에 명시된 곳과 다른 경우에는 현행 표준 배송일을 적용일로 한다. 해당 조건이 성립하지 않으면 주문 시 약정한 배송일을 적용일로 한다.",
            "배송에 이용하는 운송사가 주문서에 명시된 곳과 같은 경우에는 현행 표준 배송일을 적용일로 한다. 해당 조건이 성립하지 않으면 주문 시 약정한 배송일을 적용일로 한다.",
            "배송에 이용하는 출고 창고가 주문서에 명시된 곳과 다른 경우에는 현행 표준 배송일을 적용일로 한다. 해당 조건이 성립하지 않으면 주문 시 약정한 배송일을 적용일로 한다.",
            "배송에 이용하는 출고 창고가 주문서에 명시된 곳과 같은 경우에는 현행 표준 배송일을 적용일로 한다. 해당 조건이 성립하지 않으면 주문 시 약정한 배송일을 적용일로 한다.",
        ),
    ),
    (
        (
            "Retaining the originally selected carrier requires the parties to honor the delivery date initially promised. In the absence of that condition, the current standard delivery date controls.",
            "Changing the originally selected carrier requires the parties to honor the delivery date initially promised. In the absence of that condition, the current standard delivery date controls.",
            "Retaining the originally selected dispatch warehouse requires the parties to honor the delivery date initially promised. In the absence of that condition, the current standard delivery date controls.",
            "Changing the originally selected dispatch warehouse requires the parties to honor the delivery date initially promised. In the absence of that condition, the current standard delivery date controls.",
        ),
        (
            "당초 정한 운송사를 계속 이용하는 경우 당사자는 최초로 약정한 배송일을 유지하여야 한다. 해당 조건이 충족되지 않으면 현행 표준 배송일을 따른다.",
            "당초 정한 운송사를 다른 곳으로 변경하는 경우 당사자는 최초로 약정한 배송일을 유지하여야 한다. 해당 조건이 충족되지 않으면 현행 표준 배송일을 따른다.",
            "당초 정한 출고 창고를 계속 이용하는 경우 당사자는 최초로 약정한 배송일을 유지하여야 한다. 해당 조건이 충족되지 않으면 현행 표준 배송일을 따른다.",
            "당초 정한 출고 창고를 다른 곳으로 변경하는 경우 당사자는 최초로 약정한 배송일을 유지하여야 한다. 해당 조건이 충족되지 않으면 현행 표준 배송일을 따른다.",
        ),
    ),
    (
        (
            "The delivery obligation falls due on the current standard delivery date in cases involving replacement of the original carrier. The delivery date previously promised remains in force in all other cases.",
            "The delivery obligation falls due on the current standard delivery date in cases involving continued use of the original carrier. The delivery date previously promised remains in force in all other cases.",
            "The delivery obligation falls due on the current standard delivery date in cases involving replacement of the original dispatch warehouse. The delivery date previously promised remains in force in all other cases.",
            "The delivery obligation falls due on the current standard delivery date in cases involving continued use of the original dispatch warehouse. The delivery date previously promised remains in force in all other cases.",
        ),
        (
            "기존 운송사를 교체하는 경우 배송 의무의 이행일은 현행 표준 배송일로 한다. 나머지 경우에는 종전에 약정한 배송일의 효력이 유지된다.",
            "기존 운송사를 계속 이용하는 경우 배송 의무의 이행일은 현행 표준 배송일로 한다. 나머지 경우에는 종전에 약정한 배송일의 효력이 유지된다.",
            "기존 출고 창고를 교체하는 경우 배송 의무의 이행일은 현행 표준 배송일로 한다. 나머지 경우에는 종전에 약정한 배송일의 효력이 유지된다.",
            "기존 출고 창고를 계속 이용하는 경우 배송 의무의 이행일은 현행 표준 배송일로 한다. 나머지 경우에는 종전에 약정한 배송일의 효력이 유지된다.",
        ),
    ),
    (
        (
            "Subject to this clause, delivery shall take place on the date initially promised if the carrier has not been replaced. Otherwise delivery shall take place on the current standard delivery date.",
            "Subject to this clause, delivery shall take place on the date initially promised if the carrier has been replaced. Otherwise delivery shall take place on the current standard delivery date.",
            "Subject to this clause, delivery shall take place on the date initially promised if the dispatch warehouse has not been replaced. Otherwise delivery shall take place on the current standard delivery date.",
            "Subject to this clause, delivery shall take place on the date initially promised if the dispatch warehouse has been replaced. Otherwise delivery shall take place on the current standard delivery date.",
        ),
        (
            "본 조항에 의거하여 운송사가 교체되지 않았으면 최초 약정 배송일에 배송한다. 그 외에는 현행 표준 배송일에 배송한다.",
            "본 조항에 의거하여 운송사가 교체되었으면 최초 약정 배송일에 배송한다. 그 외에는 현행 표준 배송일에 배송한다.",
            "본 조항에 의거하여 출고 창고가 교체되지 않았으면 최초 약정 배송일에 배송한다. 그 외에는 현행 표준 배송일에 배송한다.",
            "본 조항에 의거하여 출고 창고가 교체되었으면 최초 약정 배송일에 배송한다. 그 외에는 현행 표준 배송일에 배송한다.",
        ),
    ),
    (
        (
            "The current standard delivery date shall supersede the agreed delivery date when the originally designated carrier is replaced. In every other case the originally promised delivery date shall stand.",
            "The current standard delivery date shall supersede the agreed delivery date when the originally designated carrier is retained. In every other case the originally promised delivery date shall stand.",
            "The current standard delivery date shall supersede the agreed delivery date when the originally designated dispatch warehouse is replaced. In every other case the originally promised delivery date shall stand.",
            "The current standard delivery date shall supersede the agreed delivery date when the originally designated dispatch warehouse is retained. In every other case the originally promised delivery date shall stand.",
        ),
        (
            "최초 지정한 운송사가 교체될 때에만 현행 표준 배송일이 약정일을 대체한다. 그 이외에는 최초 약정 배송일을 유지한다.",
            "최초 지정한 운송사가 유지될 때에만 현행 표준 배송일이 약정일을 대체한다. 그 이외에는 최초 약정 배송일을 유지한다.",
            "최초 지정한 출고 창고가 교체될 때에만 현행 표준 배송일이 약정일을 대체한다. 그 이외에는 최초 약정 배송일을 유지한다.",
            "최초 지정한 출고 창고가 유지될 때에만 현행 표준 배송일이 약정일을 대체한다. 그 이외에는 최초 약정 배송일을 유지한다.",
        ),
    ),
)
