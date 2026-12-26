"""Eight fictional service observations in English and Korean.

Each language has two questions and four reports ordered YY, YN, NY, NN.
"""

ROWS = (
    (
        (
            "Is the gym membership billed monthly?",
            "Does the gym send receipts by email?",
            "The gym bills monthly and sends receipts by email.",
            "The gym bills monthly and sends receipts by text message.",
            "The gym bills annually and sends receipts by email.",
            "The gym bills annually and sends receipts by text message.",
        ),
        (
            "헬스장 이용료가 매달 청구되나요?",
            "헬스장에서 영수증을 이메일로 보내나요?",
            "헬스장 이용료는 매달 청구되고 영수증은 이메일로 발송됩니다.",
            "헬스장 이용료는 매달 청구되고 영수증은 문자로 발송됩니다.",
            "헬스장 이용료는 매년 청구되고 영수증은 이메일로 발송됩니다.",
            "헬스장 이용료는 매년 청구되고 영수증은 문자로 발송됩니다.",
        ),
    ),
    (
        (
            "Is the selected tram ticket for a child?",
            "Is the selected ticket a day pass?",
            "The selected tram ticket is a day pass for a child.",
            "The selected tram ticket covers a single ride for a child.",
            "The selected tram ticket is a day pass for an adult.",
            "The selected tram ticket covers a single ride for an adult.",
        ),
        (
            "선택한 트램 승차권이 어린이용인가요?",
            "선택한 승차권이 1일권인가요?",
            "트램 발권기에 어린이 요금으로 1일권이 선택돼 있습니다.",
            "트램 발권기에 어린이 요금으로 1회권이 선택돼 있습니다.",
            "트램 발권기에 성인 요금으로 1일권이 선택돼 있습니다.",
            "트램 발권기에 성인 요금으로 1회권이 선택돼 있습니다.",
        ),
    ),
    (
        (
            "Does Lab A have more morning slots available than Lab B?",
            "Does Lab B have more afternoon slots available than Lab A?",
            "Lab A has 5 morning and 2 afternoon slots free. Lab B has 3 morning and 4 afternoon slots free.",
            "Lab A has 5 morning and 4 afternoon slots free. Lab B has 3 morning and 2 afternoon slots free.",
            "Lab A has 3 morning and 2 afternoon slots free. Lab B has 5 morning and 4 afternoon slots free.",
            "Lab A has 3 morning and 4 afternoon slots free. Lab B has 5 morning and 2 afternoon slots free.",
        ),
        (
            "오전에 예약 가능한 시간대가 B실험실보다 A실험실에 더 많나요?",
            "오후에 예약 가능한 시간대가 A실험실보다 B실험실에 더 많나요?",
            "예약 가능한 시간대는 A실험실이 오전 5개, 오후 2개이고 B실험실이 오전 3개, 오후 4개입니다.",
            "예약 가능한 시간대는 A실험실이 오전 5개, 오후 4개이고 B실험실이 오전 3개, 오후 2개입니다.",
            "예약 가능한 시간대는 A실험실이 오전 3개, 오후 2개이고 B실험실이 오전 5개, 오후 4개입니다.",
            "예약 가능한 시간대는 A실험실이 오전 3개, 오후 4개이고 B실험실이 오전 5개, 오후 2개입니다.",
        ),
    ),
    (
        (
            "Did Pine Hotel receive fewer new bookings than Lake Hotel?",
            "Did Pine Hotel record more cancellations than Lake Hotel?",
            "Lake Hotel logged 25 new bookings and 2 cancellations. Pine Hotel logged 18 new bookings and 6 cancellations.",
            "Lake Hotel logged 25 new bookings and 6 cancellations. Pine Hotel logged 18 new bookings and 2 cancellations.",
            "Lake Hotel logged 18 new bookings and 2 cancellations. Pine Hotel logged 25 new bookings and 6 cancellations.",
            "Lake Hotel logged 18 new bookings and 6 cancellations. Pine Hotel logged 25 new bookings and 2 cancellations.",
        ),
        (
            "파인 호텔의 신규 예약 건수가 레이크 호텔보다 적었나요?",
            "파인 호텔의 예약 취소 건수가 레이크 호텔보다 많았나요?",
            "레이크 호텔은 신규 예약 25건, 취소 2건을 기록했고 파인 호텔은 신규 예약 18건, 취소 6건을 기록했습니다.",
            "레이크 호텔은 신규 예약 25건, 취소 6건을 기록했고 파인 호텔은 신규 예약 18건, 취소 2건을 기록했습니다.",
            "레이크 호텔은 신규 예약 18건, 취소 2건을 기록했고 파인 호텔은 신규 예약 25건, 취소 6건을 기록했습니다.",
            "레이크 호텔은 신규 예약 18건, 취소 6건을 기록했고 파인 호텔은 신규 예약 25건, 취소 2건을 기록했습니다.",
        ),
    ),
    (
        (
            "Is the e-reader font size at least 16 points?",
            "Does the screen lock after less than 10 minutes of inactivity?",
            "The font size is 16 points. The screen locks after 5 idle minutes.",
            "The font size is 16 points. The screen locks after 10 idle minutes.",
            "The font size is 14 points. The screen locks after 5 idle minutes.",
            "The font size is 14 points. The screen locks after 10 idle minutes.",
        ),
        (
            "전자책 단말기의 글자 크기가 16포인트 이상인가요?",
            "화면이 자동으로 잠길 때까지의 대기 시간이 10분 미만인가요?",
            "글자 크기는 16포인트입니다. 5분간 조작이 없으면 화면이 잠깁니다.",
            "글자 크기는 16포인트입니다. 10분간 조작이 없으면 화면이 잠깁니다.",
            "글자 크기는 14포인트입니다. 5분간 조작이 없으면 화면이 잠깁니다.",
            "글자 크기는 14포인트입니다. 10분간 조작이 없으면 화면이 잠깁니다.",
        ),
    ),
    (
        (
            "Did rainfall exceed 20 mm?",
            "Was visibility at least 5 km?",
            "The weather station recorded visibility of 5 km and rainfall of 24 mm.",
            "The weather station recorded visibility of 3 km and rainfall of 24 mm.",
            "The weather station recorded visibility of 5 km and rainfall of 20 mm.",
            "The weather station recorded visibility of 3 km and rainfall of 20 mm.",
        ),
        (
            "강수량이 20mm를 넘었나요?",
            "가시거리가 5km 이상이었나요?",
            "기상 관측소에서 측정한 가시거리는 5km, 강수량은 24mm였습니다.",
            "기상 관측소에서 측정한 가시거리는 3km, 강수량은 24mm였습니다.",
            "기상 관측소에서 측정한 가시거리는 5km, 강수량은 20mm였습니다.",
            "기상 관측소에서 측정한 가시거리는 3km, 강수량은 20mm였습니다.",
        ),
    ),
    (
        (
            "Does the ray feeding start before the diver talk?",
            "Does the sea lion show start after the diver talk?",
            "The aquarium schedule starts with ray feeding, followed by the diver talk and then the sea lion show.",
            "The aquarium schedule starts with ray feeding, followed by the sea lion show and then the diver talk.",
            "The aquarium schedule starts with the diver talk, followed by ray feeding and then the sea lion show.",
            "The aquarium schedule starts with the sea lion show, followed by the diver talk and then ray feeding.",
        ),
        (
            "가오리 먹이 주기가 다이버 강연보다 먼저 시작하나요?",
            "바다사자 공연이 다이버 강연보다 늦게 시작하나요?",
            "수족관 행사는 가오리 먹이 주기, 다이버 강연, 바다사자 공연 순으로 진행됩니다.",
            "수족관 행사는 가오리 먹이 주기, 바다사자 공연, 다이버 강연 순으로 진행됩니다.",
            "수족관 행사는 다이버 강연, 가오리 먹이 주기, 바다사자 공연 순으로 진행됩니다.",
            "수족관 행사는 바다사자 공연, 다이버 강연, 가오리 먹이 주기 순으로 진행됩니다.",
        ),
    ),
    (
        (
            "If I press 2, will the hotline connect me to returns?",
            "If I press 5, will the hotline connect me to repairs?",
            "Press 5 for repairs and 2 for returns.",
            "Press 5 for delivery inquiries and 2 for returns.",
            "Press 5 for repairs and 2 for billing inquiries.",
            "Press 5 for delivery inquiries and 2 for billing inquiries.",
        ),
        (
            "고객센터에서 2번을 누르면 반품 담당자에게 연결되나요?",
            "고객센터에서 5번을 누르면 수리 담당자에게 연결되나요?",
            "5번을 누르면 수리 담당자에게, 2번을 누르면 반품 담당자에게 연결됩니다.",
            "5번을 누르면 배송 문의 담당자에게, 2번을 누르면 반품 담당자에게 연결됩니다.",
            "5번을 누르면 수리 담당자에게, 2번을 누르면 요금 문의 담당자에게 연결됩니다.",
            "5번을 누르면 배송 문의 담당자에게, 2번을 누르면 요금 문의 담당자에게 연결됩니다.",
        ),
    ),
)
