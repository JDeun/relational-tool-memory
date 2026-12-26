"""Matched reference reports in the order of the planetarium questions."""

PAIRS = (
    (
        (
            "Your place on the lunar show waiting list has become a firm reservation.",
            "Your place on the lunar show waiting list has yet to become a firm reservation.",
        ),
        (
            "달 상영회 대기 신청이 확정 예약으로 전환됐습니다.",
            "달 상영회 대기 신청이 아직 확정 예약으로 전환되지 않았습니다.",
        ),
    ),
    (
        (
            "Your two seats are together in the same row with nothing between them.",
            "Your two seats are in the same row with a vacant seat between them.",
        ),
        (
            "예약하신 두 좌석은 같은 줄에 빈틈없이 붙어 있습니다.",
            "예약하신 두 좌석은 같은 줄에 빈자리 하나를 사이에 두고 있습니다.",
        ),
    ),
    (
        (
            "A ticket displayed on your phone is sufficient for dome entry.",
            "A ticket displayed on your phone is insufficient for dome entry.",
        ),
        (
            "돔 입구에서는 휴대전화로 표만 보여 줘도 입장을 허용합니다.",
            "돔 입구에서는 휴대전화로 표만 보여 주면 입장을 거부합니다.",
        ),
    ),
    (
        (
            "The comet show ticket covers a visit to the space gallery.",
            "The comet show ticket excludes a visit to the space gallery.",
        ),
        (
            "혜성 상영회 표의 관람 범위에 우주 전시실이 포함됩니다.",
            "혜성 상영회 표의 관람 범위에서 우주 전시실은 제외됩니다.",
        ),
    ),
    (
        (
            "The planetarium runs a shuttle from the station on Sundays.",
            "The planetarium does not run a shuttle from the station on Sundays.",
        ),
        (
            "천문관은 일요일에 기차역 출발 셔틀을 운행합니다.",
            "천문관은 일요일에 기차역 출발 셔틀을 운행하지 않습니다.",
        ),
    ),
    (
        (
            "Tonight's constellation show features live narration by a presenter.",
            "Tonight's constellation show features only recorded narration by a presenter.",
        ),
        (
            "오늘 저녁 별자리 상영회에서는 해설사가 현장에서 직접 해설합니다.",
            "오늘 저녁 별자리 상영회에서는 해설사가 녹음해 둔 해설만 들려줍니다.",
        ),
    ),
    (
        (
            "The planetarium confirmed your reservation by text alone.",
            "The planetarium confirmed your reservation by email alone.",
        ),
        (
            "천문관에서 예약 확인을 문자로만 보내 드렸습니다.",
            "천문관에서 예약 확인을 이메일로만 보내 드렸습니다.",
        ),
    ),
    (
        (
            "Binoculars are available for loan at the planetarium welcome desk.",
            "Binoculars are unavailable for loan at the planetarium welcome desk.",
        ),
        (
            "천문관 안내 데스크에서는 쌍안경 대여가 가능합니다.",
            "천문관 안내 데스크에서는 쌍안경 대여가 불가능합니다.",
        ),
    ),
    (
        (
            "Your Mars program booking moved from Monday to Friday.",
            "Your Mars program booking moved from Monday to Tuesday.",
        ),
        (
            "화성 프로그램 예약을 월요일에서 금요일로 옮겼습니다.",
            "화성 프로그램 예약을 월요일에서 화요일로 옮겼습니다.",
        ),
    ),
    (
        (
            "Your guided tour meets at the fountain in the lobby.",
            "Your guided tour meets at the fountain in the outdoor courtyard.",
        ),
        (
            "이번 해설 투어는 로비에 있는 분수대에서 모입니다.",
            "이번 해설 투어는 야외 안뜰에 있는 분수대에서 모입니다.",
        ),
    ),
    (
        (
            "Workshop participants may take their completed star wheels home.",
            "Workshop participants must leave their completed star wheels behind.",
        ),
        (
            "수업 참가자는 완성한 별자리판을 집에 가져가도 됩니다.",
            "수업 참가자는 완성한 별자리판을 수업 장소에 두고 가야 합니다.",
        ),
    ),
    (
        (
            "The only audience question period comes after the eclipse film.",
            "The only audience question period comes before the eclipse film.",
        ),
        (
            "관객 질문 시간은 일식 영화 상영 후에만 있습니다.",
            "관객 질문 시간은 일식 영화 상영 전에만 있습니다.",
        ),
    ),
    (
        (
            "The planetarium accepts phone bookings from school groups.",
            "The planetarium does not accept phone bookings from school groups.",
        ),
        (
            "천문관은 학교 단체의 전화 예약을 받습니다.",
            "천문관은 학교 단체의 전화 예약을 받지 않습니다.",
        ),
    ),
    (
        (
            "The planetarium offers reminder calls only on the day before a visit.",
            "The planetarium offers reminder calls only on the day of a visit.",
        ),
        (
            "천문관에서는 방문 전날에만 예약 알림 전화를 드립니다.",
            "천문관에서는 방문 당일에만 예약 알림 전화를 드립니다.",
        ),
    ),
    (
        (
            "Visitors can recline the backrests of the seats in the dome.",
            "Visitors cannot recline the backrests of the seats in the dome.",
        ),
        (
            "관람객은 돔 좌석의 등받이를 뒤로 젖힐 수 있습니다.",
            "관람객은 돔 좌석의 등받이를 뒤로 젖힐 수 없습니다.",
        ),
    ),
    (
        (
            "The lost property desk has already given your scarf back to you.",
            "The lost property desk has yet to give your scarf back to you.",
        ),
        (
            "분실물 센터에서 고객님께 목도리를 이미 돌려드렸습니다.",
            "분실물 센터에서 고객님께 목도리를 아직 돌려드리지 않았습니다.",
        ),
    ),
)
