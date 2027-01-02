"""Synthetic training observations. Each language has two questions and
four reports ordered by the answers YY, YN, NY, NN.
"""

ROWS = (
    (
        (
            "Is the humidifier producing warm mist?",
            "Is the mist output controlled automatically?",
            "The mist is warm and output control is automatic.",
            "The mist is warm and output control is manual.",
            "The mist is cool and output control is automatic.",
            "The mist is cool and output control is manual.",
        ),
        (
            "가습기에서 따뜻한 미스트가 나오나요?",
            "분무량이 자동으로 조절되나요?",
            "따뜻한 미스트가 나오고 분무량은 자동으로 조절됩니다.",
            "따뜻한 미스트가 나오고 분무량은 사용자가 직접 조절합니다.",
            "차가운 미스트가 나오고 분무량은 자동으로 조절됩니다.",
            "차가운 미스트가 나오고 분무량은 사용자가 직접 조절합니다.",
        ),
    ),
    (
        (
            "Does the sorter send parcels marked with a triangle to the loading dock?",
            "Does it send parcels marked with a circle to the warehouse?",
            "Parcels with circles go to the warehouse and those with triangles to the loading dock.",
            "Parcels with circles go to the returns desk and those with triangles to the loading dock.",
            "Parcels with circles go to the warehouse and those with triangles to inspection.",
            "Parcels with circles go to the returns desk and those with triangles to inspection.",
        ),
        (
            "분류기가 삼각형 표시가 있는 소포를 상차장으로 보내나요?",
            "동그라미 표시가 있는 소포는 창고로 보내나요?",
            "동그라미가 있는 소포는 창고로, 삼각형이 있는 소포는 상차장으로 보냅니다.",
            "동그라미가 있는 소포는 반품 창구로, 삼각형이 있는 소포는 상차장으로 보냅니다.",
            "동그라미가 있는 소포는 창고로, 삼각형이 있는 소포는 검사장으로 보냅니다.",
            "동그라미가 있는 소포는 반품 창구로, 삼각형이 있는 소포는 검사장으로 보냅니다.",
        ),
    ),
    (
        (
            "Is battery A at a higher charge percentage than B?",
            "Is battery C at a lower charge percentage than B?",
            "The monitor shows A at 75%, B at 55% and C at 45%.",
            "The monitor shows A at 75%, B at 55% and C at 65%.",
            "The monitor shows A at 30%, B at 55% and C at 45%.",
            "The monitor shows A at 30%, B at 55% and C at 65%.",
        ),
        (
            "배터리 A의 잔량 비율이 B보다 높나요?",
            "배터리 C의 잔량 비율이 B보다 낮나요?",
            "화면에 표시된 배터리 잔량은 A가 75%, B가 55%, C가 45%입니다.",
            "화면에 표시된 배터리 잔량은 A가 75%, B가 55%, C가 65%입니다.",
            "화면에 표시된 배터리 잔량은 A가 30%, B가 55%, C가 45%입니다.",
            "화면에 표시된 배터리 잔량은 A가 30%, B가 55%, C가 65%입니다.",
        ),
    ),
    (
        (
            "Are more people waiting for the east elevator than the west elevator?",
            "Are more people waiting for the west elevator than the central elevator?",
            "The display shows 2 waiting at the center, 5 in the west and 7 in the east.",
            "The display shows 8 waiting at the center, 5 in the west and 7 in the east.",
            "The display shows 2 waiting at the center, 5 in the west and 3 in the east.",
            "The display shows 8 waiting at the center, 5 in the west and 3 in the east.",
        ),
        (
            "동쪽 엘리베이터 대기 인원이 서쪽보다 많나요?",
            "서쪽 엘리베이터 대기 인원이 중앙보다 많나요?",
            "전광판에 표시된 대기 인원은 중앙 2명, 서쪽 5명, 동쪽 7명입니다.",
            "전광판에 표시된 대기 인원은 중앙 8명, 서쪽 5명, 동쪽 7명입니다.",
            "전광판에 표시된 대기 인원은 중앙 2명, 서쪽 5명, 동쪽 3명입니다.",
            "전광판에 표시된 대기 인원은 중앙 8명, 서쪽 5명, 동쪽 3명입니다.",
        ),
    ),
    (
        (
            "Is the oven set below 200°C?",
            "Is the baking time longer than half an hour?",
            "The oven is set to bake bread at 180°C for 40 minutes.",
            "The oven is set to bake bread at 180°C for 20 minutes.",
            "The oven is set to bake bread at 220°C for 40 minutes.",
            "The oven is set to bake bread at 220°C for 20 minutes.",
        ),
        (
            "오븐의 설정 온도가 200°C보다 낮나요?",
            "빵을 굽는 시간이 30분을 넘나요?",
            "오븐은 180°C에서 40분간 빵을 굽도록 설정돼 있습니다.",
            "오븐은 180°C에서 20분간 빵을 굽도록 설정돼 있습니다.",
            "오븐은 220°C에서 40분간 빵을 굽도록 설정돼 있습니다.",
            "오븐은 220°C에서 20분간 빵을 굽도록 설정돼 있습니다.",
        ),
    ),
    (
        (
            "Is the garage height limit at least 200 cm?",
            "Are at least six parking spaces available?",
            "The garage sign shows 8 free spaces and a height limit of 220 cm.",
            "The garage sign shows 4 free spaces and a height limit of 220 cm.",
            "The garage sign shows 8 free spaces and a height limit of 190 cm.",
            "The garage sign shows 4 free spaces and a height limit of 190 cm.",
        ),
        (
            "주차장의 제한 높이가 200cm 이상인가요?",
            "빈 주차 공간이 여섯 자리 이상인가요?",
            "주차장 안내판에 빈자리 8개, 제한 높이 220cm로 표시됩니다.",
            "주차장 안내판에 빈자리 4개, 제한 높이 220cm로 표시됩니다.",
            "주차장 안내판에 빈자리 8개, 제한 높이 190cm로 표시됩니다.",
            "주차장 안내판에 빈자리 4개, 제한 높이 190cm로 표시됩니다.",
        ),
    ),
    (
        (
            "Does the build run tests before packaging?",
            "Does signing happen after packaging?",
            "The build log lists testing, packaging and signing in that order.",
            "The build log lists testing, signing and packaging in that order.",
            "The build log lists packaging, testing and signing in that order.",
            "The build log lists signing, packaging and testing in that order.",
        ),
        (
            "빌드 과정에서 패키징 전에 테스트를 실행하나요?",
            "서명은 패키징 후에 진행하나요?",
            "빌드 기록에는 테스트, 패키징, 서명 순으로 나옵니다.",
            "빌드 기록에는 테스트, 서명, 패키징 순으로 나옵니다.",
            "빌드 기록에는 패키징, 테스트, 서명 순으로 나옵니다.",
            "빌드 기록에는 서명, 패키징, 테스트 순으로 나옵니다.",
        ),
    ),
    (
        (
            "Does the washer use cold water on the quick cycle?",
            "Does it spin at high speed on the towel cycle?",
            "The towel cycle uses a fast spin. The quick cycle uses cold water.",
            "The towel cycle uses a slow spin. The quick cycle uses cold water.",
            "The towel cycle uses a fast spin. The quick cycle uses warm water.",
            "The towel cycle uses a slow spin. The quick cycle uses warm water.",
        ),
        (
            "세탁기에서 쾌속 코스를 선택하면 찬물로 세탁하나요?",
            "수건 코스를 선택하면 고속으로 탈수하나요?",
            "수건 코스에서는 고속으로 탈수하고 쾌속 코스에서는 찬물로 세탁합니다.",
            "수건 코스에서는 저속으로 탈수하고 쾌속 코스에서는 찬물로 세탁합니다.",
            "수건 코스에서는 고속으로 탈수하고 쾌속 코스에서는 따뜻한 물로 세탁합니다.",
            "수건 코스에서는 저속으로 탈수하고 쾌속 코스에서는 따뜻한 물로 세탁합니다.",
        ),
    ),
)
