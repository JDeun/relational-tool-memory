"""R7566. Unseen alias pairs and bilingual questions about everyday situations."""

ALIASES = (
    ("Jupo", "Hagi"),
    ("Jigo", "Veju"),
    ("Wogi", "Duki"),
    ("Zoka", "Hopo"),
    ("Buto", "Piba"),
    ("Yari", "Wetu"),
    ("Kebo", "Viti"),
    ("Roga", "Jame"),
    ("Jena", "Guzo"),
    ("Vodu", "Dovu"),
    ("Foti", "Zipa"),
    ("Weha", "Codu"),
    ("Yako", "Zivo"),
    ("Kegu", "Huza"),
    ("Vosi", "Revu"),
    ("Nofa", "Godi"),
    ("Weda", "Sibe"),
    ("Cufa", "Tifo"),
    ("Duku", "Fola"),
    ("Gevo", "Buka"),
    ("Zihi", "Jita"),
    ("Gihi", "Nusa"),
    ("Vopi", "Havo"),
    ("Zego", "Pote"),
    ("Jaho", "Wejo"),
    ("Gaso", "Fuko"),
    ("Wuba", "Hevu"),
    ("Nuja", "Yaka"),
    ("Vafo", "Zato"),
    ("Boga", "Cudi"),
    ("Tife", "Paja"),
    ("Kiji", "Weja"),
)

TEMPLATES = (
    (
        'The aquarium posts the feeding times for the otters under "{use}" and for the seals under "{drop}" each morning. When can we watch the otters eat?',
        '수족관은 매일 아침 수달에게 먹이를 주는 시간을 "{use}" 칸에, 물범에게 먹이를 주는 시간을 "{drop}" 칸에 게시합니다. 수달이 먹이를 먹는 모습을 언제 볼 수 있나요?',
    ),
    (
        'I want a copy of the novel with a flexible cover. The bookstore lists the paperback ISBN under "{use}" and the hardcover ISBN under "{drop}" on the order page. Which ISBN should I give the bookseller?',
        '표지가 부드럽게 휘는 소설책을 사고 싶어요. 서점 주문 화면에서 소프트커버판의 ISBN은 "{use}" 항목에, 양장본의 ISBN은 "{drop}" 항목에 있습니다. 어떤 ISBN을 직원에게 알려 주면 될까요?',
    ),
    (
        'The tool rack has a drawer marked "{use}" for flathead screwdrivers and another marked "{drop}" for Phillips screwdrivers. Which drawer holds the tool for a screw with a single straight slot?',
        '공구함의 "{use}" 서랍에는 일자 드라이버가, "{drop}" 서랍에는 십자 드라이버가 들어 있습니다. 머리에 일자 홈이 파인 나사에 맞는 공구는 어느 서랍에 있나요?',
    ),
    (
        'How long until my laundry is dry? On the laundromat display, "{use}" shows the time left on my dryer and "{drop}" shows the time left on my washer.',
        '빨래가 다 마르려면 얼마나 더 기다려야 하나요? 빨래방 안내 화면에서 "{use}" 칸에는 제가 쓰는 건조기의 남은 시간이, "{drop}" 칸에는 세탁기의 남은 시간이 나옵니다.',
    ),
    (
        'My dance partner and I signed up for the tango. Which studio should we go to? The schedule for tonight lists the tango studio under "{use}" and the salsa studio under "{drop}" at the dance school.',
        '파트너와 탱고 강습을 신청했어요. 어느 연습실로 가면 될까요? 오늘 저녁 무용 학원에서는 "{use}" 쪽 연습실에서 탱고를, "{drop}" 쪽 연습실에서 살사를 가르칩니다.',
    ),
    (
        'On the roadworks notice, "{use}" gives the date the bridge reopens and "{drop}" gives the date it closes. Tell me the first day traffic can cross again.',
        '도로 공사 공지에 다리 통행을 재개하는 날은 "{use}" 항목에, 통행을 막기 시작하는 날은 "{drop}" 항목에 적혀 있습니다. 차가 다시 다닐 수 있는 첫날을 알려 주세요.',
    ),
    (
        'Which setting controls the gap between lines of a paragraph? The typesetter saved the line spacing in "{use}" and the letter spacing in "{drop}" for the article.',
        '한 문단 안에서 줄과 줄 사이의 간격을 정하는 값이 무엇인가요? 편집자가 이 기사의 줄 간격은 "{use}" 항목에, 글자 간격은 "{drop}" 항목에 저장했습니다.',
    ),
    (
        'At breakfast, machine "{use}" issues order numbers for mushroom omelets and machine "{drop}" issues them for cheese omelets. I ordered mushrooms. Which number is mine?',
        '아침 식당에서 버섯 오믈렛 대기 번호는 "{use}" 기기에서, 치즈 오믈렛 대기 번호는 "{drop}" 기기에서 발급합니다. 버섯 오믈렛을 주문한 제 번호를 골라 주세요.',
    ),
    (
        'The disk utility reports total capacity beside "{drop}" and space still available beside "{use}" for the drive. How much space is free for new files?',
        '디스크 관리 화면에서 "{drop}" 표시 옆은 드라이브 전체 용량이고 "{use}" 표시 옆은 남은 용량입니다. 새 파일을 저장할 수 있는 빈 공간은 얼마인가요?',
    ),
    (
        'I am skiing for the first time. Which lift serves the beginner slope? The resort map assigns "{drop}" to the lift for the expert slope and "{use}" to the lift for the beginner slope.',
        '처음 스키를 타러 왔어요. 초급 코스로 가는 리프트는 몇 번인가요? 스키장 안내도에는 상급 코스 리프트에 "{drop}" 쪽 번호가, 초급 코스 리프트에 "{use}" 쪽 번호가 붙어 있습니다.',
    ),
    (
        'The beekeeper put the weight of the wax in "{drop}" and the weight of the honey in "{use}" after the harvest. How much honey came from the hive?',
        '양봉 농가에서 수확을 마치고 밀랍의 무게는 "{drop}" 칸에, 꿀의 무게는 "{use}" 칸에 적었습니다. 벌통에서 얻은 꿀의 무게를 답해 주세요.',
    ),
    (
        'Which postal code belongs on the billing address? My account shows the delivery address under "{drop}" and the billing address under "{use}" with a postal code for each.',
        '청구지 주소에 쓸 우편번호는 무엇인가요? 제 계정에는 배송지가 "{drop}" 항목에, 청구지가 "{use}" 항목에 각각 우편번호와 함께 나옵니다.',
    ),
    (
        'Which end of the hall has the string instruments? On the map of the instrument fair, "{drop}" marks the end with brass instruments and "{use}" marks the end with strings.',
        '전시장 어느 쪽 끝에 현악기가 있나요? 악기 박람회 안내도에서 "{drop}" 표시가 있는 끝은 금관악기 구역이고 "{use}" 표시가 있는 끝은 현악기 구역입니다.',
    ),
    (
        'The watch shop lists battery replacement under "{drop}" and strap replacement under "{use}" on its price list. I only need a new strap. What will that cost?',
        '시계점 수리비 안내에서 배터리 교체 비용은 "{drop}" 항목에, 시곗줄 교체 비용은 "{use}" 항목에 적혀 있습니다. 시곗줄만 바꾸려면 얼마를 내야 할까요?',
    ),
    (
        'How many seats are still open on the tour? The guide records booked seats in "{drop}" and vacant seats in "{use}" after each reservation.',
        '관광 투어에 남은 자리가 몇 개인가요? 안내원은 예약을 받을 때마다 이미 찬 자리 수를 "{drop}" 칸에, 빈자리 수를 "{use}" 칸에 기록합니다.',
    ),
    (
        'On the woodworking plan, "{drop}" gives the diameter of each hole and "{use}" gives its depth in millimeters. Tell me how deep to drill each hole.',
        '목공 도면에서 "{drop}" 항목은 둥근 구멍의 지름을, "{use}" 항목은 깊이를 밀리미터로 나타냅니다. 구멍을 얼마나 깊이 뚫어야 하는지 알려 주세요.',
    ),
)
