"""R7536. New alias pairs and independent bilingual source requests."""

ALIASES = (
    ("Jefi", "Dova"),
    ("Zapu", "Beki"),
    ("Gilu", "Vezi"),
    ("Cigo", "Ralu"),
    ("Pafu", "Gino"),
    ("Vabi", "Hezi"),
    ("Jeda", "Wiko"),
    ("Tozi", "Nabo"),
    ("Lidu", "Geza"),
    ("Wanu", "Jofi"),
    ("Balu", "Cike"),
    ("Fizo", "Nemi"),
    ("Kego", "Pizu"),
    ("Hoku", "Begi"),
    ("Vadi", "Yupu"),
    ("Dogo", "Nazu"),
    ("Bano", "Dizu"),
    ("Cuza", "Wefi"),
    ("Hafi", "Lobu"),
    ("Zige", "Fedo"),
    ("Jebo", "Tumi"),
    ("Kusa", "Woti"),
    ("Maku", "Bepo"),
    ("Yizu", "Davi"),
    ("Gono", "Pezu"),
    ("Bovu", "Lefa"),
    ("Tiba", "Hemi"),
    ("Rupo", "Cadi"),
    ("Heba", "Jivu"),
    ("Fali", "Zepo"),
    ("Ceto", "Duba"),
    ("Kiru", "Jalo"),
)

TEMPLATES = (
    (
        'I booked a seat in the quiet carriage. On the train diagram, "{use}" identifies the quiet carriage and "{drop}" identifies the family carriage. What carriage number do I need?',
        '조용한 객차에 좌석을 예매했습니다. 열차 배치도에서 "{use}" 표시는 정숙 객차를, "{drop}" 표시는 가족 객차를 가리킵니다. 제가 탈 객차 번호를 알려 주세요.',
    ),
    (
        'The soup recipe lists quantities for six people under "{use}" and for two people under "{drop}" on the same page. What quantity should I use for six servings?',
        '수프 조리법에 여섯 명분의 재료량은 "{use}" 항목에, 두 명분의 재료량은 "{drop}" 항목에 나옵니다. 여섯 그릇을 만들 때 필요한 양을 답하세요.',
    ),
    (
        'How strong was the fastest gust? The weather station logs the peak wind speed in "{use}" and the average in "{drop}" every hour.',
        '가장 강한 돌풍이 불었을 때 풍속이 얼마였나요? 관측소는 매시간 최대 순간 풍속을 "{use}" 항목에, 평균 풍속을 "{drop}" 항목에 기록합니다.',
    ),
    (
        'On the banner design, the measurement from "{use}" runs from top to bottom. The one from "{drop}" runs from side to side. Tell me the height of the banner.',
        '현수막 도면에서 "{use}" 쪽 치수는 위에서 아래까지 잰 길이이고 "{drop}" 쪽 치수는 좌우로 잰 길이입니다. 현수막의 높이를 알려 주세요.',
    ),
    (
        'I need a one-day parking permit. The code from "{use}" covers a single day and the code from "{drop}" covers a full month. Which code matches my request?',
        '하루짜리 주차권을 발급받으려고 합니다. "{use}" 쪽 코드는 일일권에, "{drop}" 쪽 코드는 월 정기권에 쓰입니다. 제가 원하는 주차권에 맞는 코드를 골라 주세요.',
    ),
    (
        'The player loads subtitles in Spanish from "{use}" and in French from "{drop}" for this episode. Select the track number for Spanish subtitles.',
        '재생기는 이번 회차의 스페인어 자막을 "{use}" 쪽에서, 프랑스어 자막을 "{drop}" 쪽에서 불러옵니다. 스페인어 자막의 트랙 번호를 고르세요.',
    ),
    (
        'Where do I pick up a kitten? At the shelter, "{use}" gives the room for cats and "{drop}" gives the room for dogs. Please tell me the room number.',
        '새끼 고양이를 데리러 왔어요. 보호소 안내판에서 "{use}" 항목에는 고양이 방이, "{drop}" 항목에는 강아지 방이 나와요. 어느 방으로 가면 될까요?',
    ),
    (
        'At the fruit stall, "{use}" shows the price per kilogram and "{drop}" shows the price per crate. I am buying by weight. Give me the unit price I need.',
        '과일 가게 가격표에서 "{use}" 항목은 킬로그램당 가격이고 "{drop}" 항목은 상자당 가격입니다. 무게를 달아 살 때 적용할 단가를 알려 주세요.',
    ),
    (
        'I want the car to change gears for me. The rental desk assigns "{drop}" to cars with manual transmission and "{use}" to cars with automatic transmission. Which booking code fits?',
        '자동으로 기어가 바뀌는 차를 빌리고 싶어요. 대여소에서는 수동 변속 차량에 "{drop}" 쪽 코드를, 자동 변속 차량에 "{use}" 쪽 코드를 배정합니다. 어떤 코드로 예약할까요?',
    ),
    (
        'The ascent and descent follow different trails. The guide lists "{drop}" for the uphill distance and "{use}" for the downhill distance. How far is the descent?',
        '올라가는 길과 내려오는 길이 다릅니다. 안내서에서 "{drop}" 항목은 등산 거리이고 "{use}" 항목은 하산 거리입니다. 하산 거리를 알려 주세요.',
    ),
    (
        'Which file can I import as comma-separated text? The export menu offers "{drop}" for PDF files and "{use}" for CSV files. Return the matching file name.',
        '쉼표로 구분된 텍스트를 가져오려면 어떤 파일이 필요한가요? 내보내기 메뉴에서 "{drop}" 항목은 PDF 파일을, "{use}" 항목은 CSV 파일을 가리킵니다. 알맞은 파일 이름을 답하세요.',
    ),
    (
        'The campsite map assigns "{drop}" to the cabins and "{use}" to the tent pitches. We brought our own tent. Which site number should we head for?',
        '야영장 지도에서 "{drop}" 쪽은 오두막 구역이고 "{use}" 쪽은 텐트를 치는 구역입니다. 저희가 가져온 텐트를 칠 자리의 번호를 알려 주세요.',
    ),
    (
        'What floor is the apartment on? In the property listing, "{drop}" gives the total number of floors in the building and "{use}" gives the floor of the apartment.',
        '이 매물은 몇 층에 있나요? 부동산 안내문에서 "{drop}" 항목은 건물 전체 층수를, "{use}" 항목은 해당 세대가 있는 층을 나타냅니다.',
    ),
    (
        'The dentist has two calendars. Appointments for adults appear on "{drop}" and appointments for children appear on "{use}" this week. Give the appointment time for a child.',
        '이번 주 치과 예약표에서 성인 예약은 "{drop}" 쪽에, 어린이 예약은 "{use}" 쪽에 나와 있습니다. 어린이 예약 시간을 알려 주세요.',
    ),
    (
        'We need a box of envelopes. In the stationery cupboard, "{drop}" marks the shelf for notebooks and "{use}" marks the shelf for envelopes. Which shelf holds the box?',
        '봉투 한 상자가 필요합니다. 문구 보관장에 "{drop}" 표시는 공책 선반에, "{use}" 표시는 봉투 선반에 붙어 있습니다. 봉투 상자가 있는 선반 번호를 골라 주세요.',
    ),
    (
        'The club records votes for treasurer under "{drop}" and votes for secretary under "{use}" in its election results. How many votes went to the candidate for secretary?',
        '동아리 선거 결과에서 회계 담당 후보의 득표수는 "{drop}" 항목에, 서기 후보의 득표수는 "{use}" 항목에 적혀 있습니다. 서기 후보가 받은 표는 몇 표인가요?',
    ),
)
