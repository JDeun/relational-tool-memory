"""R7521. New source names and bilingual requests for a frozen evaluation."""

ALIASES = (
    ("Geli", "Puvo"),
    ("Hiza", "Dibo"),
    ("Jeka", "Wonu"),
    ("Zabi", "Felo"),
    ("Fomu", "Gipa"),
    ("Lavi", "Cebo"),
    ("Beko", "Pemu"),
    ("Yidu", "Zeti"),
    ("Cova", "Hidu"),
    ("Ribe", "Deka"),
    ("Mezi", "Guko"),
    ("Wipo", "Ledi"),
    ("Pusa", "Jemu"),
    ("Fidi", "Yabo"),
    ("Tepi", "Vupa"),
    ("Bimu", "Rato"),
    ("Juka", "Pavo"),
    ("Dapo", "Zodu"),
    ("Veku", "Cumi"),
    ("Hega", "Buni"),
    ("Kifo", "Fema"),
    ("Muga", "Lezi"),
    ("Tilo", "Kadi"),
    ("Cenu", "Hiva"),
    ("Zipo", "Befa"),
    ("Gidu", "Jova"),
    ("Vapi", "Dume"),
    ("Wobe", "Celu"),
    ("Lifu", "Fapu"),
    ("Hodu", "Gizi"),
    ("Kovo", "Weva"),
    ("Peba", "Yolu"),
)

TEMPLATES = (
    (
        'Our guests want to stay one more night. At this hotel, "{use}" supplies the code for extending a stay and "{drop}" supplies the code for a new arrival. Which code applies?',
        '투숙객이 하루 더 묵겠다고 합니다. 이 호텔에서는 숙박 연장 코드를 "{use}" 항목에서, 신규 입실 코드를 "{drop}" 항목에서 확인합니다. 어떤 코드를 써야 할까요?',
    ),
    (
        'At the cafe, "{use}" handles takeaway orders and "{drop}" handles orders for tables. I am picking up lunch to eat at home. Give me the matching order number.',
        '카페에서 "{use}" 쪽은 포장 주문을, "{drop}" 쪽은 매장에서 먹는 주문을 받습니다. 점심을 집에 가져가서 먹을 건데요. 제 주문 번호를 알려 주세요.',
    ),
    (
        'Which setting puts text on both sides of each sheet? The printer uses "{use}" for duplex jobs and "{drop}" for single-sided jobs.',
        '종이 양면에 글자를 인쇄하려면 어떤 설정값이 필요한가요? 이 프린터는 양면 인쇄에 "{use}" 쪽 설정값을, 단면 인쇄에 "{drop}" 쪽 설정값을 씁니다.',
    ),
    (
        'At the bicycle shop, estimates from "{use}" cover parts and estimates from "{drop}" cover labor. What amount belongs in the box for replacement parts?',
        '자전거 수리점에서 "{use}" 항목에는 부품비를, "{drop}" 항목에는 공임을 적습니다. 교체 부품 비용란에 넣을 금액을 답하세요.',
    ),
    (
        'I will be taking the class online. The school lists a meeting link under "{use}" and a campus room number under "{drop}" for this course. What do I need to join from home?',
        '저는 이 수업을 온라인으로 들을 거예요. 학교 안내문에서 화상 수업 링크는 "{use}" 항목에, 교내 강의실 번호는 "{drop}" 항목에 있습니다. 집에서 접속하려면 어느 값이 필요할까요?',
    ),
    (
        'The coach logs individual lap times under "{use}" and the total race time under "{drop}" after each race. Give the time for a single lap.',
        '코치는 경기가 끝나면 "{use}" 항목에 한 바퀴씩 걸린 시간을, "{drop}" 항목에 완주 시간을 남깁니다. 한 바퀴에 걸린 시간을 알려 주세요.',
    ),
    (
        'We want a square photo. The editor loads "{use}" for an aspect ratio of 1 to 1 and "{drop}" for a ratio of 3 to 2. Pick the matching preset.',
        '사진을 정사각형으로 자르려고 합니다. 편집기에서 가로세로 비율이 1대 1이면 "{use}" 쪽 설정을, 3대 2이면 "{drop}" 쪽 설정을 불러옵니다. 알맞은 설정값을 고르세요.',
    ),
    (
        'The payroll screen shows gross pay in "{use}" and take-home pay in "{drop}" for each employee. Which amount is the pay before deductions?',
        '급여 화면에서 "{use}" 항목은 총급여를, "{drop}" 항목은 실수령액을 보여 줍니다. 공제 전 금액은 얼마인가요?',
    ),
    (
        'This suitcase will travel in the aircraft hold. The airline lists "{drop}" for cabin baggage and "{use}" for checked baggage. Which value applies to the suitcase?',
        '이 여행 가방은 비행기 화물칸에 실을 예정입니다. 항공사 안내에서 "{drop}" 쪽은 기내 수하물에, "{use}" 쪽은 위탁 수하물에 해당합니다. 이 가방에 맞는 값을 골라 주세요.',
    ),
    (
        'The charging station displays elapsed time under "{drop}" and remaining time under "{use}" during a session. How much longer until charging ends?',
        '충전기에는 "{drop}" 항목에 경과 시간이, "{use}" 항목에 남은 시간이 표시됩니다. 충전이 끝나려면 얼마나 더 기다려야 하나요?',
    ),
    (
        'I want to back up the entire folder. In this app, "{drop}" selects only files that have changed and "{use}" selects every file. Which setting should I choose?',
        '폴더 전체를 백업하려고 합니다. 이 앱에서 "{drop}" 옵션은 변경된 파일만 선택하고 "{use}" 옵션은 모든 파일을 선택합니다. 필요한 설정값을 골라 주세요.',
    ),
    (
        'The seating plan at the wedding assigns "{drop}" to relatives and "{use}" to colleagues. Tell a coworker which table to go to.',
        '결혼식 좌석표에서 "{drop}" 항목은 친척용 식탁을, "{use}" 항목은 직장 동료용 식탁을 가리킵니다. 직장 동료에게 식탁 번호를 알려 주세요.',
    ),
    (
        'I need a route without stairs. On the venue map, "{drop}" marks the staircase and "{use}" marks the ramp. Give me the route code to follow.',
        '계단을 이용하지 않고 들어가고 싶어요. 행사장 지도에서 "{drop}" 표시는 계단을, "{use}" 표시는 경사로를 가리킵니다. 제가 따라갈 경로 코드를 알려 주세요.',
    ),
    (
        'In the pottery studio, "{drop}" records the kiln temperature and "{use}" records the firing duration. Which reading tells us how long the firing lasts?',
        '도예 공방에서는 "{drop}" 항목에 가마 온도를, "{use}" 항목에 굽는 시간을 기록합니다. 도자기를 얼마나 오래 굽는지 알 수 있는 값을 고르세요.',
    ),
    (
        'What time does the pool open on Sunday? Opening times from Monday through Friday appear under "{drop}" and weekend hours appear under "{use}" on the schedule.',
        '일요일에는 수영장이 몇 시에 문을 여나요? 시간표에서 월요일부터 금요일까지의 개장 시각은 "{drop}" 항목에, 주말 개장 시각은 "{use}" 항목에 나옵니다.',
    ),
    (
        'The apartment meter panel lists "{drop}" for electricity and "{use}" for water. Which reading should I send to the water company?',
        '아파트 계량기 화면에서 "{drop}" 항목은 전기 사용량이고 "{use}" 항목은 수도 사용량입니다. 수도사업소에 보낼 검침값을 답해 주세요.',
    ),
)
