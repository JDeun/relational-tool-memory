"""R7503. Independent bilingual instructions and opaque four-letter aliases."""

ALIASES = (
    ("Bemu", "Dovi"),
    ("Paku", "Zeli"),
    ("Hano", "Furi"),
    ("Jeba", "Cotu"),
    ("Gavi", "Tenu"),
    ("Rako", "Padi"),
    ("Leku", "Bizo"),
    ("Fona", "Degu"),
    ("Datu", "Gepo"),
    ("Nefi", "Kelu"),
    ("Wuma", "Heki"),
    ("Pelo", "Cazi"),
    ("Tiva", "Rodu"),
    ("Bosi", "Jalu"),
    ("Deza", "Yebu"),
    ("Zumi", "Piro"),
    ("Huta", "Genu"),
    ("Revi", "Wepo"),
    ("Jozi", "Feka"),
    ("Molu", "Diga"),
    ("Vuno", "Zoba"),
    ("Curi", "Jipo"),
    ("Kebi", "Badu"),
    ("Yora", "Noku"),
    ("Tazi", "Fuvi"),
    ("Zeku", "Goda"),
    ("Dolu", "Zeni"),
    ("Piza", "Wedu"),
    ("Fabo", "Hiru"),
    ("Lepo", "Ciba"),
    ("Wova", "Beni"),
    ("Jori", "Natu"),
)

TEMPLATES = (
    (
        'My ferry ticket says harbor. The harbor route uses the value from "{use}" and the island route uses the value from "{drop}" today. Which value goes on my ticket?',
        '제 승선권에는 목적지가 항구로 적혀 있어요. 오늘 항구행에는 "{use}" 쪽 값을, 섬으로 가는 배에는 "{drop}" 쪽 값을 씁니다. 제 표에 맞는 값을 알려 주세요.',
    ),
    (
        'At the theater, "{use}" supplies the cue for rehearsal and "{drop}" supplies the cue for opening night. Pick the cue the cast should use at rehearsal.',
        '극장에서는 "{use}" 쪽에서 리허설 신호를, "{drop}" 쪽에서 첫 공연 신호를 보냅니다. 배우들이 리허설에서 따라야 할 신호의 값을 고르세요.',
    ),
    (
        'Readings from "{use}" go to the west desk, while those from "{drop}" go to the east desk. The librarian at the west desk needs a reading. What goes there?',
        '도서관에서 "{use}" 쪽의 측정값은 서쪽 데스크로, "{drop}" 쪽의 측정값은 동쪽 데스크로 갑니다. 서쪽 데스크의 사서에게 어떤 값을 전달할까요?',
    ),
    (
        'On even dates the bakery uses "{use}" for its batch code. On odd dates it uses "{drop}" for that code. Give the code for the 14th.',
        '빵집의 생산 코드는 짝수 날짜에는 "{use}" 쪽에서, 홀수 날짜에는 "{drop}" 쪽에서 가져옵니다. 이번 달 14일에 쓸 코드를 답하세요.',
    ),
    (
        'Look up the exhibit with the copper tag. The museum pairs "{use}" with copper and "{drop}" with silver. Which value belongs to that exhibit?',
        '구리 표찰을 단 전시물의 값을 찾아 주세요. 박물관에서는 "{use}" 항목을 구리 표찰과, "{drop}" 항목을 은 표찰과 연결해 두었습니다.',
    ),
    (
        'The garden controller takes its setting from "{use}" until rain starts and from "{drop}" once it starts. No rain has fallen yet. Supply the setting in effect.',
        '정원 제어기는 비가 오기 전까지 "{use}" 쪽 설정값을, 비가 오기 시작하면 "{drop}" 쪽 설정값을 씁니다. 아직 비가 내리지 않았습니다. 현재 적용할 값을 알려 주세요.',
    ),
    (
        'We need the voice track for the film. The label on "{use}" says dialogue and the label on "{drop}" says music. Return the value for dialogue.',
        '영화의 대사 트랙이 필요해요. "{use}" 자료에는 대사라고, "{drop}" 자료에는 음악이라고 적혀 있습니다. 대사에 해당하는 값을 답해 주세요.',
    ),
    (
        'For the chess match, the player using "{use}" has the white pieces. The player using "{drop}" has the black pieces. What value should be entered for White?',
        '체스 경기에서 "{use}" 쪽이 백을 잡고 "{drop}" 쪽이 흑을 잡았습니다. 백의 기록란에 넣을 값을 고르세요.',
    ),
    (
        'Sailors read "{drop}" at high tide and "{use}" at low tide. It is low tide now. Which reading should the crew record?',
        '선원들은 만조 때 "{drop}" 쪽을, 간조 때 "{use}" 쪽을 읽습니다. 지금은 간조입니다. 선원들이 기록할 값을 알려 주세요.',
    ),
    (
        'Our parcel weighs six kilos. The depot assigns "{drop}" to parcels under five kilos and "{use}" to parcels of five kilos or more. Which value applies to ours?',
        '우리 소포는 6킬로그램입니다. 물류센터는 5킬로그램 미만의 소포에 "{drop}" 쪽 값을, 5킬로그램 이상의 소포에 "{use}" 쪽 값을 배정합니다. 우리 소포에 해당하는 값을 골라 주세요.',
    ),
    (
        'A chocolatier set aside the sample from "{drop}" for photographs and the sample from "{use}" for tasting. Give the value attached to the sample the tasters will receive.',
        '초콜릿 장인이 "{drop}" 쪽 시료를 촬영용으로, "{use}" 쪽 시료를 시식용으로 나눴습니다. 시식단이 받을 시료에 적힌 값을 알려 주세요.',
    ),
    (
        'When the signal lamp is lit, follow "{drop}" for the gate code. When it is dark, follow "{use}" for the code. The lamp just went out. Which code opens the gate?',
        '신호등이 켜져 있으면 "{drop}" 쪽의 출입 코드를, 꺼져 있으면 "{use}" 쪽의 출입 코드를 씁니다. 방금 불이 꺼졌습니다. 문을 열 코드를 고르세요.',
    ),
    (
        'Which setting belongs on a wool blanket? The workshop takes its cotton setting from "{drop}" and its wool setting from "{use}" for every textile.',
        '양모 담요에는 어떤 설정값을 써야 하나요? 작업장에서는 면 소재의 설정값은 "{drop}" 쪽에서, 양모 소재의 설정값은 "{use}" 쪽에서 가져옵니다.',
    ),
    (
        'The explorer needs a reading from inside the cave. Only "{drop}" measures outdoors. Only "{use}" measures inside the cave. Supply the reading the explorer needs.',
        '탐험가에게는 동굴 안의 측정값이 필요합니다. "{drop}" 장비는 야외에서만 측정하고 "{use}" 장비는 동굴 안에서만 측정합니다. 탐험가가 원하는 값을 알려 주세요.',
    ),
    (
        'A puzzle card links "{drop}" to the circle and "{use}" to the triangle. The token drawn has three sides. Give the value linked to its shape.',
        '퍼즐 카드에서 "{drop}" 항목은 원과, "{use}" 항목은 삼각형과 연결됩니다. 뽑은 조각의 변은 세 개입니다. 이 모양에 연결된 값을 답하세요.',
    ),
    (
        'The planetarium loads the summer sky from "{drop}" and the winter sky from "{use}" for its seasonal shows. Which value will we need to project the winter sky?',
        '천체투영관에서 여름 밤하늘은 "{drop}" 쪽에서, 겨울 밤하늘은 "{use}" 쪽에서 불러옵니다. 겨울 밤하늘을 비추는 데 필요한 값은 무엇인가요?',
    ),
)
