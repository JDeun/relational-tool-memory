"""R7551. Fresh alias pairs and bilingual requests for selecting a source."""

ALIASES = (
    ("Biza", "Gibu"),
    ("Heno", "Yupe"),
    ("Cipa", "Dehu"),
    ("Nejo", "Kedi"),
    ("Wazu", "Supa"),
    ("Jaku", "Folu"),
    ("Reji", "Zuge"),
    ("Tevi", "Fizu"),
    ("Gadu", "Yazo"),
    ("Duwe", "Wugi"),
    ("Ponu", "Jiso"),
    ("Veme", "Hapo"),
    ("Kume", "Fuli"),
    ("Zehi", "Rabe"),
    ("Givi", "Neru"),
    ("Dila", "Zani"),
    ("Muxi", "Cazu"),
    ("Honu", "Fedi"),
    ("Zudo", "Bavo"),
    ("Gise", "Huso"),
    ("Vumi", "Jufu"),
    ("Karo", "Pajo"),
    ("Yibe", "Wipa"),
    ("Tozu", "Gefa"),
    ("Kabu", "Foku"),
    ("Peha", "Cida"),
    ("Zupa", "Gupi"),
    ("Refo", "Webu"),
    ("Nume", "Veka"),
    ("Tuno", "Gupo"),
    ("Wenu", "Yano"),
    ("Kufi", "Dabu"),
)

TEMPLATES = (
    (
        'How many people came to the school reunion in person? The organizer put the count for guests in the hall under "{use}" and the count for guests on the video call under "{drop}" this year.',
        '올해 동창회에 직접 나온 사람은 몇 명인가요? 주최 측은 행사장에 온 인원을 "{use}" 항목에, 화상 통화로 참여한 인원을 "{drop}" 항목에 적었습니다.',
    ),
    (
        'The scoreboard shows the visitors under "{use}" and the hosts under "{drop}" for this match. Give the number of goals scored by the away team.',
        '이번 경기 전광판에서 "{use}" 칸은 방문 팀, "{drop}" 칸은 홈 팀의 득점란입니다. 원정 팀이 넣은 골 수를 알려 주세요.',
    ),
    (
        'We want to buy our own fins for diving. The shop quotes a purchase price in "{use}" and a daily rental fee in "{drop}" for the same pair. How much will we pay to own them?',
        '다이빙용 오리발을 사려고 합니다. 매장에서는 같은 오리발 한 켤레의 판매가를 "{use}" 칸에, 하루 대여료를 "{drop}" 칸에 표시했어요. 구매할 때 얼마를 내야 하나요?',
    ),
    (
        'On the office directory, the line marked "{use}" takes voice calls and the one marked "{drop}" receives faxes. Which number do I dial to speak to the receptionist?',
        '사무실 연락처 목록에서 "{use}" 표시는 통화용 회선, "{drop}" 표시는 팩스용 회선에 붙어 있습니다. 접수 담당자와 통화하려면 어느 번호로 걸어야 하나요?',
    ),
    (
        'Which setting keeps the screen on until I turn it off? The tablet menu offers "{use}" to disable sleep and "{drop}" to put the screen to sleep after a minute.',
        '제가 직접 끌 때까지 화면을 켜 두려면 어떤 설정을 고를까요? 태블릿 메뉴에서 "{use}" 항목은 자동 꺼짐을 해제하고 "{drop}" 항목은 일 분 뒤에 화면을 끕니다.',
    ),
    (
        'The climbing gym labels shoe sizes in the European system with "{use}" and in the US system with "{drop}" on each box. My order form asks for the EU size. What should I enter?',
        '실내 암벽장에서는 신발 상자에 유럽 규격 치수를 "{use}" 항목으로, 미국 규격 치수를 "{drop}" 항목으로 표시합니다. 주문서에 쓸 유럽 규격 치수를 골라 주세요.',
    ),
    (
        'I have cash and no card. Which checkout lane can I use? The market lists the cash lane under "{use}" and the card lane under "{drop}" on its sign.',
        '카드 없이 현금만 가져왔어요. 어느 계산대로 가야 하나요? 이 마트는 "{use}" 번호 계산대에서 현금만 받고 "{drop}" 번호 계산대에서 카드만 받습니다.',
    ),
    (
        'In the newspaper index, the business section starts on the page listed under "{use}" and the travel section starts on the page under "{drop}" today. Give the opening page of the business section.',
        '오늘 자 신문 목차에서 경제면 첫 페이지는 "{use}" 항목에, 여행면 첫 페이지는 "{drop}" 항목에 나옵니다. 경제면이 시작되는 쪽수를 답하세요.',
    ),
    (
        'How many minutes do the dumplings need in the steamer? The instructions give the time for boiling under "{drop}" and the time for steaming under "{use}" on the package.',
        '찜기에 만두를 넣고 몇 분 동안 쪄야 하나요? 포장지에 물에 삶는 시간은 "{drop}" 항목에, 쪄서 익히는 시간은 "{use}" 항목에 적혀 있습니다.',
    ),
    (
        'The station guide lists "{drop}" for AM and "{use}" for FM reception. I switched the receiver to FM. What frequency should I tune to?',
        '이 방송국의 주파수 안내에서 "{drop}" 쪽은 AM에, "{use}" 쪽은 FM에 해당합니다. 라디오를 FM 모드로 바꿨어요. 주파수를 얼마로 맞추면 될까요?',
    ),
    (
        'Where can I return empty glass jars? The recycling center sends paper to the bin marked "{drop}" and glass to the bin marked "{use}" at the entrance.',
        '빈 유리병을 어느 통에 넣어야 하나요? 재활용 센터 입구의 "{drop}" 수거함은 종이용이고 "{use}" 수거함은 유리용입니다.',
    ),
    (
        'The piano teacher wrote the tempo for the first verse beside "{drop}" and the tempo for the chorus beside "{use}" in the score. I am practicing the chorus. Give me the metronome setting.',
        '피아노 선생님이 악보에서 "{drop}" 표시 옆에 1절의 빠르기를, "{use}" 표시 옆에 후렴의 빠르기를 적어 주셨습니다. 후렴을 연습할 때 쓸 메트로놈 수치를 알려 주세요.',
    ),
    (
        'What is the minimum height to ride the roller coaster? At the park, the sign shows the limit for the water slide under "{drop}" and the limit for the roller coaster under "{use}" in centimeters.',
        '롤러코스터에 타려면 키가 최소 몇 센티미터여야 하나요? 놀이공원 안내판의 "{drop}" 항목에는 물미끄럼틀의 최소 키가, "{use}" 항목에는 롤러코스터의 최소 키가 나옵니다.',
    ),
    (
        'The furniture catalog gives the length of the table folded up in "{drop}" and fully extended in "{use}" on the same line. Give the length with both leaves open.',
        '가구 카탈로그의 같은 줄에 식탁 양쪽 날개를 접은 길이는 "{drop}" 칸에, 모두 펼친 길이는 "{use}" 칸에 적혀 있습니다. 날개를 다 폈을 때의 길이를 알려 주세요.',
    ),
    (
        'We ordered jackets with zippers. Which style number belongs on the order? The tailor uses "{drop}" for the version with buttons and "{use}" for the version with a zipper.',
        '지퍼가 달린 재킷을 주문했습니다. 주문서에 어떤 품번을 적을까요? 양복점에서는 단추로 여미는 옷에 "{drop}" 쪽 품번을, 지퍼로 여미는 옷에 "{use}" 쪽 품번을 씁니다.',
    ),
    (
        'When setting up the keyboard, choose preset "{drop}" for a split layout or preset "{use}" for a single continuous layout. Which preset keeps all the keys together?',
        '키보드 설정에서 "{drop}" 설정은 자판을 좌우로 나누고 "{use}" 설정은 자판을 한 덩어리로 붙여 둡니다. 자판이 갈라지지 않게 하려면 어떤 설정을 선택할까요?',
    ),
)
