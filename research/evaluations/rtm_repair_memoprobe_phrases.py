"""R7611. Fresh alias pairs and bilingual requests for choosing a source."""

ALIASES = (
    ("Cavo", "Yibu"),
    ("Dute", "Lapi"),
    ("Meja", "Bafi"),
    ("Fado", "Reki"),
    ("Rezi", "Hudi"),
    ("Honi", "Kevo"),
    ("Wavu", "Mazu"),
    ("Gika", "Wuti"),
    ("Keze", "Zudi"),
    ("Yiro", "Muta"),
    ("Mudo", "Hoti"),
    ("Yafi", "Feju"),
    ("Koga", "Habu"),
    ("Hulo", "Bene"),
    ("Givu", "Raru"),
    ("Woro", "Buje"),
    ("Gaki", "Hife"),
    ("Noja", "Wepa"),
    ("Vigu", "Zina"),
    ("Koba", "Doki"),
    ("Pamo", "Zoge"),
    ("Nena", "Wone"),
    ("Zevo", "Fudo"),
    ("Tuji", "Hazi"),
    ("Lume", "Heni"),
    ("Fevi", "Yuju"),
    ("Covu", "Nare"),
    ("Kuve", "Rofu"),
    ("Bode", "Dabo"),
    ("Gudu", "Rodo"),
    ("Tobu", "Kezi"),
    ("Doza", "Jobo"),
)

TEMPLATES = (
    (
        'How many nests had birds in them? The bird survey records empty nests in "{drop}" and occupied nests in "{use}" for each grove.',
        '새가 들어 있는 둥지는 몇 개였나요? 숲마다 작성한 조류 조사표에서 "{drop}" 칸은 빈 둥지 수이고 "{use}" 칸은 새가 있는 둥지 수입니다.',
    ),
    (
        'The barber lists a beard trim under "{use}" and a haircut under "{drop}" on the price board. I only want my beard trimmed. How much will that cost?',
        '이발소 요금표에서 "{use}" 항목은 수염 다듬기이고 "{drop}" 항목은 머리 자르기입니다. 수염만 다듬으면 얼마인가요?',
    ),
    (
        'Our rowing club entered a crew of four. The regatta timetable shows the start for pairs beside "{drop}" and the start for crews of four beside "{use}" this morning. When do we race?',
        '우리 조정 동아리는 네 명이 한 배를 타는 종목에 출전합니다. 오늘 오전 경기표에 이인승 출발 시각은 "{drop}" 항목에, 사인승 출발 시각은 "{use}" 항목에 있습니다. 우리 팀은 언제 출발하나요?',
    ),
    (
        'Where should I meet the volunteers taking down the stalls? The market map shows the meeting point for the dismantling crew under "{use}" and for the setup crew under "{drop}" this week.',
        '장터가 끝나면 가판대 철거를 돕기로 했어요. 어디에 모이면 될까요? 장터 지도에서 "{use}" 표시는 철거팀 집결지이고 "{drop}" 표시는 설치팀 집결지입니다.',
    ),
    (
        'Which time should I jump to for the interview? The podcast editor marked the start of the interview with "{use}" and the start of the listener questions with "{drop}" in the episode notes.',
        '인터뷰를 들으려면 몇 분 몇 초로 이동할까요? 팟캐스트 제작자가 이번 회차 안내에 인터뷰 시작 시각은 "{use}" 항목에, 청취자 질문 시작 시각은 "{drop}" 항목에 적어 두었습니다.',
    ),
    (
        'The language app keeps separate streaks for writing and reading. The counter under "{use}" tracks days of writing practice and the one under "{drop}" tracks days of reading. How many days in a row have I practiced writing?',
        '어학 앱에서 "{use}" 항목은 쓰기 연습을 연속으로 한 일수이고 "{drop}" 항목은 읽기 연습을 연속으로 한 일수입니다. 저는 며칠째 쓰기 연습을 이어 가고 있나요?',
    ),
    (
        'How many slices come in a family pizza? On the menu the slice count for a personal pizza appears beside "{drop}" and the count for a family pizza appears beside "{use}" on the same line.',
        '가족용 피자 한 판은 몇 조각인가요? 메뉴판의 같은 줄에서 "{drop}" 표시 옆에는 일인용 피자의 조각 수가, "{use}" 표시 옆에는 가족용 피자의 조각 수가 나옵니다.',
    ),
    (
        'On a carton of floor tiles, "{drop}" gives the area of one tile and "{use}" gives the area covered by the entire carton. How much floor can I cover with a full carton?',
        '바닥 타일 상자에서 "{drop}" 항목은 타일 한 장의 면적이고 "{use}" 항목은 한 상자에 든 타일 전체의 면적입니다. 한 상자를 다 쓰면 바닥을 얼마나 덮을 수 있나요?',
    ),
    (
        'The fountain cycles between spraying and resting. The timer shows the spray interval in "{use}" and the pause in "{drop}" in seconds. How long does water flow each time?',
        '분수는 물을 뿜었다가 멈추기를 반복합니다. 타이머의 "{use}" 칸은 물을 뿜는 시간이고 "{drop}" 칸은 쉬는 시간입니다. 한 번에 몇 초 동안 물이 나오나요?',
    ),
    (
        'Which lane should we bowl on? At the bowling alley, "{drop}" gives our team number and "{use}" gives our lane assignment for the match.',
        '저희는 몇 번 레인에서 볼링을 치면 될까요? 볼링장 대진표의 "{drop}" 항목에는 저희 팀 번호가, "{use}" 항목에는 경기할 레인 번호가 적혀 있습니다.',
    ),
    (
        'How many comments can visitors see? The forum dashboard lists public comments under "{use}" and comments awaiting moderation under "{drop}" for each post.',
        '방문자에게 보이는 댓글은 몇 개인가요? 게시판 관리 화면에서 글마다 공개된 댓글 수는 "{use}" 칸에, 승인 대기 중인 댓글 수는 "{drop}" 칸에 나옵니다.',
    ),
    (
        'The stained glass pattern lists the number of triangular pieces under "{drop}" and the number of circular pieces under "{use}" for the window. How many round pieces should I cut?',
        '스테인드글라스 창문 도안에서 "{drop}" 칸에는 삼각형 유리 조각 수가, "{use}" 칸에는 원형 유리 조각 수가 표시돼 있습니다. 둥근 조각을 몇 개 잘라야 할까요?',
    ),
    (
        'For each coin in the collection, the image under "{drop}" shows the face with the portrait. The image under "{use}" shows the other face with a ship. Give the image number for the ship.',
        '동전 수집 목록에서 "{drop}" 쪽 사진은 초상화가 있는 면을, "{use}" 쪽 사진은 배가 새겨진 반대 면을 보여 줍니다. 배가 보이는 사진의 번호를 알려 주세요.',
    ),
    (
        'Which drawer holds dried mint? In the spice cabinet, the drawer marked "{drop}" contains dried basil and the drawer marked "{use}" contains dried mint.',
        '말린 민트는 어느 서랍에 있나요? 향신료 보관장의 "{drop}" 서랍에는 말린 바질이, "{use}" 서랍에는 말린 민트가 들어 있습니다.',
    ),
    (
        'Which brush should I use for fine outlines? The painter writes the brush size for detailed lines under "{use}" and the size for broad washes under "{drop}" in the supply list.',
        '가느다란 윤곽선을 그리려면 몇 호 붓을 쓸까요? 화가의 준비물 목록에 세밀한 선을 그릴 붓의 호수는 "{use}" 칸에, 넓은 면을 칠할 붓의 호수는 "{drop}" 칸에 적혀 있습니다.',
    ),
    (
        'The debate schedule gives the speaking time allowed for a rebuttal under "{use}" and for an opening statement under "{drop}" in minutes. How long may I speak when I respond to the opposing team?',
        '토론 진행표에 반론 시간은 "{use}" 항목에, 입론 시간은 "{drop}" 항목에 적혀 있습니다. 상대 팀의 주장에 반박할 때 몇 분 동안 말할 수 있나요?',
    ),
)
