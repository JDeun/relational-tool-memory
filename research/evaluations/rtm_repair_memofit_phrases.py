"""R7596. Independent aliases and situations with balanced source order."""

ALIASES = (
    ("Canu", "Yejo"),
    ("Yudi", "Bodo"),
    ("Biko", "Govi"),
    ("Ligu", "Yeto"),
    ("Mova", "Yave"),
    ("Mupo", "Dazo"),
    ("Tere", "Mene"),
    ("Fadu", "Rezu"),
    ("Rili", "Cemi"),
    ("Figu", "Wiju"),
    ("Huda", "Dufe"),
    ("Jepi", "Peda"),
    ("Riva", "Nazo"),
    ("Doru", "Ceva"),
    ("Bogu", "Fuga"),
    ("Doju", "Hebu"),
    ("Muza", "Nuvo"),
    ("Maji", "Cavu"),
    ("Duzo", "Geti"),
    ("Zoru", "Yafa"),
    ("Zape", "Noke"),
    ("Luko", "Gimo"),
    ("Mava", "Guda"),
    ("Huke", "Dapu"),
    ("Veta", "Fuje"),
    ("Yake", "Toge"),
    ("Fejo", "Jula"),
    ("Gifi", "Zufu"),
    ("Tini", "Huri"),
    ("Cebe", "Junu"),
    ("Wome", "Gifa"),
    ("Jika", "Peva"),
)

TEMPLATES = (
    (
        'How long did the kite stay in the air? At the festival, the judges recorded flight time in "{use}" and the greatest height reached in "{drop}" for each kite.',
        '연이 얼마나 오래 떠 있었나요? 축제 심사위원들이 연마다 비행 시간은 "{use}" 칸에, 최고 고도는 "{drop}" 칸에 적었습니다.',
    ),
    (
        'The lamp catalog gives the part number for the base under "{drop}" and for the shade under "{use}" on the same page. The base is fine. Which number should I use to replace the shade?',
        '조명 카탈로그에서 받침대 부품 번호는 "{drop}" 항목에, 전등갓 부품 번호는 "{use}" 항목에 나옵니다. 받침대는 멀쩡해요. 전등갓만 바꾸려면 어느 번호로 주문할까요?',
    ),
    (
        'I need a private booth for a phone call. The coworking space assigns "{drop}" to a shared desk and "{use}" to a soundproof booth. Which space number should I book?',
        '혼자 전화할 방음 부스를 예약하고 싶어요. 공유 사무실에서 "{drop}" 번호는 공용 책상에, "{use}" 번호는 방음 부스에 배정합니다. 몇 번을 예약할까요?',
    ),
    (
        'At the riverside crossing the sensor counts pedestrians in "{use}" and cyclists in "{drop}" every hour. How many people crossed on foot?',
        '강변 건널목의 센서는 매시간 보행자 수를 "{use}" 칸에, 자전거로 건넌 사람 수를 "{drop}" 칸에 기록합니다. 걸어서 건넌 사람은 몇 명인가요?',
    ),
    (
        'When can I pick up my new textbooks? The school notice lists the date for returning old books beside "{drop}" and the date for collecting new books beside "{use}" on the calendar.',
        '새 교과서는 언제 받을 수 있나요? 학교 일정표의 "{drop}" 표시 옆에는 헌 교과서를 반납하는 날이, "{use}" 표시 옆에는 새 교과서를 받는 날이 나옵니다.',
    ),
    (
        'The jam maker stamps the production date in the box marked "{use}" and the batch number in the box marked "{drop}" on every jar. Tell me the date this jar was made.',
        '잼 공장에서는 병마다 "{use}" 칸에 제조일을, "{drop}" 칸에 제조 로트 번호를 찍습니다. 이 병에 든 잼을 만든 날짜를 알려 주세요.',
    ),
    (
        'Which output should I choose to listen through headphones? The mixing console routes "{use}" to the headphones and "{drop}" to the studio speakers.',
        '헤드폰으로 들으려면 어느 출력을 골라야 할까요? 믹싱 콘솔에서 "{use}" 출력은 헤드폰으로, "{drop}" 출력은 작업실 스피커로 연결됩니다.',
    ),
    (
        'The ice rink assigns locker rooms by sport. The room listed under "{drop}" is for hockey and the one under "{use}" is for figure skating. I have a figure skating lesson. Where should I change?',
        '빙상장에서는 종목별로 탈의실을 배정합니다. "{drop}" 쪽 탈의실은 아이스하키용이고 "{use}" 쪽 탈의실은 피겨스케이팅용입니다. 피겨 수업을 들으려면 어디에서 옷을 갈아입을까요?',
    ),
    (
        'How many minutes does the film itself run? The cinema app shows the length of the trailers in "{drop}" and the running time of the feature in "{use}" for this screening.',
        '영화 본편만 몇 분인가요? 이번 상영 안내 화면의 "{drop}" 항목은 예고편 길이를, "{use}" 항목은 본편 상영 시간을 나타냅니다.',
    ),
    (
        'At the archery range, the instructor assigned the target under "{use}" to our group and the target under "{drop}" to the next group. Give our target number.',
        '양궁장에서 강사가 "{use}" 쪽 과녁을 우리 조에, "{drop}" 쪽 과녁을 다음 조에 배정했습니다. 우리 조가 쓸 과녁 번호를 알려 주세요.',
    ),
    (
        'How far have we driven since we reset the counter? The dashboard shows the trip distance beside "{use}" and the total distance since the car was new beside "{drop}" in kilometers.',
        '구간 거리계를 초기화한 뒤 몇 킬로미터를 달렸나요? "{use}" 표시 옆은 초기화 이후의 구간 거리이고 "{drop}" 표시 옆은 출고 이후 누적 주행 거리입니다.',
    ),
    (
        'The camera shop keeps the serial number of the camera body under "{drop}" and that of the lens under "{use}" in its inventory. Give the serial number engraved on the lens.',
        '카메라 매장의 재고 장부에서 본체 일련번호는 "{drop}" 항목에, 렌즈 일련번호는 "{use}" 항목에 있습니다. 렌즈에 새겨진 일련번호를 답하세요.',
    ),
    (
        'The lost property office sends people collecting found items to the counter marked "{use}" and people handing in items to the counter marked "{drop}" in the lobby. I came to reclaim my umbrella. Where do I go?',
        '분실물 센터 로비의 "{use}" 창구에서는 주인이 물건을 찾아가고 "{drop}" 창구에서는 주운 물건을 맡깁니다. 잃어버린 우산을 돌려받으러 왔어요. 어느 창구로 갈까요?',
    ),
    (
        'Which plan delivers a vegetable box every week? The farm offers a monthly delivery plan under "{drop}" and a weekly delivery plan under "{use}" on the signup form.',
        '채소 꾸러미를 매주 받으려면 어떤 상품을 고르면 될까요? 농장 신청서에서 "{drop}" 항목은 한 달에 한 번, "{use}" 항목은 일주일에 한 번 배송하는 상품입니다.',
    ),
    (
        'The board game inventory lists the number of dice beside "{drop}" and the number of wooden tokens beside "{use}" on the box. How many wooden tokens should be in the box?',
        '보드게임 상자의 구성품 목록에서 "{drop}" 표시 옆은 주사위 개수이고 "{use}" 표시 옆은 나무 토큰 개수입니다. 상자에 나무 토큰이 몇 개 들어 있어야 하나요?',
    ),
    (
        'Which value sets the strength of the vibration? The settings menu stores vibration intensity in "{use}" and speaker volume in "{drop}" for the controller.',
        '게임 패드가 얼마나 세게 진동할지 정하는 값이 무엇인가요? 패드 설정 메뉴에서 진동 강도는 "{use}" 항목에, 스피커 음량은 "{drop}" 항목에 저장합니다.',
    ),
)
