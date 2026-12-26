"""R7581. Independent aliases and bilingual tasks for selecting one of two sources."""

ALIASES = (
    ("Caju", "Yupi"),
    ("Tujo", "Majo"),
    ("Zibo", "Ropu"),
    ("Puge", "Bebo"),
    ("Daku", "Kizo"),
    ("Nane", "Hevo"),
    ("Fobi", "Tunu"),
    ("Bava", "Nofu"),
    ("Reta", "Fije"),
    ("Yete", "Bage"),
    ("Heju", "Jobi"),
    ("Punu", "Hozi"),
    ("Fugo", "Jege"),
    ("Reja", "Pufa"),
    ("Kudi", "Wuku"),
    ("Difu", "Yima"),
    ("Toji", "Kedo"),
    ("Tuvi", "Dozi"),
    ("Fano", "Nuga"),
    ("Homa", "Dimi"),
    ("Legu", "Dode"),
    ("Yeve", "Gezo"),
    ("Bazu", "Vugi"),
    ("Reku", "Zemo"),
    ("Rike", "Giji"),
    ("Tizu", "Vupo"),
    ("Zedu", "Hiju"),
    ("Yofu", "Moje"),
    ("Luje", "Kipa"),
    ("Fele", "Guve"),
    ("Jola", "Fana"),
    ("Wazo", "Lebi"),
)

TEMPLATES = (
    (
        'I want to engrave the inside of a ring. The jeweler lists the character limit for the inner band under "{use}" and for the outer band under "{drop}" on the design form. How many characters will fit?',
        '반지 안쪽에 글을 새기려고 해요. 세공사가 주문서에 안쪽의 최대 글자 수는 "{use}" 칸에, 바깥쪽의 최대 글자 수는 "{drop}" 칸에 적어 두었습니다. 몇 글자까지 새길 수 있나요?',
    ),
    (
        'On the internet speed test, "{use}" measures uploads and "{drop}" measures downloads. Which speed describes sending a video from my computer to the server?',
        '인터넷 속도 측정 화면에서 "{use}" 항목은 업로드, "{drop}" 항목은 다운로드를 나타냅니다. 제 컴퓨터에서 서버로 동영상을 보낼 때의 속도를 알려 주세요.',
    ),
    (
        'The knitting chart shows the number of stitches across in "{use}" and the number of rows down in "{drop}" for a sample square. How many stitches should I cast on for that square?',
        '뜨개 도안에서 시험용 정사각형의 가로 코 수는 "{use}" 칸에, 세로 단 수는 "{drop}" 칸에 적혀 있습니다. 처음에 몇 코를 잡아야 하나요?',
    ),
    (
        'What time will my bus get to this stop? The timetable shows the arrival time under "{use}" and the departure time under "{drop}" for each bus.',
        '제가 탈 버스가 이 정류장에 언제 도착하나요? 시간표에서 버스가 들어오는 시각은 "{use}" 항목에, 떠나는 시각은 "{drop}" 항목에 있습니다.',
    ),
    (
        'What is the page limit for a short comic? The contest rules give the limit for short comics in section "{use}" and the limit for long comics in section "{drop}" of the entry guide.',
        '단편 만화는 최대 몇 쪽까지 응모할 수 있나요? 공모전 안내서의 "{use}" 항목은 단편 만화, "{drop}" 항목은 장편 만화의 분량 제한을 다룹니다.',
    ),
    (
        'At the beach kiosk, the code from "{use}" rents a sun umbrella and the code from "{drop}" rents a deck chair. I brought a chair and only need shade. Which code should I enter?',
        '해변 대여 기기에서 "{use}" 쪽 코드는 파라솔 대여용이고 "{drop}" 쪽 코드는 접이식 의자 대여용입니다. 의자는 가져왔고 햇볕을 가릴 파라솔만 필요합니다. 어떤 코드를 입력할까요?',
    ),
    (
        'The tea farm records the spring harvest date in "{use}" and the summer harvest date in "{drop}" every year. When were the spring leaves picked this year?',
        '차 농장에서는 해마다 봄 수확일을 "{use}" 칸에, 여름 수확일을 "{drop}" 칸에 적어 둡니다. 올해 봄에 찻잎을 딴 날은 언제인가요?',
    ),
    (
        'Which entrance can I use with my annual pass? At the zoo, "{use}" marks the gate for annual pass holders and "{drop}" marks the gate for visitors with day tickets.',
        '동물원 연간 회원권은 어느 입구에서 쓸 수 있나요? 안내도에서 "{use}" 표시는 연간 회원 전용 입구에, "{drop}" 표시는 당일권 전용 입구에 붙어 있습니다.',
    ),
    (
        'The curtain maker quotes a price for the fabric under "{drop}" and a separate charge for installation under "{use}" on the estimate. How much will it cost just to hang the curtains?',
        '커튼 견적서에서 "{drop}" 항목에는 원단 값이, "{use}" 항목에는 별도의 설치비가 적혀 있습니다. 커튼을 달아 주는 비용만 얼마인가요?',
    ),
    (
        'How many stamps do I need for a postcard? The post office chart gives the number for a letter under "{drop}" and for a postcard under "{use}" for the same destination.',
        '엽서에 우표를 몇 장 붙여야 하나요? 우체국 안내표를 보면 같은 곳으로 보낼 때 편지에 필요한 우표 수는 "{drop}" 칸에, 엽서에 필요한 수는 "{use}" 칸에 나옵니다.',
    ),
    (
        'I signed up to learn how to make candles. On the workshop board, "{drop}" lists the session for soap making and "{use}" lists the session for candle making. Which session should I attend?',
        '양초 만드는 법을 배우려고 신청했어요. 공방 게시판에 비누 만들기 수업은 "{drop}" 항목에, 양초 만들기 수업은 "{use}" 항목에 나와 있어요. 어느 수업에 가면 될까요?',
    ),
    (
        'The auction house lists the number of paintings sold under "{drop}" and the number left unsold under "{use}" in its catalog. How many paintings found no buyer?',
        '경매 회사의 집계표에서 "{drop}" 항목은 낙찰된 그림 수이고 "{use}" 항목은 유찰된 그림 수입니다. 주인을 찾지 못한 그림은 몇 점인가요?',
    ),
    (
        'How long is the intermission? The concert program gives the duration of the opening piece beside "{drop}" and the length of the break beside "{use}" in minutes.',
        '공연 중 쉬는 시간은 몇 분인가요? 음악회 순서표에서 "{drop}" 표시 옆에는 첫 곡의 연주 시간이, "{use}" 표시 옆에는 중간 휴식 시간이 분 단위로 나옵니다.',
    ),
    (
        'The local mill packs flour in two sizes. It uses the label code from "{drop}" for the large sack and the one from "{use}" for the small bag. Give the label code for the smaller size.',
        '제분소에서는 밀가루를 큰 포대에 담을 때 "{drop}" 쪽 라벨을, 작은 봉지에 담을 때 "{use}" 쪽 라벨을 붙입니다. 소포장용 라벨 코드를 알려 주세요.',
    ),
    (
        'The park survey counts trees planted this spring in "{drop}" and trees planted last autumn in "{use}" on each plot. How many trees went in last autumn?',
        '공원 조사표에서 구역별로 올봄에 심은 나무 수는 "{drop}" 항목에, 지난가을에 심은 나무 수는 "{use}" 항목에 기록합니다. 지난가을에 심은 나무는 몇 그루인가요?',
    ),
    (
        'I am making a paper crane. Which diagram should I follow? The origami booklet lists the diagram for a boat under "{drop}" and the diagram for a crane under "{use}" in the index.',
        '종이학을 접으려면 어떤 도안을 따라가면 될까요? 종이접기 책 목차에서 종이배 도안은 "{drop}" 항목에, 종이학 도안은 "{use}" 항목에 나옵니다.',
    ),
)
