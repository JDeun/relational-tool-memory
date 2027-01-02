"""Original English and Korean object pairs with corresponding everyday uses.

The first eight pairs are for calibration. The remaining thirty-two are held out.
Within each language, the two names precede the two uses in the same order.
"""

ITEMS = (
    # Calibration
    (
        ("umbrella", "toaster", "stay dry in the rain", "brown slices of bread"),
        ("우산", "토스터", "비를 피하기", "식빵을 노릇하게 굽기"),
    ),
    (
        ("pillow", "bicycle", "rest your head in bed", "pedal to school"),
        ("베개", "자전거", "잠잘 때 머리를 받치기", "페달을 밟아 등교하기"),
    ),
    (
        ("toothbrush", "binoculars", "clean your teeth", "watch distant birds"),
        ("칫솔", "쌍안경", "이를 닦기", "멀리 있는 새를 관찰하기"),
    ),
    (
        ("envelope", "saucepan", "enclose a letter", "heat up soup"),
        ("봉투", "냄비", "편지를 담기", "국을 데우기"),
    ),
    (
        ("flashlight", "violin", "light a dark path", "play a melody with a bow"),
        ("손전등", "바이올린", "어두운 길을 비추기", "활로 선율을 연주하기"),
    ),
    (
        ("comb", "suitcase", "untangle your hair", "pack clothes for a trip"),
        ("빗", "여행 가방", "엉킨 머리카락을 풀기", "떠나기 전에 옷을 챙기기"),
    ),
    (
        ("eraser", "kettle", "remove pencil marks", "boil water for tea"),
        ("지우개", "주전자", "연필 자국을 없애기", "차를 마실 물을 끓이기"),
    ),
    (
        ("wristwatch", "broom", "check the time", "sweep the floor"),
        ("손목시계", "빗자루", "시각을 확인하기", "바닥을 쓸기"),
    ),
    # Held out
    (
        ("ruler", "wool socks", "draw a straight line", "keep your feet warm"),
        ("자", "털양말", "직선을 긋기", "발을 따뜻하게 하기"),
    ),
    (
        ("mirror", "ladle", "see your reflection", "scoop soup into bowls"),
        ("거울", "국자", "자기 모습을 보기", "그릇에 국을 떠 담기"),
    ),
    (
        ("alarm clock", "backpack", "wake up on time", "carry books on your shoulders"),
        ("알람 시계", "배낭", "제시간에 일어나기", "책을 등에 메고 다니기"),
    ),
    (
        (
            "watering can",
            "headphones",
            "moisten the soil in a pot",
            "listen to music privately",
        ),
        ("물뿌리개", "헤드폰", "화분의 흙을 적시기", "혼자만 음악을 듣기"),
    ),
    (
        ("needle", "camera", "mend a torn seam", "take a group photo"),
        ("바늘", "카메라", "터진 솔기를 꿰매기", "단체 사진을 찍기"),
    ),
    (
        ("bookmark", "refrigerator", "save your place in a novel", "keep milk cold"),
        ("책갈피", "냉장고", "소설을 읽던 곳에 표시하기", "우유를 차갑게 보관하기"),
    ),
    (
        ("whisk", "sunglasses", "beat eggs", "shield your eyes from glare"),
        ("거품기", "선글라스", "달걀을 풀기", "눈부심을 줄이기"),
    ),
    (
        ("soap", "piano", "wash your hands", "play chords on the keys"),
        ("비누", "피아노", "손을 씻기", "건반으로 화음을 연주하기"),
    ),
    (
        (
            "telescope",
            "clothes hanger",
            "observe distant planets",
            "store a jacket in a closet",
        ),
        ("망원경", "옷걸이", "먼 행성을 관찰하기", "재킷을 옷장에 보관하기"),
    ),
    (
        ("keyboard", "rolling pin", "type a message", "flatten dough"),
        ("키보드", "밀대", "메시지를 입력하기", "반죽을 납작하게 밀기"),
    ),
    (
        (
            "electric fan",
            "magnifying glass",
            "create a breeze indoors",
            "read tiny print",
        ),
        ("선풍기", "돋보기", "방 안에 바람을 일으키기", "작은 글씨를 읽기"),
    ),
    (
        (
            "shopping cart",
            "paintbrush",
            "wheel groceries to the till",
            "apply color to a canvas",
        ),
        ("쇼핑 카트", "붓", "고른 물건을 계산대까지 운반하기", "캔버스에 색을 칠하기"),
    ),
    (
        ("doorbell", "scarf", "announce your arrival", "keep your neck warm"),
        ("초인종", "목도리", "도착을 알리기", "목을 따뜻하게 감싸기"),
    ),
    (
        ("sponge", "stapler", "scrub dishes", "fasten papers together"),
        ("스펀지", "스테이플러", "그릇을 문질러 닦기", "서류를 한데 철하기"),
    ),
    (
        ("blanket", "calculator", "stay warm while sleeping", "add up expenses"),
        ("담요", "계산기", "잠잘 때 몸을 따뜻하게 덮기", "지출액을 더하기"),
    ),
    (
        ("sieve", "drum", "sift flour", "beat out a rhythm"),
        ("체", "북", "밀가루 덩어리를 걸러 내기", "두드려서 박자를 맞추기"),
    ),
    (
        ("zipper", "chessboard", "close a jacket", "set up kings and queens"),
        ("지퍼", "체스판", "재킷 앞을 여미기", "킹과 퀸을 배치하기"),
    ),
    (
        ("earmuffs", "printer", "keep your ears warm", "make a paper copy of a file"),
        ("방한 귀마개", "프린터", "귀를 따뜻하게 감싸기", "문서를 종이에 출력하기"),
    ),
    (
        ("key", "hair dryer", "unlock a door", "blow warm air on damp curls"),
        ("열쇠", "헤어드라이어", "잠긴 문을 열기", "따뜻한 바람으로 머리를 말리기"),
    ),
    (
        ("rain boots", "sketchbook", "walk through puddles", "draw a portrait"),
        ("장화", "스케치북", "물웅덩이를 걸어 지나가기", "초상화를 그리기"),
    ),
    (
        ("chopsticks", "map", "pick up noodles", "find a route to the station"),
        ("젓가락", "지도", "면을 집어 올리기", "역까지 가는 길을 찾기"),
    ),
    (
        ("laundry basket", "microphone", "collect dirty clothes", "record your voice"),
        ("빨래 바구니", "마이크", "입은 옷을 모아 두기", "목소리를 녹음하기"),
    ),
    (
        ("rubber band", "thermos", "bundle pencils together", "keep coffee hot"),
        ("고무줄", "보온병", "연필을 한데 묶기", "커피를 뜨겁게 유지하기"),
    ),
    (
        ("wallet", "rake", "carry cash and cards", "gather fallen leaves"),
        ("지갑", "갈퀴", "현금과 카드를 넣고 다니기", "낙엽을 긁어모으기"),
    ),
    (
        (
            "hammock",
            "measuring cup",
            "nap between two trees",
            "portion out a liter of milk",
        ),
        ("해먹", "계량컵", "나무 두 그루 사이에서 낮잠 자기", "우유 한 리터를 재기"),
    ),
    (
        ("bathtub", "television", "soak in warm water", "watch a news broadcast"),
        ("욕조", "텔레비전", "따뜻한 물에 몸을 담그기", "뉴스 방송을 시청하기"),
    ),
    (
        ("towel", "dice", "dry your hands", "roll for a number"),
        ("수건", "주사위", "손의 물기를 닦기", "굴려서 숫자를 정하기"),
    ),
    (
        (
            "oven mitt",
            "desk lamp",
            "hold a hot baking tray",
            "light up your study area",
        ),
        ("오븐 장갑", "스탠드 조명", "뜨거운 철판을 잡기", "공부하는 자리를 밝히기"),
    ),
    (
        ("skateboard", "frying pan", "ride down a ramp", "cook an omelet"),
        ("스케이트보드", "프라이팬", "경사로를 타고 내려가기", "오믈렛을 부치기"),
    ),
    (
        ("ballpoint pen", "guitar", "sign a receipt", "strum a chord"),
        ("볼펜", "기타", "영수증에 서명하기", "줄을 튕겨 화음을 내기"),
    ),
    (
        ("vase", "stopwatch", "display cut flowers", "time a race"),
        ("꽃병", "초시계", "꺾은 꽃을 꽂아 두기", "경주 기록을 재기"),
    ),
    (
        (
            "vacuum cleaner",
            "dish rack",
            "remove dust from carpets",
            "let washed plates drain",
        ),
        (
            "청소기",
            "식기 건조대",
            "카펫의 먼지를 빨아들이기",
            "씻은 접시의 물기를 빼기",
        ),
    ),
)
