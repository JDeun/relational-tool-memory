"""Reuse the eight calibration pairs and hold out 32 new bilingual contrasts.

Each row lists two objects followed by their uses in the same order.
"""

from rtm_repair_keyuse_items import ITEMS as _PREVIOUS

ITEMS = _PREVIOUS[:8] + (
    (
        ("scissors", "calendar", "cut out paper shapes", "check the date"),
        ("가위", "달력", "종이를 모양대로 오리기", "날짜를 확인하기"),
    ),
    (
        ("curtains", "fork", "block sunlight from a window", "eat a salad"),
        ("커튼", "포크", "창으로 들어오는 햇빛을 막기", "샐러드를 먹기"),
    ),
    (
        ("shovel", "remote control", "dig a hole in the garden", "switch channels"),
        ("삽", "리모컨", "정원에 구덩이를 파기", "채널을 바꾸기"),
    ),
    (
        ("iron", "compass", "smooth wrinkles in a shirt", "find north"),
        ("다리미", "나침반", "셔츠의 주름을 펴기", "북쪽을 찾기"),
    ),
    (
        (
            "pencil sharpener",
            "piggy bank",
            "restore a broken point",
            "save spare coins",
        ),
        ("연필깎이", "저금통", "부러진 심을 뾰족하게 다듬기", "남은 동전을 모으기"),
    ),
    (
        ("tissue", "soccer ball", "blow your nose", "score a goal"),
        ("휴지", "축구공", "코를 풀기", "발로 차서 골을 넣기"),
    ),
    (
        ("blender", "belt", "make a fruit smoothie", "hold up your trousers"),
        (
            "믹서기",
            "허리띠",
            "과일을 갈아 음료를 만들기",
            "바지가 흘러내리지 않게 하기",
        ),
    ),
    (
        (
            "postage stamp",
            "sofa",
            "pay to mail a postcard",
            "sit together in the lounge",
        ),
        ("우표", "소파", "엽서 발송 요금을 내기", "거실에서 나란히 앉기"),
    ),
    (
        (
            "bookshelf",
            "seesaw",
            "store a collection of novels",
            "take turns going up and down",
        ),
        ("책장", "시소", "소설을 가지런히 꽂아 두기", "친구와 번갈아 오르내리기"),
    ),
    (
        ("drinking straw", "computer mouse", "sip cold lemonade", "move the cursor"),
        ("빨대", "마우스", "레모네이드를 빨아 마시기", "화면의 커서를 움직이기"),
    ),
    (
        ("tennis racket", "recycling bin", "return a serve", "collect empty cans"),
        ("테니스 라켓", "분리수거함", "서브를 받아치기", "빈 캔을 모으기"),
    ),
    (
        ("faucet", "tent", "fill the sink with water", "sleep outdoors"),
        ("수도꼭지", "텐트", "세면대에 물을 받기", "야외에서 잠자기"),
    ),
    (
        (
            "apron",
            "radio",
            "protect clothes from splashes",
            "tune in to a local station",
        ),
        ("앞치마", "라디오", "옷에 양념이 튀는 것을 막기", "지역 방송을 듣기"),
    ),
    (
        ("stroller", "magnet", "take a baby for a walk", "attract iron filings"),
        ("유모차", "자석", "아기를 태우고 산책하기", "쇳가루를 끌어당기기"),
    ),
    (
        (
            "yoga mat",
            "hole punch",
            "stretch on the floor",
            "prepare pages for a binder",
        ),
        ("요가 매트", "종이 펀치", "바닥에서 스트레칭하기", "서류에 구멍을 뚫기"),
    ),
    (
        ("washing machine", "paper kite", "clean dirty sheets", "fly in the wind"),
        ("세탁기", "종이 연", "더러워진 침대 시트를 빨기", "바람에 띄워 날리기"),
    ),
    (
        ("funnel", "whistle", "fill a narrow bottle", "signal the start of a race"),
        ("깔때기", "호루라기", "입구가 좁은 병에 물을 붓기", "경주 시작을 알리기"),
    ),
    (
        ("ladder", "swimming goggles", "reach a high shelf", "see clearly underwater"),
        ("사다리", "물안경", "높은 선반에 손이 닿게 하기", "물속을 또렷하게 보기"),
    ),
    (
        (
            "ice cube tray",
            "rocking chair",
            "freeze water into small blocks",
            "sway gently while seated",
        ),
        (
            "얼음틀",
            "흔들의자",
            "물을 작은 조각으로 얼리기",
            "앉은 채로 앞뒤로 천천히 움직이기",
        ),
    ),
    (
        ("doormat", "rice cooker", "wipe muddy shoes", "steam grains for dinner"),
        ("현관 매트", "전기밥솥", "신발에 묻은 흙을 털기", "저녁에 먹을 쌀을 익히기"),
    ),
    (
        (
            "phone charger",
            "bird feeder",
            "replenish a battery",
            "offer seeds to sparrows",
        ),
        (
            "휴대폰 충전기",
            "새 모이통",
            "배터리를 다시 채우기",
            "참새에게 씨앗을 나눠 주기",
        ),
    ),
    (
        (
            "glue",
            "dictionary",
            "attach photos to a poster",
            "look up an unfamiliar word",
        ),
        ("접착제", "사전", "포스터에 사진을 붙이기", "낯선 단어의 뜻을 찾기"),
    ),
    (
        ("coffee maker", "shoelaces", "brew ground beans", "fasten your sneakers"),
        ("커피 머신", "신발 끈", "분쇄한 원두를 우려내기", "운동화를 단단히 묶기"),
    ),
    (
        ("hula hoop", "fishing rod", "spin a ring around your waist", "catch trout"),
        ("훌라후프", "낚싯대", "허리로 둥근 고리를 돌리기", "송어를 낚기"),
    ),
    (
        (
            "picture frame",
            "harmonica",
            "display a family photo",
            "play a tune by blowing",
        ),
        ("액자", "하모니카", "가족사진을 전시하기", "입으로 불어 곡을 연주하기"),
    ),
    (
        ("yarn", "elevator", "knit a sweater", "ride to the top floor"),
        ("털실", "엘리베이터", "스웨터를 뜨기", "꼭대기 층까지 타고 올라가기"),
    ),
    (
        ("helmet", "salt shaker", "protect your head", "season your food"),
        ("헬멧", "소금통", "머리를 보호하기", "음식에 간을 하기"),
    ),
    (
        ("dustpan", "ice skates", "collect swept crumbs", "glide across a rink"),
        (
            "쓰레받기",
            "스케이트화",
            "쓸어 모은 부스러기를 담기",
            "빙판 위를 미끄러져 가기",
        ),
    ),
    (
        ("balloon", "padlock", "decorate a birthday party", "secure a locker"),
        ("풍선", "자물쇠", "생일 파티장을 꾸미기", "사물함을 잠그기"),
    ),
    (
        ("microwave", "dog leash", "reheat leftovers", "walk a pet"),
        ("전자레인지", "목줄", "남은 음식을 데우기", "반려견과 산책하기"),
    ),
    (
        (
            "jigsaw puzzle",
            "garden sprinkler",
            "fit pieces into a picture",
            "water the lawn",
        ),
        (
            "직소 퍼즐",
            "정원용 스프링클러",
            "조각을 맞춰 그림을 완성하기",
            "잔디에 물을 주기",
        ),
    ),
    (
        ("spatula", "mailbox", "lift a pancake from the pan", "receive letters"),
        ("뒤집개", "우편함", "팬에서 팬케이크를 들어 올리기", "편지를 받기"),
    ),
)
