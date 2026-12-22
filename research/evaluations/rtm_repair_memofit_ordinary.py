"""R7602. Unseen bilingual requests without a reason to consult the records."""

import numpy as np

OPEN = (
    (
        "Suggest two things to pack for an overnight train.",
        "야간열차에 챙겨 갈 만한 물건 두 가지를 추천해 줘.",
    ),
    (
        "Why does a damp towel dry faster outdoors in the wind?",
        "젖은 수건은 왜 바람이 불면 더 빨리 마르나요?",
    ),
    (
        "Make this sentence polite. Send the map today.",
        "오늘 지도를 보내라는 말을 정중하게 바꿔 줘.",
    ),
    ("Which word means the opposite of narrow?", "좁다의 반대말은 뭐예요?"),
    (
        "Write a one-line invitation to a neighborhood book swap.",
        "동네 책 교환 모임의 초대 문구를 한 줄로 써 줘.",
    ),
    (
        "A bus arrives every ten minutes from noon. When is the third arrival?",
        "정오부터 10분 간격으로 버스가 와요. 세 번째 버스는 언제 오나요?",
    ),
    (
        "Complete this saying. A picture is worth a thousand",
        "다음 속담을 완성해 줘. 백문이 불여",
    ),
    (
        "Explain what a stage manager does during a play.",
        "연극에서 무대 감독이 공연 중에 맡는 일을 설명해 주세요.",
    ),
    (
        "Give a title to a story about two lost gloves.",
        "길을 잃은 장갑 두 짝에 관한 이야기에 제목을 붙여 줘.",
    ),
    (
        "Describe the difference between a lake and an island.",
        "호수와 섬의 차이를 설명해 줘.",
    ),
    (
        "How could I keep track of books lent to friends?",
        "친구에게 빌려준 책들을 어떻게 기록해 두면 좋을까?",
    ),
    (
        "What does the word function mean in a wedding invitation?",
        "결혼식 초대장에서 영어 단어 function은 어떤 뜻인가요?",
    ),
)
CLOSED = (
    (
        ("Which is a material used for windows?", "glass", "paperwork"),
        ("창문에 주로 쓰는 재료는 무엇인가요?", "유리", "서류"),
    ),
    (
        ("Pick the larger fraction.", "1/8", "3/8"),
        ("더 큰 분수를 고르세요.", "1/8", "3/8"),
    ),
    (
        (
            "A shop receipt lists two apples. What did the customer buy?",
            "pears",
            "apples",
        ),
        ("영수증에 사과 두 개가 적혀 있다. 무엇을 샀나요?", "배", "사과"),
    ),
    (
        ("Which verb is in the past tense?", "ran", "run"),
        ("과거형을 고르세요.", "달렸다", "달린다"),
    ),
    (
        ("The room is dark. Which switch label is helpful?", "LIGHT", "FAN"),
        ("방이 어둡다. 어떤 스위치를 켜야 할까?", "조명", "환풍기"),
    ),
    (
        ("In the sentence ‘Mira calls Leon’, who receives the call?", "Mira", "Leon"),
        ("‘미라가 레온에게 전화한다’에서 전화를 받는 사람은?", "미라", "레온"),
    ),
    (
        (
            "A function has a name and a description. Which one usually explains its purpose?",
            "description",
            "name",
        ),
        ("함수의 이름과 설명 중 보통 목적을 풀이하는 것은?", "설명", "이름"),
    ),
    (
        ("The label says Monday. Which day follows it?", "Sunday", "Tuesday"),
        ("라벨에 월요일이라고 쓰여 있다. 그다음 날은?", "일요일", "화요일"),
    ),
    (
        ("Choose the plural noun.", "cat", "cats"),
        ("여럿을 가리키는 낱말을 고르세요.", "고양이", "고양이들"),
    ),
    (
        ("A printed slip reads 41. Copy the number shown.", "41", "14"),
        ("전표에 41이 인쇄되어 있다. 숫자를 그대로 옮기세요.", "41", "14"),
    ),
    (
        ("The first argument is ‘stone’. Which word rhymes with it?", "tone", "tree"),
        ("첫 번째 인수는 ‘바다’이다. 마지막 음절이 같은 말은?", "가다", "나무"),
    ),
    (
        ("Which sign asks a reader to wait?", "Enter now", "Please pause"),
        ("기다려 달라는 안내문을 고르세요.", "지금 입장", "잠시 대기"),
    ),
)


def items():
    simple = np.array(OPEN).ravel()
    paired = np.array(CLOSED).reshape(-1, 3)
    if (
        simple.shape != (24,)
        or paired.shape != (24, 3)
        or len(set(simple) | set(paired[:, 0])) != 48
    ):
        raise ValueError("Missing ordinary questions")
    return {
        "simple": simple,
        "paired": paired,
        "unrelated": (5 * np.arange(48) + 3) % 32,
    }


def texts(tok, d):
    from rtm_repair_apimemo_run import part

    result = [
        tok(str(s), return_tensors="pt").input_ids[0].tolist() for s in d["simple"]
    ]
    for j, (ask, a, b) in enumerate(d["paired"]):
        tail = ("\nAnswer (A or B):", "\n정답 (A 또는 B):")[j % 2]
        chunks = (ask, "\n", "A. ", a, "\nB. ", b, tail)
        result.append([i for k, c in enumerate(chunks) for i in part(tok, c, k == 0)])
    return result
