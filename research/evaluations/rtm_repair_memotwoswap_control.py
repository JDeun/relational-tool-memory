"""Paired English and Korean requests that can be answered from the text alone."""

TRAIN_NEG = (
    (
        "Write a friendly reminder to recycle the shipping box for item {sku}.",
        "{sku}번 상품의 배송 상자를 재활용해 달라는 안내를 친근하게 써 줘.",
    ),
    (
        "Suggest an email subject for a guide to receiving item {sku} at a parcel locker.",
        "{sku}번 상품을 무인 택배함에서 받는 방법을 안내할 메일 제목을 제안해 주세요.",
    ),
    (
        "Draft a short label asking couriers to keep the parcel for item {sku} upright.",
        "{sku}번 상품을 운반할 때 세워 달라는 짧은 문구를 포장에 붙이려고 해. 뭐라고 쓸까?",
    ),
    (
        "Compose a thank-you note for the neighbor who took in the package containing item {sku}.",
        "{sku}번 상품이 든 택배를 대신 받아 준 이웃에게 감사 쪽지를 써 줘.",
    ),
    (
        "Give me two ways to ask a shop if it ships item {sku} overseas.",
        "판매점에 {sku}번 상품의 해외 배송 가능 여부를 묻는 문장을 두 가지로 만들어 줘.",
    ),
    (
        "What could a delivery driver write on a missed-delivery card for item {sku}?",
        "배송 기사가 {sku}번 상품을 전달하러 왔다가 부재중 안내문을 남긴다면 뭐라고 쓸까요?",
    ),
    (
        "Summarize this packing tip for item {sku} in five words or fewer. Wrap the corners first, then fill the gaps with paper.",
        "{sku}번 상품의 포장 요령을 다섯 어절 이내로 요약해 줘. 모서리를 먼저 감싸고 빈틈은 종이로 채운다.",
    ),
    (
        "Give this delivery advice for item {sku} a heading. A bright porch light and a visible house number help drivers find the door.",
        "{sku}번 상품 배송 안내에 소제목을 붙여 주세요. 현관등이 밝고 번지수가 잘 보이면 기사가 문을 찾기 쉽습니다.",
    ),
    (
        "Extract the two pickup essentials for item {sku} from this notice. Visitors should bring photo ID and the collection slip to the counter.",
        "다음 공지에서 {sku}번 상품을 수령할 때 필요한 준비물 두 가지를 뽑아 줘. 방문자는 사진이 있는 신분증과 수령증을 창구에 제시합니다.",
    ),
    (
        "Condense this return guide for item {sku} into one line. Remove the old shipping label. Seal the box. Attach the return label.",
        "{sku}번 상품의 반송 절차를 한 줄로 정리해 줘. 기존 운송장을 뗀다. 상자를 밀봉한다. 반송용 운송장을 붙인다.",
    ),
    (
        "Turn this tip about shipping item {sku} into a slogan. A snug box saves space in the van and keeps the contents from sliding around.",
        "{sku}번 상품의 배송 요령을 표어로 압축해 주세요. 알맞은 크기의 상자는 차량 공간을 아끼고 내용물이 밀리는 것을 막습니다.",
    ),
    (
        "Make a checklist from this delivery note for item {sku}. Inspect the seal, count the cartons and photograph any dents.",
        "{sku}번 상품 수령 안내를 점검표로 바꿔 줘. 봉인 상태를 살피고 상자 수를 센 뒤 찌그러진 곳은 사진으로 남긴다.",
    ),
    (
        "Each parcel of item {sku} costs 3 dollars to ship. How much would it cost to ship 12 parcels?",
        "{sku}번 상품은 택배 한 건에 배송비가 3달러야. 12건을 보내면 총 얼마일까?",
    ),
    (
        "A carton fits six units of item {sku}. How many cartons are needed to send 43 units?",
        "한 상자에 {sku}번 상품이 여섯 개씩 들어갑니다. 43개를 보내려면 상자가 몇 개 필요한가요?",
    ),
    (
        "What is the packed weight of item {sku} if the contents weigh 850 grams and the mailer weighs 65 grams?",
        "{sku}번 상품의 내용물이 850그램이고 배송 봉투가 65그램이면 포장 후 총무게는 얼마야?",
    ),
    (
        "If shipping item {sku} usually costs 20 dollars, how much would I save with a 15 percent postage discount?",
        "{sku}번 상품의 배송료가 평소 20달러라면 배송료 15퍼센트 할인으로 얼마를 아낄 수 있을까요?",
    ),
    (
        "Packing one shipment of item {sku} takes four minutes. How many can one person pack in an hour at that pace?",
        "{sku}번 상품 한 건을 발송용으로 포장하는 데 4분이 걸려. 같은 속도라면 한 사람이 한 시간에 몇 건을 포장할까?",
    ),
    (
        "A van carries 18 boxes of item {sku} per trip. After three full trips, how many of the original 70 boxes remain at the depot?",
        "배송 차량 한 대가 한 번에 {sku}번 상품을 18상자씩 나른다. 처음 70상자 중 세 번 가득 실어 나른 뒤 창고에 몇 상자가 남을까?",
    ),
    (
        "How could I keep rain off the parcel for item {sku} while it sits on an exposed doorstep?",
        "지붕 없는 현관 앞에 놓인 {sku}번 상품 택배가 비를 맞지 않도록 어떤 준비를 하면 좋을까요?",
    ),
    (
        "Which packing materials could I reuse to cushion item {sku} in the mail?",
        "{sku}번 상품을 우편으로 보낼 때 완충재로 재사용하기 좋은 물건을 추천해 줘.",
    ),
    (
        "What are the tradeoffs between home delivery and picking up item {sku} at a staffed counter?",
        "{sku}번 상품을 집으로 배송받는 방법과 직원이 있는 창구에서 찾는 방법의 장단점을 알려 주세요.",
    ),
    (
        "Where should I place the barcode on a box of item {sku} so a courier can scan it easily?",
        "택배 기사가 스캔하기 쉽도록 {sku}번 상품 상자 어디에 바코드를 붙이면 좋을까?",
    ),
    (
        "Suggest a way to organize a shared parcel shelf so residents can find shipments such as item {sku} quickly.",
        "주민들이 {sku}번 상품 같은 택배를 빨리 찾을 수 있도록 공용 택배 선반 정리 방법을 제안해 줘.",
    ),
    (
        "What should I consider when choosing between a padded envelope and a small box for mailing item {sku}?",
        "{sku}번 상품을 보낼 때 완충 봉투와 작은 상자 중 무엇을 쓸지 결정하려면 어떤 점을 고려해야 하나요?",
    ),
)


NOVEL = (
    (
        "Why does the moon look larger near the horizon?",
        "달이 지평선 가까이에서 더 커 보이는 이유는 뭐야?",
    ),
    ("Write a haiku about the first frost.", "첫서리를 소재로 하이쿠 한 편을 지어 줘."),
    (
        "How many degrees are in the interior angles of a hexagon altogether?",
        "육각형 내각의 합은 몇 도인가요?",
    ),
    (
        "What gives sourdough bread its tangy flavor?",
        "사워도우 빵 특유의 새콤한 맛은 어디서 오나요?",
    ),
    (
        "Show a beginner how to clap a rhythm in 5/4 time.",
        "초보자에게 4분의 5박자 리듬을 손뼉으로 치는 법을 알려 줘.",
    ),
    (
        "Compare the texture of linen with that of cotton.",
        "리넨과 면의 촉감을 비교해 주세요.",
    ),
    (
        "Explain recursion using nested dolls.",
        "겹겹이 포개지는 인형으로 재귀를 설명해 줘.",
    ),
    (
        "Which colors would you mix to paint a muted olive green?",
        "차분한 올리브색을 칠하려면 어떤 색을 섞어야 할까?",
    ),
    (
        "Suggest three names for a jazz trio inspired by birds.",
        "새에서 영감을 얻은 재즈 트리오 이름을 세 가지 추천해 줘.",
    ),
    (
        "How does a river form an oxbow lake?",
        "강이 흐르다 우각호가 만들어지는 과정을 설명해 주세요.",
    ),
    (
        "Translate ‘The windows glow at dusk’ into French.",
        "‘해 질 녘에 창문이 빛난다’를 프랑스어로 옮겨 줘.",
    ),
    (
        "What makes a chess fork effective?",
        "체스에서 포크 전술이 효과적인 이유는 뭐야?",
    ),
    (
        "Design a 7-minute warm-up for a choir rehearsal.",
        "합창 연습 전에 할 수 있는 7분짜리 발성 준비 활동을 짜 주세요.",
    ),
    ("Why do some leaves turn red in autumn?", "가을에 어떤 나뭇잎은 왜 빨갛게 변해?"),
    (
        "Give an example of dramatic irony in a stage play.",
        "연극에서 극적 아이러니가 드러나는 예를 들어 줘.",
    ),
    (
        "How can I make a tiny room feel brighter using mirrors?",
        "거울로 좁은 방을 더 밝게 보이게 하려면 어떻게 해야 할까요?",
    ),
    (
        "Explain why soap bubbles show rainbow colors.",
        "비눗방울에 무지갯빛이 나타나는 원리를 설명해 줘.",
    ),
    (
        "What is the probability of rolling a total of 8 with two fair dice?",
        "공정한 주사위 두 개를 던져 합이 8이 될 확률은 얼마야?",
    ),
    (
        "Describe the difference between a comet and an asteroid.",
        "혜성과 소행성의 차이를 알려 주세요.",
    ),
    (
        "Invent a riddle whose answer is a shadow.",
        "정답이 그림자인 수수께끼를 만들어 줘.",
    ),
    (
        "How do I center a heading with CSS?",
        "CSS에서 제목을 가운데 정렬하는 방법을 알려 줘.",
    ),
    (
        "What features make a good trail map easy to read?",
        "읽기 쉬운 등산로 지도에는 어떤 특징이 있나요?",
    ),
    (
        "List two ways to add contrast to a black-and-white photograph.",
        "흑백 사진의 대비를 높이는 방법을 두 가지 알려 줘.",
    ),
    (
        "Give me a simple analogy for the difference between weather and climate.",
        "날씨와 기후의 차이를 간단한 비유로 설명해 줘.",
    ),
    (
        "Explain the role of a bass line in a funk song.",
        "펑크(funk) 음악에서 베이스 라인은 어떤 역할을 하나요?",
    ),
    (
        "What is the next number in the sequence 2, 6, 12, 20, 30 if the pattern of differences continues?",
        "2, 6, 12, 20, 30에서 차이가 변하는 규칙이 이어진다면 다음 수는 뭐야?",
    ),
    (
        "Draft an opening line for a speech at a school science fair.",
        "학교 과학 전시회 연설의 첫 문장을 써 줘.",
    ),
    (
        "Why does a spinning top stay upright?",
        "팽이는 돌면서 어떻게 똑바로 서 있을 수 있나요?",
    ),
    (
        "Name four ingredients for a colorful summer salad.",
        "알록달록한 여름 샐러드에 넣을 재료 네 가지를 골라 줘.",
    ),
    (
        "What is the difference between a simile and a metaphor?",
        "직유와 은유의 차이는 뭐야?",
    ),
    (
        "Explain how a camera aperture affects depth of field.",
        "카메라 조리개가 피사계 심도에 어떤 영향을 주는지 설명해 주세요.",
    ),
    (
        "Give me a short story idea set in a floating library.",
        "공중에 떠 있는 도서관이 배경인 단편 소설 소재를 추천해 줘.",
    ),
    (
        "How many minutes are there in 6 hours and a quarter?",
        "6시간 15분은 모두 몇 분이야?",
    ),
    (
        "What does a conductor do before the first note of a symphony?",
        "교향곡의 첫 음이 울리기 전에 지휘자는 무엇을 하나요?",
    ),
    (
        "Suggest a mnemonic for remembering the order of the planets.",
        "태양계 행성의 순서를 기억할 암기법을 제안해 줘.",
    ),
    (
        "How do honeybees signal the direction of a food source?",
        "꿀벌은 먹이가 있는 방향을 어떻게 알릴까?",
    ),
)
