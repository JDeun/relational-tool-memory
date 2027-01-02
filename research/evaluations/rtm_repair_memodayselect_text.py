"""Bilingual policies with a limited budget to compare the two role assignments."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Maeuljae", "Byeolnaru"),
        ("마을재", "별나루"),
        "For flutes bound for {keep}, our pledge to each musician stands. In {normal}, the supplier's usual schedule now supersedes those pledges. How many days should we quote for a flute to {target}?",
        "{keep}행 플루트는 연주자마다 약속한 배송 기간을 지킵니다. {normal}행은 이제 그 약속 대신 공급사의 통상 일정을 따릅니다. {target}행 플루트는 며칠로 안내할까요?",
    ),
    (
        ("Geumgangdeul", "Noeulchae"),
        ("금강들", "노을채"),
        "Customers in {normal} get the supplier's regular delivery time for ink. Do not cancel individual shipping guarantees for {keep}. How many days until ink arrives in {target}?",
        "{normal}행 잉크에는 공급사의 일반 배송 기간을 적용하세요. {keep}행은 고객별 배송 보장을 취소하지 마세요. {target}까지 잉크를 보내면 며칠이 걸리나요?",
    ),
    (
        ("Dallimwon", "Kkotsaemgol"),
        ("달림원", "꽃샘골"),
        "The new supplier timetable covers {normal} orders for garden hoses. For {keep}, we still owe each gardener the delivery time we agreed on. Estimate delivery days for a hose to {target}.",
        "{normal}행 정원용 호스에는 공급사의 새 표준 일정을 적용합니다. {keep}행은 정원사와 개별 합의한 배송 기간을 지켜야 합니다. {target}행 호스의 배송 일수는 얼마인가요?",
    ),
    (
        ("Pureunseom", "Gureumsup"),
        ("푸른섬", "구름숲"),
        "On {keep} shipments of binoculars, use the time agreed with the buyer. On {normal} shipments, that deal has lapsed and the supplier's default applies. How long in days to {target}?",
        "{keep}행 쌍안경은 구매자와 합의한 배송 기간을 쓰세요. {normal}행은 합의가 만료되어 공급사 기본 기간을 씁니다. {target}까지 쌍안경을 배송하려면 며칠이 걸리나요?",
    ),
    (
        ("Yeondubat", "Saebyeokgil"),
        ("연두밭", "새벽길"),
        "For a hammock going to {normal}, quote the supplier's usual time even if the order says otherwise. For {keep}, follow the individual agreement. Give the number of days to {target}.",
        "{normal}행 해먹은 주문서와 달라도 공급사의 일반 배송 기간으로 안내하세요. {keep}행은 개별 약정을 따르세요. {target}행 해먹은 배송에 며칠이 필요한가요?",
    ),
    (
        ("Moranwon", "Durejae"),
        ("모란원", "두레재"),
        "Each {keep} cheese order retains its own delivery guarantee. The dairy now uses its standard schedule for all {normal} orders. How many days until the cheese reaches {target}?",
        "{keep}행 치즈는 주문별로 보장한 배송 기간이 그대로 유효합니다. 납품 업체는 이제 {normal}행에 모두 표준 일정을 씁니다. {target}에 치즈가 도착하기까지 며칠이 걸릴까요?",
    ),
    (
        ("Byeolmaegol", "Sujeongdam"),
        ("별매골", "수정담"),
        "The supplier's default does not override the delivery promise on a {keep} kettle order. It replaces the promise for {normal}. Quote transit days for a kettle sent to {target}.",
        "{keep}행 주전자는 공급사 기본 일정보다 주문별 배송 약속이 우선합니다. {normal}행은 그 약속 대신 공급사 기본 일정을 적용합니다. {target}행 주전자는 며칠로 안내하나요?",
    ),
    (
        ("Saeuljae", "Hanbitdeul"),
        ("새울재", "한빛들"),
        "A change for {normal} means that the supplier's standard delivery time now applies to yarn. For {keep}, keep each knitter's original terms. How many days for yarn bound for {target}?",
        "{normal}행 실은 규정이 바뀌어 공급사의 표준 배송 기간을 적용합니다. {keep}행은 고객마다 처음 약속한 기간을 지킵니다. {target}행 실의 배송 기간은 며칠인가요?",
    ),
    (
        ("Gaeulmot", "Biyeonjae"),
        ("가을못", "비연재"),
        "Our branch in {normal} has stopped offering special times on coolers and uses the regular supplier schedule. In {keep} each order's guarantee stands. How many days to send a cooler to {target}?",
        "{normal}행 아이스박스는 특별 배송 약정을 폐지하고 공급사의 통상 일정을 따릅니다. {keep}행은 주문별 보장이 유효합니다. {target}까지 아이스박스를 보내려면 며칠이 필요할까요?",
    ),
    (
        ("Yeonkkotgil", "Deulsaemjae"),
        ("연꽃길", "들샘재"),
        "Restore the individual shipping commitments on {keep} orders for drums. Leave {normal} on the supplier's ordinary schedule. What delivery time in days goes on a drum invoice for {target}?",
        "{keep}행 북은 주문별 배송 약정을 복원하세요. {normal}행은 공급사의 통상 일정을 유지하세요. {target}행 북의 송장에는 배송 기간을 며칠로 적을까요?",
    ),
    (
        ("Geumbitseom", "Solnara"),
        ("금빛섬", "솔나라"),
        "A {normal} buyer of a compass can no longer claim an individual delivery time. Quote the supplier's standard. Honor the original promise for {keep}. How many days to ship a compass to {target}?",
        "{normal}행 나침반은 개별 약정이 끝났으니 공급사 표준 기간으로 안내하세요. {keep}행은 처음 한 약속을 지키세요. {target}행 나침반은 며칠 만에 도착할까요?",
    ),
    (
        ("Danpungwon", "Jingorae"),
        ("단풍원", "진고래"),
        "When shipping scarves to {keep}, look up the time promised on that order. When shipping to {normal}, use the supplier's routine timetable. How many days should a scarf take to reach {target}?",
        "{keep}행 목도리는 해당 주문에서 약속한 배송 기간을 확인해 따르세요. {normal}행은 공급사의 통상 일정을 쓰세요. {target}에 목도리가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Mureunggil", "Sancheondam"),
        ("무릉길", "산천담"),
        "For {keep}, the change to standard service leaves each buyer's delivery promise on a fan intact. For {normal}, the supplier's standard replaces it. Predict days for a fan to {target}.",
        "{keep}행 선풍기는 표준 서비스로 전환한 뒤에도 개별 배송 약속을 지킵니다. {normal}행은 그 약속 대신 공급사 표준 기간을 적용합니다. {target}행 선풍기는 며칠이 걸릴까요?",
    ),
    (
        ("Moraedeul", "Dalbitgol"),
        ("모래들", "달빛골"),
        "Use the regular supplier timetable for all bathrobes sent to {normal}. Only {keep} orders still qualify for their individual shipping terms. How many days for a bathrobe to reach {target}?",
        "{normal}행 목욕 가운에는 모두 공급사의 일반 일정을 적용하세요. {keep}행에만 개별 배송 약정이 남아 있습니다. {target}에 목욕 가운을 배송하는 데 며칠 걸리나요?",
    ),
    (
        ("Seulmaejae", "Gounjae"),
        ("슬매재", "고운재"),
        "A revised agreement puts {normal} violin orders on the supplier's default schedule. No revision applies to {keep}, so each musician's promise holds. How many days to deliver a violin to {target}?",
        "약정 개정으로 {normal}행 바이올린은 공급사 기본 일정을 따릅니다. {keep}행은 개정 대상에서 빠져 연주자별 약속이 유효합니다. {target}행 바이올린의 배송 일수는 얼마일까요?",
    ),
    (
        ("Haerangbat", "Nuriwon"),
        ("해랑밭", "누리원"),
        "On {keep} candle orders, the time we promised takes priority over the supplier's schedule. For {normal}, rely on the supplier's standard instead. How long in days for candles to {target}?",
        "{keep}행 양초는 공급사 일정보다 주문마다 약속한 기간이 우선합니다. {normal}행은 공급사 표준 기간을 쓰세요. {target}까지 양초를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Miraejae", "Saeromgol"),
        ("미래재", "새롬골"),
        "For {normal}, our new policy replaces the shipping guarantee on each pillow order with the supplier's usual delivery time. For {keep}, fulfill the guarantee. Estimate days for pillows to {target}.",
        "{normal}행 베개는 새 방침에 따라 주문별 배송 보장 기간을 공급사의 통상 기간으로 바꿉니다. {keep}행은 보장한 기간을 지킵니다. {target}행 베개는 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Eunsolgil", "Hamkkejae"),
        ("은솔길", "함께재"),
        "Even after the sale, each {keep} order for a chess set keeps its promised delivery time. The supplier's normal schedule now governs {normal} orders. Give delivery days for a set to {target}.",
        "행사가 끝나도 {keep}행 체스 세트는 각 주문에서 약속한 배송 기간을 유지합니다. {normal}행은 이제 공급사의 일반 일정에 따릅니다. {target}행 체스 세트는 며칠 뒤에 도착할까요?",
    ),
    (
        ("Bomnalgol", "Iseuldal"),
        ("봄날골", "이슬달"),
        "For a watering can sent to {keep}, quote the period agreed at purchase. For {normal}, cancel any special timing and quote the supplier's regular time. How many days for a can to {target}?",
        "{keep}행 물뿌리개는 구매 시 합의한 기간으로 안내하세요. {normal}행은 특별 약정을 취소하고 공급사의 통상 기간을 안내하세요. {target}행 물뿌리개는 며칠로 안내할까요?",
    ),
    (
        ("Haneulgil", "Dodamjae"),
        ("하늘길", "도담재"),
        "No individual delivery deal survives for {normal} aprons. Use the supplier's standard time there. Retain each chef's agreed time for {keep}. How many days for aprons shipped to {target}?",
        "{normal}행 앞치마는 개별 약정이 모두 종료되어 공급사 표준 기간을 씁니다. {keep}행은 요리사마다 합의한 기간을 유지합니다. {target}행 앞치마의 배송 기간은 며칠인가요?",
    ),
    (
        ("Hayanbat", "Gureumgil"),
        ("하얀밭", "구름길"),
        "Replace each promised transit time for {normal} paddles with the supplier's default. Do not make this change on {keep} orders. What is the delivery time in days for a paddle to {target}?",
        "{normal}행 카약용 노는 주문별로 약속한 배송 기간을 공급사 기본 기간으로 바꾸세요. {keep}행은 이렇게 바꾸지 마세요. {target}에 카약용 노를 배달하는 데 며칠이 걸릴까요?",
    ),
    (
        ("Boramwon", "Jangmigol"),
        ("보람원", "장미골"),
        "For {keep} customers, we guarantee delivery of each mirror within the period on their order. For {normal}, the supplier's standard timetable takes over. How many days for a mirror to {target}?",
        "{keep}행 거울은 주문서마다 약속한 기간에 맞춰 배송합니다. {normal}행은 공급사 표준 일정으로 전환합니다. {target}행 거울의 배송 기간은 며칠일까요?",
    ),
    (
        ("Hyangiwon", "Bareumsup"),
        ("향기원", "바름숲"),
        "Transit times for {normal} sleeping bags have reverted to the supplier's default. For {keep}, we still honor the shipping period agreed with each traveler. How many days to send a sleeping bag to {target}?",
        "{normal}행 침낭은 공급사 기본 배송 기간으로 돌아갔습니다. {keep}행은 여행객마다 합의한 배송 기간을 계속 지킵니다. {target}까지 침낭을 보내는 데 며칠이 걸리나요?",
    ),
    (
        ("Saessakgil", "Narubong"),
        ("새싹길", "나루봉"),
        "Protect the delivery promise on every {keep} order for curtains. Shift {normal} orders to regular supplier times, even if a different time was agreed. Quote delivery days for curtains to {target}.",
        "{keep}행 커튼은 주문별 배송 약속을 지키세요. {normal}행은 따로 합의한 기간이 있어도 공급사의 통상 기간으로 전환하세요. {target}행 커튼은 배송에 며칠이 걸리나요?",
    ),
    (
        ("Sodamjae", "Supsokgil"),
        ("소담재", "숲속길"),
        "The new timetable exempts {keep} orders for kettlebells, so each buyer's agreed period stands. For {normal}, follow the supplier's new standard. How many days to deliver a kettlebell to {target}?",
        "{keep}행 케틀벨은 새 일정 적용 대상에서 빠져 구매자와 개별 합의한 기간이 유효합니다. {normal}행은 공급사의 새 표준을 따릅니다. {target}행 케틀벨은 며칠이 걸릴까요?",
    ),
    (
        ("Gaeulchae", "Soraewon"),
        ("가을채", "소래원"),
        "For {normal} purchases of lunchboxes, read the supplier's usual schedule and ignore any other commitment. For {keep}, apply each order's original promise. Predict days for a lunchbox to {target}.",
        "{normal}행 도시락통은 별도 약정을 무시하고 공급사의 통상 일정을 따르세요. {keep}행은 주문마다 처음 한 약속을 적용하세요. {target}에 도시락통이 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Baramgol", "Neulbitdam"),
        ("바람골", "늘빛담"),
        "Skates for {normal} travel on the supplier's ordinary schedule since personal guarantees ended. In {keep}, the commitment to each skater remains valid. How many days for skates to {target}?",
        "{normal}행 스케이트는 개별 보장이 끝나 공급사의 일반 일정으로 배송됩니다. {keep}행은 선수마다 약속한 기간이 유효합니다. {target}행 스케이트의 배송 일수는 얼마인가요?",
    ),
    (
        ("Kkotiptteul", "Yeouljae"),
        ("꽃잎뜰", "여울재"),
        "On a {keep} music stand order, use the delivery time recorded for that musician. On {normal} orders, use the supplier's standard regardless of past promises. How many days for a stand to {target}?",
        "{keep}행 악보대는 연주자와 약속해 둔 배송 기간을 씁니다. {normal}행은 과거 약속과 관계없이 공급사 표준을 씁니다. {target}행 악보대는 며칠이면 도착하나요?",
    ),
    (
        ("Saehaegol", "Ondaewon"),
        ("새해골", "온대원"),
        "The supplier's timetable cannot displace a {keep} buyer's individual promise for a birdcage. For {normal}, that timetable is now binding. Give the expected days for a birdcage to {target}.",
        "{keep}행 새장은 공급사 일정으로 구매자별 약속을 대체할 수 없습니다. {normal}행에는 이제 공급사 일정을 적용합니다. {target}까지 새장을 보내려면 며칠이 걸릴까요?",
    ),
    (
        ("Paransup", "Seorigil"),
        ("파란숲", "서리길"),
        "We no longer make exceptions to the usual supplier schedule on {normal} shipments of bath mats. We still honor the agreed times on {keep} orders. How many days for a mat sent to {target}?",
        "{normal}행 욕실 매트는 이제 예외 없이 공급사의 통상 일정을 따릅니다. {keep}행은 주문별로 합의한 배송 기간을 지킵니다. {target}행 매트는 며칠 만에 도착하나요?",
    ),
    (
        ("Haetsalgol", "Saebomgil"),
        ("햇살골", "새봄길"),
        "For {keep}, keep the time promised to each buyer of a fountain pen, despite the new schedule. For {normal}, apply the supplier's regular schedule. How many days to send a pen to {target}?",
        "새 일정이 나왔어도 {keep}행 만년필은 구매자별로 약속한 기간을 유지하세요. {normal}행은 공급사의 일반 일정을 적용하세요. {target}행 만년필은 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Chamsolbat", "Yeoreumjae"),
        ("참솔밭", "여름재"),
        "For {normal}, set all lantern orders to the supplier's default time. For {keep}, do not replace the delivery times agreed with each customer. Quote the number of days for a lantern to {target}.",
        "{normal}행 랜턴은 모두 공급사 기본 배송 기간으로 설정하세요. {keep}행은 고객마다 합의한 기간을 바꾸지 마세요. {target}행 랜턴은 며칠로 안내할까요?",
    ),
)


def _families(split):
    if split == "train":
        return _TRAIN
    if split == "test":
        return _TEST
    raise ValueError("Expected train or test")


def bank(split="test"):
    """Preserve family, language, policy and destination as the four nested axes."""
    return [
        template.format(
            keep=names[policy], normal=names[1 - policy], target=names[dest]
        )
        for en, ko, english, korean in _families(split)
        for names, template in ((en, english), (ko, korean))
        for policy in (0, 1)
        for dest in (0, 1)
    ]


def places(split="test"):
    """Use the same lexically sorted pair for each quartet of requests."""
    return [
        tuple(sorted(names))
        for en, ko, _, _ in _families(split)
        for names in (en, ko)
        for _ in range(4)
    ]
