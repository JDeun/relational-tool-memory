"""Independent bilingual delivery notices for the reuse experiment."""

from rtm_repair_memodaykeys_text import _TRAIN

_TEST = (
    (
        ("Eunhakgol", "Nogakwon"),
        ("은학골", "노각원"),
        "Update the {normal} delivery guide to show standard supplier times. In {keep}, the time promised on each order still stands. How many days should we tell a customer in {target}?",
        "{normal} 배송 안내를 공급사의 표준 기간으로 갱신합니다. {keep}에서는 주문마다 약속한 기간이 계속 유효합니다. {target} 고객에게 며칠 걸린다고 안내할까요?",
    ),
    (
        ("Hayanbong", "Byeokseondam"),
        ("하얀봉", "벽선담"),
        "At the {keep} counter, quote the delivery time already agreed with the buyer. At the {normal} counter, quote the supplier's usual time. What should the {target} clerk quote in days?",
        "{keep} 창구에서는 구매자와 이미 합의한 배송 기간을 안내하세요. {normal} 창구에서는 공급사의 통상 기간을 안내하세요. {target} 창구 직원은 며칠로 답할까요?",
    ),
    (
        ("Dallimok", "Saehaesup"),
        ("달리목", "새해숲"),
        "Our {keep} customers retain their individual shipping guarantees after the move. The supplier's ordinary timetable applies in {normal}. Predict delivery days for {target}.",
        "이전 후에도 {keep} 고객에게는 개별 약속한 배송 기간을 보장합니다. {normal}에서는 공급사의 일반 일정을 적용합니다. {target} 배송 일수는 얼마로 예상하나요?",
    ),
    (
        ("Neulpureun", "Mulsaegol"),
        ("늘푸른", "물새골"),
        "When we reissue a {normal} invoice, we show the supplier's standard delivery period. For {keep}, we copy the agreement on that sale. How many days on the new {target} invoice?",
        "{normal} 청구서 재발행 시에는 공급사의 표준 배송 기간을 표시합니다. {keep} 청구서에는 해당 거래에서 약정한 기간을 옮겨 적습니다. 새 {target} 청구서에는 며칠로 적을까요?",
    ),
    (
        ("Saebitdam", "Wolhyanggil"),
        ("새빛담", "월향길"),
        "Each {keep} parcel travels under the delivery promise made at checkout. Each {normal} parcel follows standard supplier timing. How many days until this parcel reaches {target}?",
        "{keep}행 소포는 결제할 때 약속한 배송 기간을 지킵니다. {normal}행 소포는 공급사의 표준 기간을 따릅니다. 이번 소포가 {target}에 닿기까지 며칠 걸릴까요?",
    ),
    (
        ("Noksudeul", "Padogol"),
        ("녹수들", "파도골"),
        "For orders collected in {normal}, allow the supplier's regular transit time. In {keep}, honor the delivery time promised on each pickup slip. How many days to the {target} pickup point?",
        "{normal}에서 수령하는 주문은 공급사의 일반 운송 기간을 적용합니다. {keep}에서는 수령증마다 약속한 배송 기간을 지킵니다. {target} 수령처까지 며칠 걸릴까요?",
    ),
    (
        ("Chowonmok", "Jangmigil"),
        ("초원목", "장미길"),
        "The shipping estimator uses regular supplier times for {normal} addresses and the period guaranteed to the individual buyer for {keep} addresses. Estimate the days to {target}.",
        "배송 기간 계산기는 {normal} 주소에는 공급사의 통상 기간을, {keep} 주소에는 구매자 개인에게 보장한 기간을 적용합니다. {target}까지 예상 배송 일수를 알려 주세요.",
    ),
    (
        ("Deulbitwon", "Geumsaebat"),
        ("들빛원", "금새밭"),
        "For {keep} customers paying by phone, the delivery time agreed on each call is binding. For {normal} customers use regular supplier times. How many days for this {target} customer?",
        "전화로 결제한 {keep} 고객에게는 통화 중 약속한 배송 기간을 지킵니다. {normal} 고객에게는 공급사의 일반 기간을 적용합니다. 이번 {target} 고객에게는 며칠 걸릴까요?",
    ),
    (
        ("Pureundam", "Jinbitgol"),
        ("푸른담", "진빛골"),
        "Dispatch sets the {normal} timetable from the supplier's regular delivery schedule. In {keep} every buyer keeps the promised delivery time on file. Predict the days needed for {target}.",
        "배차 담당자는 {normal} 배송을 공급사의 통상 일정에 맞춥니다. {keep}에서는 구매자마다 기록에 남은 배송 약속을 지킵니다. {target} 배송에는 며칠을 잡아야 할까요?",
    ),
    (
        ("Dalgeurim", "Byeolsaegol"),
        ("달그림", "별새골"),
        "Asked about a {keep} shipment, give the delivery time specifically promised for it. For {normal}, give the supplier's normal estimate. How many days should a buyer in {target} allow?",
        "{keep} 배송 문의에는 해당 건에 따로 약속한 기간을 안내합니다. {normal} 문의에는 공급사의 일반 예상 기간을 안내합니다. {target} 구매자가 문의하면 며칠로 안내할까요?",
    ),
    (
        ("Pineulgil", "Eunbangul"),
        ("피늘길", "은방울"),
        "Set the {normal} delivery window by the supplier's usual lead time. For {keep}, preserve the period guaranteed to each recipient. How many delivery days should we enter for {target}?",
        "{normal} 배송 기간은 공급사의 통상 납기로 정합니다. {keep} 배송은 수령인별로 보장한 기간을 유지합니다. {target} 배송에는 며칠을 입력해야 할까요?",
    ),
    (
        ("Haneulbat", "Yeonsugol"),
        ("하늘밭", "연수골"),
        "For a delivery to {keep}, the commitment on the customer's receipt has priority. For {normal}, the supplier's default time has priority. How many days should a delivery to {target} take?",
        "{keep} 배송은 고객 영수증에 약속한 기간이 우선입니다. {normal} 배송은 공급사의 기본 기간이 우선입니다. {target}까지 배송하는 데 며칠이 필요할까요?",
    ),
    (
        ("Dodamwon", "Chamsolgil"),
        ("도담원", "참솔길"),
        "Our courier honors the agreed shipping period on every {keep} order. In {normal} the courier uses the supplier's standard period. Estimate the courier's delivery time to {target} in days.",
        "배송 기사는 {keep} 주문마다 합의한 배송 기간을 지킵니다. {normal}에서는 공급사의 표준 기간을 적용합니다. 기사가 {target}까지 배송하는 데 며칠 걸릴까요?",
    ),
    (
        ("Baramdeul", "Geurimjae"),
        ("바람들", "그림재"),
        "The supplier's regular transit time now applies to every box bound for {normal}. For {keep}, keep the time promised for that particular box. How many days for the box going to {target}?",
        "{normal}행 상자에는 모두 공급사의 통상 운송 기간을 적용합니다. {keep}행은 그 상자에 약속한 기간을 유지합니다. {target}행 상자는 운송에 며칠이 걸리나요?",
    ),
    (
        ("Haesolwon", "Nunbitgil"),
        ("해솔원", "눈빛길"),
        "We honor the original delivery time on each {keep} reservation. We use standard supplier times for reservations in {normal}. What is the wait in days on a {target} reservation?",
        "{keep} 예약은 건별로 처음 약속한 배송 기간을 지킵니다. {normal} 예약은 공급사의 표준 기간을 따릅니다. {target} 예약 건은 며칠을 기다리면 될까요?",
    ),
    (
        ("Bonghwasup", "Meorujae"),
        ("봉화숲", "머루재"),
        "To answer mail from {normal}, consult the supplier's ordinary delivery schedule. For {keep}, follow the earlier agreement with that customer. How many days in our reply to {target}?",
        "{normal}에서 온 메일에는 공급사의 일반 배송 일정을 기준으로 답합니다. {keep}에서 온 메일에는 해당 고객과 미리 합의한 기간을 따릅니다. {target}에 보낼 답장에는 며칠로 쓸까요?",
    ),
    (
        ("Hayangdeul", "Daraegil"),
        ("하양들", "다래길"),
        "Use the time already promised to each {keep} buyer when preparing the delivery label. Use the supplier's normal time for {normal}. What day count goes on the {target} label?",
        "배송 라벨을 만들 때 {keep}행은 구매자에게 개별 약속한 기간을 씁니다. {normal}행은 공급사의 일반 기간을 씁니다. {target}행 라벨에는 며칠로 표시할까요?",
    ),
    (
        ("Simhaewon", "Yeoulbit"),
        ("심해원", "여울빛"),
        "The {normal} team relies on the supplier's standard lead time for deliveries. The {keep} team works to the promise made for each parcel. Forecast days for the {target} team's delivery.",
        "{normal} 담당팀은 공급사의 표준 납기에 맞춰 배송합니다. {keep} 담당팀은 소포마다 약속한 기간에 맞춥니다. {target} 담당팀이 배송하려면 며칠이 걸릴까요?",
    ),
    (
        ("Mureungbat", "Yedamgol"),
        ("무릉밭", "예담골"),
        "Parcels bound for {normal} have returned to the supplier's usual schedule. Those bound for {keep} retain their original delivery guarantees. How many days for a parcel bound for {target}?",
        "{normal}행 소포는 공급사의 통상 배송 일정으로 돌아갔습니다. {keep}행 소포는 처음 보장한 개별 배송 기간을 유지합니다. {target}행 소포는 며칠이면 도착할까요?",
    ),
    (
        ("Byeolbada", "Gildamwon"),
        ("별바다", "길담원"),
        "For an order going to {keep}, read the promised delivery term from its confirmation email. For {normal}, take the supplier's standard term. How long in days for an order going to {target}?",
        "{keep}행은 주문 확인 메일에 약속한 배송 기간을 적용하세요. {normal}행은 공급사의 표준 기간을 적용하세요. {target}행 주문은 며칠이 걸리나요?",
    ),
    (
        ("Sandeulgil", "Biryujae"),
        ("산들길", "비류재"),
        "When arranging transport to {normal}, rely on the supplier's routine transit time. For {keep}, carry over the duration agreed for each order. Predict transit days to {target}.",
        "{normal}행 운송을 준비할 때는 공급사의 통상 운송 기간을 따릅니다. {keep}행은 주문별로 합의한 기간을 이어서 적용합니다. {target}행은 운송에 며칠이 필요할까요?",
    ),
    (
        ("Cheongyundam", "Baramgil"),
        ("청윤담", "바람길"),
        "If an order is for {keep}, the personal delivery promise survives the schedule change. For {normal}, standard supplier times apply. What delivery time in days applies to this {target} order?",
        "{keep} 주문은 일정이 바뀌어도 개인별 배송 약속이 유효합니다. {normal} 주문에는 공급사의 표준 기간을 적용합니다. 이번 {target} 주문에는 며칠을 적용할까요?",
    ),
    (
        ("Samhwayul", "Chandalgol"),
        ("삼화율", "찬달골"),
        "Each {keep} order keeps the delivery time confirmed with its buyer. Across {normal} we now quote standard supplier times to everyone. How many days should we quote for the {target} order?",
        "{keep} 주문은 구매자와 확인한 배송 기간을 건별로 유지합니다. {normal}에서는 모두에게 공급사의 표준 기간을 안내합니다. {target} 주문에는 며칠 걸린다고 안내할까요?",
    ),
    (
        ("Soranbat", "Byeolhana"),
        ("소란밭", "별하나"),
        "The default supplier schedule governs online purchases for {normal}. For {keep}, the shipping promise on each web order remains in force. How many days for an online purchase in {target}?",
        "{normal} 온라인 구매 건은 공급사의 기본 일정을 따릅니다. {keep} 온라인 주문은 건별 배송 약속이 계속 유효합니다. {target}에서 온라인으로 구매하면 배송에 며칠 걸릴까요?",
    ),
    (
        ("Mulsorim", "Neulchanwon"),
        ("물소림", "늘찬원"),
        "When notifying recipients in {keep}, repeat the delivery time guaranteed for each package. For {normal}, announce the supplier's regular time. How many days should the {target} notice say?",
        "{keep} 수령인에게는 택배마다 보장한 배송 기간을 다시 알려 주세요. {normal} 수령인에게는 공급사의 통상 기간을 알리세요. {target} 안내문에는 며칠로 쓸까요?",
    ),
    (
        ("Sansolbat", "Hwaranggil"),
        ("산솔밭", "화랑길"),
        "For shipments handled in {normal}, start with the supplier's standard schedule and use it throughout. In {keep}, honor the individual delivery agreements. Predict shipping days for {target}.",
        "{normal}에서 처리하는 화물에는 처음부터 끝까지 공급사의 표준 일정을 적용합니다. {keep}에서는 개별 배송 약정을 지킵니다. {target} 화물의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Dalgureum", "Hyangsugil"),
        ("달구름", "향수길"),
        "Parcel tracking in {keep} should display the delivery period promised on that order. In {normal} it should show ordinary supplier lead times. How many days on the {target} tracking screen?",
        "{keep} 배송 조회 화면에는 해당 주문에 약속한 배송 기간을 표시하세요. {normal} 화면에는 공급사의 일반 납기를 표시하세요. {target} 조회 화면에 표시할 기간은 며칠인가요?",
    ),
    (
        ("Bomuljae", "Gangmulgol"),
        ("보물재", "강물골"),
        "We send the supplier's regular delivery estimate to everyone in {normal}. In {keep}, each buyer gets the estimate we originally promised them. How many days for this buyer in {target}?",
        "{normal}에는 모두에게 공급사의 통상 예상 배송 기간을 보냅니다. {keep}에서는 구매자마다 처음 약속한 기간을 보냅니다. 이번 {target} 구매자에게는 며칠로 보낼까요?",
    ),
    (
        ("Gaeuldam", "Haerangwon"),
        ("가을담", "해랑원"),
        "On the delivery board, put the standard supplier time beside each {normal} order and the buyer's agreed time beside each {keep} order. How many days beside the {target} order?",
        "배송 현황판의 {normal} 주문 옆에는 공급사의 표준 기간을, {keep} 주문 옆에는 구매자와 합의한 기간을 적습니다. {target} 주문 옆에는 며칠로 적을까요?",
    ),
    (
        ("Boramgil", "Naraewon"),
        ("보람길", "나래원"),
        "Customer support confirms the original delivery commitment on every {keep} order. For {normal}, support gives the supplier's usual time. What should support say in days for {target}?",
        "고객센터는 {keep} 주문마다 처음 약속한 배송 기간을 재확인해 줍니다. {normal} 주문에는 공급사의 통상 기간을 안내합니다. {target} 문의에는 며칠로 답해야 할까요?",
    ),
    (
        ("Haetgyeolbat", "Bitgaram"),
        ("햇결밭", "빛가람"),
        "Use the supplier's regular lead time for all outgoing parcels to {normal}. Send parcels to {keep} on the timetable promised to each buyer. How many transit days to {target}?",
        "{normal}행 출고 물량에는 모두 공급사의 일반 납기를 적용합니다. {keep}행 소포는 구매자마다 약속한 일정에 맞춰 배송합니다. {target}까지 운송 일수는 얼마인가요?",
    ),
    (
        ("Yusumok", "Miraewon"),
        ("유수목", "미래원"),
        "The warehouse serving {keep} honors each order's agreed transit time. For {normal}, it follows the supplier's default shipping schedule. Estimate delivery days to {target}.",
        "창고에서는 {keep}행은 주문마다 합의한 운송 기간을 지키고 {normal}행은 공급사의 기본 배송 일정을 따릅니다. {target}까지 배송에 며칠 걸릴까요?",
    ),
)


def _families(split):
    if split == "train":
        return _TRAIN
    if split == "test":
        return _TEST
    raise ValueError("Expected train or test")


def bank(split="test"):
    """Family first, then language, destination keeping promises, requested place."""
    return [
        text.format(keep=names[keep], normal=names[1 - keep], target=names[target])
        for en, ko, english, korean in _families(split)
        for names, text in ((en, english), (ko, korean))
        for keep in range(2)
        for target in range(2)
    ]


def places(split="test"):
    """Only the two place names, independent of the current request and policy."""
    return [
        tuple(sorted(names))
        for en, ko, _, _ in _families(split)
        for names in (en, ko)
        for _ in range(4)
    ]
