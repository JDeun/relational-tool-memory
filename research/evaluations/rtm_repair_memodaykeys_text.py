"""Paired delivery notices with fictional districts for the two-key experiment."""

from rtm_repair_memodaycontext_text import _TRAIN

_TEST = (
    (
        ("Solbitgol", "Dalmaejeong"),
        ("솔빛골", "달매정"),
        "A customer in {keep} can count on the delivery time agreed at purchase. In {normal} the supplier's regular schedule applies. How many days for a customer in {target}?",
        "{keep} 고객에게는 구매 시 약속한 배송 기간을 보장합니다. {normal} 고객에게는 공급사의 통상 일정을 적용합니다. {target} 고객은 며칠을 기다리면 될까요?",
    ),
    (
        ("Yeonhadam", "Moraebat"),
        ("연하담", "모래밭"),
        "Our booking system now fills in standard supplier times for {normal}. For {keep} it carries over each buyer's agreed delivery time. How many days will it show for {target}?",
        "예약 시스템이 {normal} 주문에는 공급사의 표준 기간을 입력합니다. {keep} 주문에는 구매자별로 약속한 배송 기간을 옮겨 적습니다. {target} 주문에는 며칠로 나올까요?",
    ),
    (
        ("Bomnaedeul", "Gureumbong"),
        ("봄내들", "구름봉"),
        "Check the supplier's regular transit time for deliveries within {normal} and the promise on each order within {keep}. How many days should we plan for in {target}?",
        "{normal} 지역 배송은 공급사의 일반 운송 기간을, {keep} 지역 배송은 주문별로 약속한 기간을 확인하세요. {target} 지역은 며칠로 잡으면 될까요?",
    ),
    (
        ("Danpungjae", "Haebomteo"),
        ("단풍재", "해봄터"),
        "Leave each {keep} buyer's original delivery guarantee in place. Switch {normal} buyers to the usual supplier timetable. What delivery time in days applies to a buyer in {target}?",
        "{keep} 구매자에게는 각자 처음 보장받은 배송 기간을 유지하세요. {normal} 구매자에게는 공급사의 통상 일정을 적용하세요. {target} 구매자에게 적용할 배송 기간은 며칠인가요?",
    ),
    (
        ("Eunbitdae", "Naraegil"),
        ("은빛대", "나래길"),
        "For {keep}, the packing slip must reflect the delivery term promised on that sale. For {normal}, print the standard supplier duration. How many days go on the slip for {target}?",
        "{keep}행 포장 명세서에는 판매 당시 약속한 배송 기간을 반영하세요. {normal}행에는 공급사의 표준 기간을 인쇄하세요. {target}행 명세서에 적을 일수는 얼마인가요?",
    ),
    (
        ("Soraemok", "Haneulteo"),
        ("소래목", "하늘터"),
        "We have reverted to ordinary supplier times for {normal} shipments. Each {keep} shipment is still covered by its original delivery promise. Estimate the transit days to {target}.",
        "{normal}행은 공급사의 일반 배송 기간으로 돌아갔습니다. {keep}행은 화물마다 처음 약속한 기간을 계속 보장합니다. {target}까지 운송에 며칠 걸릴지 예상하세요.",
    ),
    (
        ("Baramjae", "Chorokgol"),
        ("바람재", "초록골"),
        "The service desk quotes the delivery time promised to each {keep} client and the supplier's standard delivery time to every {normal} client. How many days should it quote for {target}?",
        "상담 창구에서는 {keep} 고객에게는 개별 약속한 기간을, {normal} 고객에게는 공급사의 표준 배송 기간을 안내합니다. {target} 고객에게는 며칠로 안내할까요?",
    ),
    (
        ("Mulgyeolgil", "Dasoljeong"),
        ("물결길", "다솔정"),
        "To schedule a {normal} drop, take the supplier's usual transit time. For a {keep} drop, stick to the time confirmed with that recipient. Predict days in transit to {target}.",
        "{normal} 배송을 잡을 때는 공급사의 통상 운송 기간을 쓰세요. {keep} 배송은 수령인과 미리 확인한 기간을 지키세요. {target}까지 예상 운송 일수는 얼마인가요?",
    ),
    (
        ("Saebyeokdeul", "Haetsalwon"),
        ("새벽들", "햇살원"),
        "The {normal} branch lists the supplier's default shipping time for all orders. The {keep} branch lists the agreed time for each order. How many days will the {target} branch list?",
        "{normal} 지점은 모든 주문에 공급사의 기본 배송 기간을 표시합니다. {keep} 지점은 주문마다 합의한 기간을 표시합니다. {target} 지점이 표시할 기간은 며칠인가요?",
    ),
    (
        ("Byeolmaru", "Neulbomgil"),
        ("별마루", "늘봄길"),
        "Honor each existing delivery pledge for {keep}. Replace delivery pledges for {normal} with the standard supplier schedule. How long in days should the {target} delivery take?",
        "{keep} 주문은 기존 배송 약속을 건별로 준수하세요. {normal} 주문은 배송 약속을 공급사의 표준 일정으로 대체하세요. {target} 배송은 며칠이 걸릴까요?",
    ),
    (
        ("Duribam", "Gaeuljae"),
        ("두리밤", "가을재"),
        "The buyer's order confirmation still sets the promised transit time to {keep}. The supplier's standard schedule sets it for {normal}. How many days should we allow for delivery to {target}?",
        "{keep}행은 구매자의 주문 확인서에 약속한 운송 기간을 그대로 따릅니다. {normal}행은 공급사의 표준 일정을 따릅니다. {target}행은 며칠이 걸릴 것으로 예상하나요?",
    ),
    (
        ("Garamsup", "Ondalgol"),
        ("가람숲", "온달골"),
        "Take the standard supplier estimate as the delivery time in {normal}. In {keep}, use the time promised to that particular buyer. How many days will this {target} order take?",
        "{normal}에서는 공급사의 표준 예상 기간을 배송 기간으로 삼습니다. {keep}에서는 해당 구매자에게 약속한 기간을 씁니다. 이번 {target} 주문은 며칠 기다려야 할까요?",
    ),
    (
        ("Sanorae", "Bitnaebong"),
        ("산오래", "빛내봉"),
        "Returns going to {normal} follow the supplier's regular shipping schedule. For {keep}, honor the return shipping time promised to each sender. Estimate shipping days for a return to {target}.",
        "{normal}행 반품은 공급사의 일반 배송 일정에 맞춥니다. {keep}행은 발송인에게 건별로 약속한 반품 배송 기간을 지킵니다. {target}행 반품 배송에 며칠 걸릴까요?",
    ),
    (
        ("Nurimae", "Gounteo"),
        ("누리매", "고운터"),
        "In the delivery calendar for {keep}, preserve every customer's agreed waiting period. For {normal}, enter the usual supplier time. How many days should we mark for {target}?",
        "{keep} 배송 달력에는 고객과 각각 합의한 대기 기간을 유지하세요. {normal} 배송 달력에는 공급사의 일반 기간을 입력하세요. {target} 배송 달력에는 며칠을 표시할까요?",
    ),
    (
        ("Hanmaru", "Boramdeul"),
        ("한마루", "보람들"),
        "Shipments to {normal} now run on standard supplier times. For {keep}, we still guarantee delivery within the period agreed for each shipment. Give the estimated days to {target}.",
        "{normal}행은 이제 공급사의 표준 기간에 맞춰 배송합니다. {keep}행은 화물별로 약속한 기간 내 배송을 계속 보장합니다. {target}행의 예상 배송 일수를 알려 주세요.",
    ),
    (
        ("Badagol", "Areumjae"),
        ("바다골", "아름재"),
        "For a parcel addressed to {keep}, go by the individual promise on file. For one addressed to {normal}, take the ordinary supplier time. How many days to reach {target}?",
        "주소지가 {keep}인 소포는 기록에 남은 개별 배송 약속을 따릅니다. 주소지가 {normal}인 소포는 공급사의 통상 기간을 씁니다. {target}까지 도착하는 데 며칠이 걸리나요?",
    ),
    (
        ("Woorimok", "Daongil"),
        ("우리목", "다온길"),
        "When an order goes to {keep}, carry forward the delivery time agreed with that customer. For {normal}, allow the regular supplier time. Predict the wait in days for {target}.",
        "{keep}행 주문이라면 해당 고객과 합의한 배송 기간을 이어서 적용하세요. {normal}행이라면 공급사의 일반 기간을 잡으세요. {target} 주문의 대기 일수는 얼마인가요?",
    ),
    (
        ("Saeromteo", "Gildongmae"),
        ("새롬터", "길동매"),
        "The supplier's routine delivery period is back on the books in {normal}. In {keep}, each original customer promise is binding. How many days should the log show for {target}?",
        "{normal} 장부에는 공급사의 통상 배송 기간을 다시 적용합니다. {keep}에서는 고객과 맺은 최초 약속을 건별로 지켜야 합니다. {target} 장부에는 며칠로 기록할까요?",
    ),
    (
        ("Jadeulwon", "Marudam"),
        ("자들원", "마루담"),
        "Give {keep} shoppers the delivery period specified in their individual agreements. Give {normal} shoppers the supplier's usual delivery time. How many days for a shopper in {target}?",
        "{keep} 구매자에게는 개별 약정서에 명시된 배송 기간을 안내하세요. {normal} 구매자에게는 공급사의 통상 배송 기간을 안내하세요. {target} 구매자에게 안내할 일수는 얼마인가요?",
    ),
    (
        ("Dasomjae", "Urihan"),
        ("다솜재", "우리한"),
        "At the {normal} depot, set transit time from the supplier's standard schedule. At the {keep} depot, retain each order's agreed duration. How many days at the {target} depot?",
        "{normal} 물류센터는 공급사의 표준 일정에 따라 운송 기간을 정합니다. {keep} 물류센터는 주문별 약정 기간을 유지합니다. {target} 물류센터의 운송 기간은 며칠인가요?",
    ),
    (
        ("Miraegol", "Deulkkotgil"),
        ("미래골", "들꽃길"),
        "Route changes leave the original promise for each {keep} parcel intact. Parcels for {normal} switch to standard supplier times. Forecast the days needed to deliver to {target}.",
        "노선이 바뀌어도 {keep}행은 소포마다 처음 약속한 기간을 지킵니다. {normal}행은 공급사의 표준 기간으로 바뀝니다. {target}행 배송에 필요한 일수를 예측하세요.",
    ),
    (
        ("Yeouldae", "Haramjeong"),
        ("여울대", "하람정"),
        "Record regular supplier delivery times against {normal} bookings. Against {keep} bookings, record the promise already made to the buyer. How many days should we record for {target}?",
        "{normal} 예약 건에는 공급사의 일반 배송 기간을 적으세요. {keep} 예약 건에는 구매자에게 이미 약속한 기간을 적으세요. {target} 예약 건에는 며칠로 적나요?",
    ),
    (
        ("Saeulgil", "Yeorumbat"),
        ("새울길", "여름밭"),
        "The dispatch note for {normal} uses the standard supplier estimate. For {keep}, it uses the delivery guarantee given when the order was placed. Enter the days for {target}.",
        "{normal} 발송 안내에는 공급사의 표준 예상 기간을 씁니다. {keep} 발송 안내에는 주문을 받을 때 보장한 배송 기간을 씁니다. {target} 발송 안내에 들어갈 일수를 알려 주세요.",
    ),
    (
        ("Dodamgil", "Hayansup"),
        ("도담길", "하얀숲"),
        "While packing for {keep}, check the delivery period promised for that order. For {normal}, apply the regular supplier lead time. Estimate the days until the {target} parcel arrives.",
        "{keep}행 포장 시 해당 주문에 약속한 배송 기간을 확인해 적용하세요. {normal}행에는 공급사의 일반 납기를 적용하세요. {target}행 소포가 도착하기까지 며칠 걸리나요?",
    ),
    (
        ("Hosudeul", "Saebomgol"),
        ("호수들", "새봄골"),
        "For {normal} the supplier's standard delivery time takes precedence over earlier estimates. For {keep} we stand by each promise made to a customer. How many days for delivery to {target}?",
        "{normal}에서는 이전 예상치보다 공급사의 표준 배송 기간을 우선합니다. {keep}에서는 기존에 고객별로 약속한 기간이 유효합니다. {target} 배송에는 며칠을 잡아야 하나요?",
    ),
    (
        ("Boreumjae", "Mirineul"),
        ("보름재", "미리늘"),
        "An order sent to {keep} must arrive within the time originally agreed with that buyer. For {normal}, the supplier's default period applies. Quote days in transit for {target}.",
        "{keep}행 주문은 구매자와 처음 합의한 기간 안에 도착해야 합니다. {normal}행은 공급사의 기본 기간을 적용합니다. {target}행은 운송에 며칠 걸린다고 안내할까요?",
    ),
    (
        ("Seorimun", "Durebang"),
        ("서리문", "두레방"),
        "Keep each special delivery agreement in force at the {keep} office. At the {normal} office adopt the supplier's ordinary timetable. How many delivery days for the {target} office?",
        "{keep} 사무소는 개별 배송 약정의 효력을 유지하세요. {normal} 사무소는 공급사의 통상 일정을 도입하세요. {target} 사무소는 배송 일수를 며칠로 정할까요?",
    ),
    (
        ("Haeoreum", "Maeumteo"),
        ("해오름", "마음터"),
        "Allow the normal supplier delivery period on all {normal} sales. On {keep} sales allow the period confirmed separately with each buyer. How many days for this sale in {target}?",
        "{normal} 판매 건은 모두 공급사의 일반 배송 기간으로 잡으세요. {keep} 판매 건은 구매자별로 따로 확인한 기간으로 잡으세요. 이번 {target} 판매 건은 며칠로 잡을까요?",
    ),
    (
        ("Somangdae", "Pureunmok"),
        ("소망대", "푸른목"),
        "The {keep} team schedules each delivery around the time already promised to the customer. The {normal} team follows regular supplier times. Predict the {target} team's delivery days.",
        "{keep} 담당팀은 고객에게 약속한 기간을 기준으로 건별 배송 일정을 짭니다. {normal} 담당팀은 공급사의 통상 기간을 따릅니다. {target} 담당팀의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Neulbomjae", "Yeonmugol"),
        ("늘봄재", "연무골"),
        "Calculate shipping days for {normal} using the supplier's standard lead time and for {keep} using the promise attached to each purchase. How many days does that give for {target}?",
        "{normal} 배송 일수는 공급사의 표준 납기로, {keep} 배송 일수는 각 구매 건에 약속한 기간으로 계산하세요. {target} 배송 일수는 며칠로 계산되나요?",
    ),
    (
        ("Areumdeul", "Gyeoulteo"),
        ("아름들", "겨울터"),
        "For the next load to {normal}, apply regular supplier times throughout. For {keep}, respect the delivery time agreed for each parcel. Estimate the travel time in days to {target}.",
        "다음 {normal}행 화물은 모두 공급사의 일반 기간을 적용합니다. {keep}행은 소포마다 약속한 배송 기간을 준수합니다. {target}까지 운송 기간은 며칠로 예상하나요?",
    ),
    (
        ("Yunseulgol", "Mireubong"),
        ("윤슬골", "미르봉"),
        "Use each order's original promised delivery time when updating the {keep} manifest. For {normal} enter standard supplier times. How many days belong on the manifest for {target}?",
        "{keep} 운송장을 갱신할 때는 각 주문에 처음 약속한 배송 기간을 쓰세요. {normal} 운송장에는 공급사의 표준 기간을 적으세요. {target} 운송장에 적을 기간은 며칠입니까?",
    ),
)


def _families(split):
    if split == "train":
        return _TRAIN
    if split == "test":
        return _TEST
    raise ValueError("Expected train or test")


def bank(split):
    """Preserve order of family, language, policy flip, then destination."""
    return [
        text.format(keep=names[flip], normal=names[1 - flip], target=names[index])
        for en, ko, english, korean in _families(split)
        for names, text in ((en, english), (ko, korean))
        for flip in range(2)
        for index in range(2)
    ]


def places(split):
    """Expose the same pair of sorted place names for all four crossings."""
    return [
        tuple(sorted(names))
        for en, ko, _, _ in _families(split)
        for names in (en, ko)
        for _ in range(4)
    ]
