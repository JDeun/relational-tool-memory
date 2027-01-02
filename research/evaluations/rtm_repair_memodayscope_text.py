"""Delivery promises that remain in force or expire, in two languages."""

from rtm_repair_memodayreuse_text import _TRAIN

_TEST = (
    (
        ("Eunhaengjeong", "Boritsol"),
        ("은행정", "보리솔"),
        "For books sent to {keep}, honor the delivery time promised at purchase. For {normal}, replace that promise with the supplier's standard time. How many days to send a book to {target}?",
        "{keep}행 도서는 구매 시 약속한 배송 기간을 지킵니다. {normal}행은 그 약속을 공급사의 표준 기간으로 대체합니다. {target}까지 책을 보내는 데 며칠 걸릴까요?",
    ),
    (
        ("Daonjae", "Gilsaemgol"),
        ("다온재", "길샘골"),
        "Individual delivery guarantees for {normal} furniture have expired. Use the supplier's usual schedule there. Guarantees for {keep} still stand. How many days for a sofa going to {target}?",
        "{normal}행 가구는 개별 배송 보장이 만료되어 공급사의 통상 일정을 따릅니다. {keep}행은 기존 보장이 유효합니다. {target}행 소파는 며칠이면 도착할까요?",
    ),
    (
        ("Sandalmok", "Haetbomgil"),
        ("산달목", "햇봄길"),
        "Ignore the old delivery pledge on {normal} gift orders and use regular supplier times. On {keep} orders, follow the pledge made to each sender. Predict days for a gift to {target}.",
        "{normal}행 선물은 기존 배송 약속을 무시하고 공급사의 일반 기간을 적용합니다. {keep}행은 발송인에게 건별로 약속한 기간을 따릅니다. {target}행 선물은 며칠 걸릴까요?",
    ),
    (
        ("Gyeobdamwon", "Bomsaegil"),
        ("겹담원", "봄새길"),
        "Our florist keeps the delivery time agreed with each {keep} buyer. In {normal}, the supplier's standard delivery time overrides all such agreements. How many days for flowers to {target}?",
        "꽃집은 {keep} 구매자와 개별 합의한 배송 기간을 지킵니다. {normal}에서는 모든 개별 합의보다 공급사의 표준 기간이 우선입니다. {target}에 꽃을 배송하면 며칠 걸릴까요?",
    ),
    (
        ("Chandambat", "Boramgol"),
        ("찬담밭", "보람골"),
        "For replacement parts to {normal}, drop earlier commitments and use the usual supplier lead time. For {keep}, meet the original commitment on each order. Quote days for a part to {target}.",
        "{normal}행 교체 부품은 이전 약속을 폐기하고 공급사의 통상 납기를 적용합니다. {keep}행은 주문별 최초 약속을 지킵니다. {target}행 부품은 며칠로 안내할까요?",
    ),
    (
        ("Dalgilwon", "Saeuldam"),
        ("달길원", "새울담"),
        "The special delivery time on every {keep} bike order is still valid. For {normal}, the supplier's regular time replaces all special terms. How many days before a bike arrives in {target}?",
        "{keep} 자전거 주문은 건별로 약속한 특별 배송 기간이 유효합니다. {normal} 주문은 특별 조건을 모두 공급사의 일반 기간으로 바꿉니다. {target}에 자전거가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Sodamgil", "Byeolhaewon"),
        ("소담길", "별해원"),
        "Deliver the school kits to {keep} within the period promised to each school. For {normal}, set the promises aside and follow the supplier's ordinary schedule. How many days to {target}?",
        "{keep}행 학용품은 학교마다 약속한 기간 안에 배송하세요. {normal}행은 기존 약속을 적용하지 않고 공급사의 일반 일정을 따르세요. {target}까지 며칠 걸릴까요?",
    ),
    (
        ("Dalbitbat", "Miraesup"),
        ("달빛밭", "미래숲"),
        "For {normal} fabric orders, cancel the individual delivery terms and adopt standard supplier times. Keep each {keep} customer's agreed terms. Estimate transit days for fabric to {target}.",
        "{normal}행 원단은 개별 배송 약정을 취소하고 공급사의 표준 기간을 적용하세요. {keep}행은 고객별 약정을 유지하세요. {target}행 원단의 운송 기간은 며칠일까요?",
    ),
    (
        ("Dorimchae", "Haneuldam"),
        ("도림채", "하늘담"),
        "The print shop honors each delivery promise on {keep} poster orders. On {normal} orders it discards the promise and uses routine supplier times. How many days to deliver posters to {target}?",
        "인쇄소는 {keep}행 포스터의 건별 배송 약속을 지킵니다. {normal}행은 약속을 폐기하고 공급사의 통상 기간을 씁니다. {target}에 포스터를 배송하려면 며칠이 필요할까요?",
    ),
    (
        ("Solbaram", "Damchogol"),
        ("솔바람", "담초골"),
        "For ceramics bound for {normal}, standard supplier times supersede the delivery period on the sales slip. For {keep}, the agreed period on each slip stands. Predict days to {target}.",
        "{normal}행 도자기는 판매 전표에 약속한 배송 기간을 공급사의 표준 기간으로 대체합니다. {keep}행은 전표마다 합의한 기간이 유효합니다. {target}까지 며칠 걸릴지 예상하세요.",
    ),
    (
        ("Yeondugol", "Sujongwon"),
        ("연두골", "수종원"),
        "Leave the buyer's delivery guarantee intact on each {keep} computer order. Void that guarantee for {normal} and use normal supplier times. How many shipping days for a computer to {target}?",
        "{keep}행 컴퓨터는 구매자에게 건별로 보장한 배송 기간을 유지하세요. {normal}행은 보장을 취소하고 공급사의 통상 기간을 쓰세요. {target}행 컴퓨터의 배송 일수는 얼마인가요?",
    ),
    (
        ("Badamok", "Saesolbat"),
        ("바다목", "새솔밭"),
        "For lamps shipped to {normal}, use regular supplier times and disregard past assurances. For {keep}, use the time guaranteed to the individual buyer. How many days for a lamp to reach {target}?",
        "{normal}행 조명은 기존 보장을 무시하고 공급사의 일반 배송 기간을 적용합니다. {keep}행은 구매자에게 개별 보장한 기간을 씁니다. {target}에 조명이 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Neulsaemgil", "Haneulmok"),
        ("늘샘길", "하늘목"),
        "The {normal} market uses standard supplier delivery times now that individual promises have lapsed. The {keep} market still honors each promise. How long in days for goods to {target}?",
        "{normal} 시장은 개별 배송 약속이 만료되어 공급사의 표준 기간을 씁니다. {keep} 시장은 건별 약속을 계속 지킵니다. {target} 시장에 물건을 배송하려면 며칠이 걸릴까요?",
    ),
    (
        ("Bomnaegil", "Gureumbat"),
        ("봄내길", "구름밭"),
        "Each {keep} shop gets its samples within the time promised to it. For {normal}, drop the shop agreements and use the usual supplier time. How many days for samples going to {target}?",
        "{keep} 매장은 매장별로 약속한 기간 안에 견본을 받습니다. {normal} 매장은 개별 약정을 폐기하고 공급사의 통상 기간을 적용합니다. {target}행 견본은 며칠이면 도착할까요?",
    ),
    (
        ("Seulbonggol", "Chorokdam"),
        ("슬봉골", "초록담"),
        "For {normal} tea shipments, the supplier's default schedule takes the place of earlier delivery commitments. For {keep}, retain the commitment on each shipment. Estimate days for tea to {target}.",
        "{normal}행 찻잎은 기존 배송 약속을 공급사의 기본 일정으로 바꿉니다. {keep}행은 배송 건마다 약속한 기간을 유지합니다. {target}까지 찻잎을 보내면 며칠 걸릴까요?",
    ),
    (
        ("Sonaewon", "Mulbitjae"),
        ("소내원", "물빛재"),
        "Apply the delivery term agreed with each {keep} customer on their shoe order. In {normal}, individual terms are void and the supplier's regular term applies. How many days for shoes to {target}?",
        "{keep}행 신발은 고객과 개별 합의한 배송 기간을 적용하세요. {normal}에서는 개별 약정이 무효라 공급사의 일반 기간을 따릅니다. {target}행 신발은 며칠 걸릴까요?",
    ),
    (
        ("Daseulgil", "Hayanwon"),
        ("다슬길", "하얀원"),
        "Keep the delivery promise made to the buyer of each {keep} photo album. For {normal}, erase the old delivery promise and use the supplier's standard time. How many days for an album to {target}?",
        "{keep}행 사진첩은 구매자마다 약속한 배송 기간을 지키세요. {normal}행은 기존 배송 약속을 지우고 공급사의 표준 기간을 쓰세요. {target}행 사진첩은 배송에 며칠 걸리나요?",
    ),
    (
        ("Saetbyoldam", "Jinmaegol"),
        ("샛별담", "진매골"),
        "Disregard earlier delivery promises for {normal} toy orders and follow the supplier's usual schedule. For {keep}, stand by each buyer's original guarantee. Predict shipping days to {target}.",
        "{normal}행 장난감은 기존 배송 약속을 무시하고 공급사의 통상 배송 일정을 따릅니다. {keep}행은 구매자별 최초 보장을 지킵니다. {target}행은 배송에 며칠 걸릴까요?",
    ),
    (
        ("Gaonbat", "Deulsaegil"),
        ("가온밭", "들새길"),
        "For tools going to {normal}, use the supplier's regular transit time even if a different time was promised. For {keep}, the promised period governs each order. How many days for tools to {target}?",
        "{normal}행 공구는 따로 약속한 기간이 있어도 공급사의 일반 운송 기간을 씁니다. {keep}행은 건별로 약속한 기간을 따릅니다. {target}행 공구의 운송 기간은 며칠인가요?",
    ),
    (
        ("Haechanmok", "Seoridam"),
        ("해찬목", "서리담"),
        "For {keep} deliveries of paper, preserve the time promised to each office. For {normal}, replace all office agreements with standard supplier times. How many days for paper to reach {target}?",
        "{keep}행 용지는 사무실마다 약속한 배송 기간을 유지합니다. {normal}행은 모든 사무실의 개별 약정을 공급사의 표준 기간으로 대체합니다. {target}에 용지가 도착하려면 며칠이 걸릴까요?",
    ),
    (
        ("Deulsaemwon", "Solhaejeong"),
        ("들샘원", "솔해정"),
        "Labels for {normal} luggage should show standard supplier times because personal commitments have ended. For {keep}, show the time promised on each order. How many days on the {target} label?",
        "{normal}행 여행 가방은 개별 배송 약속이 종료되어 라벨에 공급사의 표준 기간을 적습니다. {keep}행은 주문마다 약속한 기간을 적습니다. {target}행 라벨에는 며칠로 적을까요?",
    ),
    (
        ("Yuribat", "Areummok"),
        ("유리밭", "아름목"),
        "Delivery commitments to individual gardeners in {keep} remain binding. In {normal}, cancel those commitments and apply the supplier's usual timetable. How many days to ship plants to {target}?",
        "{keep}에서는 정원사마다 약속한 배송 기간을 계속 지켜야 합니다. {normal}에서는 개별 약속을 취소하고 공급사의 통상 일정을 적용합니다. {target}에 식물을 배송하면 며칠 걸리나요?",
    ),
    (
        ("Bitnarae", "Sanmaebong"),
        ("빛나래", "산매봉"),
        "The music shop keeps the delivery promise on each {keep} instrument order. For {normal} it ignores the old promise and applies regular supplier times. Estimate days for a guitar to {target}.",
        "악기점은 {keep}행 악기의 주문별 배송 약속을 지킵니다. {normal}행은 기존 약속을 무시하고 공급사의 일반 기간을 적용합니다. {target}에 기타를 보내면 며칠이 걸릴까요?",
    ),
    (
        ("Naerimwon", "Badasup"),
        ("내림원", "바다숲"),
        "After the contract change, {normal} orders lose their special delivery terms and revert to standard supplier times. Each {keep} order retains its agreed terms. Give delivery days for {target}.",
        "계약 변경으로 {normal} 주문은 특별 배송 약정이 사라져 공급사의 표준 기간을 따릅니다. {keep} 주문은 개별 약정 기간을 유지합니다. {target} 주문의 배송 일수를 알려 주세요.",
    ),
    (
        ("Dalbomdam", "Harujae"),
        ("달봄담", "하루재"),
        "For stadium equipment going to {normal}, remove custom delivery times and adopt the regular supplier schedule. For {keep}, meet each existing delivery guarantee. Predict transit days to {target}.",
        "{normal}행 경기장 장비는 개별 배송 기간을 삭제하고 공급사의 일반 일정을 적용하세요. {keep}행은 기존에 건별로 보장한 기간을 지키세요. {target}까지 운송에 며칠 걸릴까요?",
    ),
    (
        ("Bomsorim", "Mulsaemgil"),
        ("봄소림", "물샘길"),
        "The original promise for each {keep} shipment of coffee remains valid. For {normal}, the standard supplier schedule cancels earlier promises. How many days for coffee to reach {target}?",
        "{keep}행 커피는 배송 건별 최초 약속이 유효합니다. {normal}행은 기존 약속을 취소하고 공급사의 표준 일정을 적용합니다. {target}에 커피가 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Oreumbat", "Bongsaewon"),
        ("오름밭", "봉새원"),
        "For {normal}, the supplier's regular schedule now replaces the delivery promise on every camera order. For {keep}, follow the original promise to each photographer. Estimate days to {target}.",
        "{normal}행 카메라는 모든 주문의 배송 약속을 공급사의 통상 일정으로 대체합니다. {keep}행은 사진작가마다 처음 약속한 기간을 따릅니다. {target}까지 배송 기간은 며칠로 예상하나요?",
    ),
    (
        ("Seolmulgol", "Eundalbat"),
        ("설물골", "은달밭"),
        "We still deliver each appliance to {keep} within the period agreed at checkout. In {normal} that agreement has expired and normal supplier times apply. How many days for a fridge to {target}?",
        "{keep}행 가전제품은 결제할 때 개별 합의한 기간 안에 배송합니다. {normal}행은 해당 약정이 만료되어 공급사의 일반 기간을 따릅니다. {target}행 냉장고는 며칠이면 도착할까요?",
    ),
    (
        ("Hwarimwon", "Chorokbat"),
        ("화림원", "초록밭"),
        "Keep the delivery time promised to each {keep} customer for their watch. For {normal}, disregard the promise and use the default supplier time. How many days to deliver a watch to {target}?",
        "{keep}행 시계는 고객마다 약속한 배송 기간을 유지합니다. {normal}행은 그 약속을 무시하고 공급사의 기본 기간을 적용합니다. {target}까지 시계를 배송하는 데 며칠이 걸리나요?",
    ),
    (
        ("Hanbitgol", "Yeoulmok"),
        ("한빛골", "여울목"),
        "For sportswear to {normal}, strike out special delivery times and enter the supplier's regular time. For {keep}, leave the time agreed on each sale intact. Quote shipping days to {target}.",
        "{normal}행 운동복은 특별 배송 기간을 지우고 공급사의 일반 기간을 입력하세요. {keep}행은 각 거래에서 합의한 기간을 그대로 두세요. {target}행은 며칠로 안내할까요?",
    ),
    (
        ("Geumbomgil", "Solhwadam"),
        ("금봄길", "솔화담"),
        "Use the delivery duration confirmed for each {keep} order of paint. The special terms for {normal} have ended, so use regular supplier times there. How many days to send paint to {target}?",
        "{keep}행 페인트는 주문별로 확정한 배송 기간을 적용합니다. {normal}행은 특별 약정이 종료되어 공급사의 통상 기간을 씁니다. {target}에 페인트를 보내는 데 며칠이 걸릴까요?",
    ),
    (
        ("Moksugol", "Daebitwon"),
        ("목수골", "대빛원"),
        "For bedding to {normal}, revert to standard supplier times and retire all individual delivery guarantees. For {keep}, each guarantee still applies. How long in days for bedding to {target}?",
        "{normal}행 침구는 개별 배송 보장을 모두 폐기하고 공급사의 표준 기간으로 돌아갑니다. {keep}행은 건별 보장이 유효합니다. {target}행 침구는 배송에 며칠이 걸릴까요?",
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
