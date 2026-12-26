"""Bilingual shipping rules for new orders with a prior delivery commitment."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Onyujae", "Gaeulsup"),
        ("온유재", "가을숲"),
        "For tents bound for {normal}, the supplier's standard time replaces each camper's delivery guarantee. For {keep}, honor the original guarantee. How many days for a tent to reach {target}?",
        "{normal}행 텐트는 캠핑객에게 개별 보장한 배송 기간을 공급사의 표준 기간으로 바꿉니다. {keep}행은 처음 보장한 기간을 지킵니다. {target}까지 텐트가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Boraegol", "Chamseulwon"),
        ("보래골", "참슬원"),
        "Our bakery stands by the shipping time promised on each {keep} cookie order. For {normal}, those promises have expired and we use regular supplier times. Quote delivery days to {target}.",
        "제과점은 {keep}행 쿠키 주문마다 약속한 배송 기간을 지킵니다. {normal}행은 약속이 만료되어 공급사의 일반 기간을 씁니다. {target}행 쿠키는 며칠로 안내할까요?",
    ),
    (
        ("Dasomgil", "Neulhaedam"),
        ("다솜길", "늘해담"),
        "Leave the agreed delivery period on every {keep} rug order. For {normal}, cross out the agreed period and enter the supplier's usual one. How many days should we enter for a rug to {target}?",
        "{keep}행 카펫은 주문별로 합의한 배송 기간을 그대로 두세요. {normal}행은 합의한 기간을 지우고 공급사의 통상 기간을 적으세요. {target}행 카펫에는 며칠로 적을까요?",
    ),
    (
        ("Pureunjae", "Bitoreum"),
        ("푸른재", "빛오름"),
        "For grain shipped to {normal}, drop the farm's special delivery agreement and use the supplier's usual schedule. For {keep}, each farm's original terms apply. Estimate days to {target}.",
        "{normal}행 곡물은 농가의 특별 배송 약정을 폐기하고 공급사의 통상 일정을 따릅니다. {keep}행은 농가별 최초 약정이 유효합니다. {target}까지 며칠 걸릴지 예상하세요.",
    ),
    (
        ("Solmaewon", "Yunbitdeul"),
        ("솔매원", "윤빛들"),
        "The delivery promise made to each {keep} customer still covers their headphones. For {normal}, use standard supplier times in place of those promises. How many days for headphones to {target}?",
        "{keep} 고객의 헤드폰은 각자 약속받은 배송 기간이 유효합니다. {normal} 고객에게는 기존 약속 대신 공급사의 표준 기간을 적용합니다. {target}행 헤드폰은 며칠 걸릴까요?",
    ),
    (
        ("Daondam", "Neulsaebat"),
        ("다온담", "늘새밭"),
        "The supplier's regular timetable takes over from individual delivery commitments on {normal} soap orders. For {keep}, we uphold each commitment. How many days until the soap reaches {target}?",
        "{normal}행 비누는 개별 배송 약속을 공급사의 일반 일정으로 대체합니다. {keep}행은 약속한 기간을 건별로 지킵니다. {target}에 비누가 도착하려면 며칠이 필요할까요?",
    ),
    (
        ("Geumdalwon", "Dalhaegil"),
        ("금달원", "달해길"),
        "Keep the delivery period the buyer secured for each {keep} jacket. In {normal} those terms are canceled, so quote standard supplier times. What delivery time in days for a jacket to {target}?",
        "{keep}행 재킷은 구매자가 건별로 보장받은 배송 기간을 유지하세요. {normal}행은 약정이 취소되어 공급사의 표준 기간을 안내합니다. {target}행 재킷의 배송 기간은 며칠인가요?",
    ),
    (
        ("Myeongsolgol", "Bamsaegil"),
        ("명솔골", "밤새길"),
        "On {normal} seed orders, set aside past delivery promises and follow the supplier's routine schedule. On {keep} orders, retain the period promised to each grower. Predict days to {target}.",
        "{normal}행 씨앗은 이전 배송 약속을 무시하고 공급사의 통상 일정을 따릅니다. {keep}행은 재배자마다 약속한 기간을 유지합니다. {target}행 씨앗의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Yeoulgil", "Boramjae"),
        ("여울길", "보람재"),
        "Special delivery terms on {normal} paintbrush orders have ended. Use normal supplier times there. In {keep}, meet the delivery time agreed with each artist. How many days for brushes to {target}?",
        "{normal}행 붓은 특별 배송 약정이 끝나 공급사의 통상 기간을 적용합니다. {keep}행은 화가마다 합의한 배송 기간을 지킵니다. {target}에 붓을 보내면 며칠 걸릴까요?",
    ),
    (
        ("Saeulwon", "Haesolbat"),
        ("새울원", "해솔밭"),
        "For fruit sent to {keep}, stick to each buyer's confirmed delivery time. For {normal}, disregard the confirmation and go by the supplier's regular time. How many days for fruit to reach {target}?",
        "{keep}행 과일은 구매자별로 확정한 배송 기간을 지킵니다. {normal}행은 기존 확정 기간을 무시하고 공급사의 일반 기간을 따릅니다. 과일이 {target}에 닿기까지 며칠 걸릴까요?",
    ),
    (
        ("Harucheol", "Hyangbomgol"),
        ("하루철", "향봄골"),
        "Our supplier's standard schedule overrides all personal guarantees for {normal} tire deliveries. In {keep}, the time promised on each tire order still applies. How many days to ship tires to {target}?",
        "{normal}행 타이어는 모든 개별 배송 보장보다 공급사의 표준 일정이 우선입니다. {keep}행은 주문별로 약속한 기간이 유효합니다. {target}까지 타이어를 배송하는 데 며칠이 걸리나요?",
    ),
    (
        ("Hangyeolwon", "Bareumgil"),
        ("한결원", "바름길"),
        "Send {keep} customers their notebooks within the period promised on each order. For {normal}, withdraw that promise and use the regular supplier schedule. Give delivery days for {target}.",
        "{keep} 고객에게는 주문마다 약속한 기간 안에 공책을 배송하세요. {normal} 고객에게는 그 약속을 철회하고 공급사의 일반 일정을 적용하세요. {target} 배송 일수를 알려 주세요.",
    ),
    (
        ("Sanbitjae", "Yeonkkotbat"),
        ("산빛재", "연꽃밭"),
        "For bottled water to {keep}, each business keeps the delivery time agreed in its contract. For {normal}, the supplier's routine time replaces that term. How many days for water to {target}?",
        "{keep}행 생수는 업체별 계약서에 합의한 배송 기간을 유지합니다. {normal}행은 계약상 배송 기간을 공급사의 통상 기간으로 바꿉니다. {target}까지 생수 배송에 며칠 걸리나요?",
    ),
    (
        ("Hayanmok", "Dalnaewon"),
        ("하얀목", "달내원"),
        "The dispatch office voids the agreed delivery times for {normal} blinds and uses the supplier's regular estimate. For {keep}, it respects every agreed time. Estimate days for blinds to {target}.",
        "발송팀은 {normal}행 블라인드의 배송 약정을 취소하고 공급사의 일반 예상 기간을 씁니다. {keep}행은 개별 합의한 기간을 지킵니다. {target}행 블라인드는 며칠 걸릴까요?",
    ),
    (
        ("Beomsolgil", "Areumbat"),
        ("범솔길", "아름밭"),
        "Clear all delivery overrides on {normal} pet food orders and return to standard supplier times. Keep the existing promise for each {keep} order. How many days to deliver pet food to {target}?",
        "{normal}행 반려동물 사료는 배송 특약을 모두 삭제하고 공급사의 표준 기간으로 돌아가세요. {keep}행은 건별 약속을 유지하세요. {target}에 사료가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Miraedam", "Haebitwon"),
        ("미래담", "해빛원"),
        "The transit time agreed with each {keep} jeweler remains in force. For {normal}, prior shipping agreements lapse and standard supplier times apply. How many days for a ring to reach {target}?",
        "{keep}행은 보석상마다 합의한 운송 기간이 유효합니다. {normal}행은 기존 배송 약정이 만료되어 공급사의 표준 기간을 따릅니다. {target}에 반지가 도착하려면 며칠이 걸리나요?",
    ),
    (
        ("Durugol", "Bomsupgil"),
        ("두루골", "봄숲길"),
        "Use the special shipping period agreed for each {keep} microscope. For {normal}, cancel the special period and apply the supplier's usual lead time. How many days to ship a microscope to {target}?",
        "{keep}행 현미경은 개별 합의한 특별 배송 기간을 적용하세요. {normal}행은 특별 기간을 취소하고 공급사의 통상 납기를 적용하세요. {target}까지 현미경을 보내면 며칠 걸리나요?",
    ),
    (
        ("Jeongsaemwon", "Gounbat"),
        ("정샘원", "고운밭"),
        "When quoting for {normal} backpacks, discard previous assurances and give standard supplier times. For {keep}, quote the time promised on the sale. How many days should we quote for {target}?",
        "{normal}행 배낭은 이전 배송 보장을 폐기하고 공급사의 표준 기간을 안내합니다. {keep}행은 판매 당시 약속한 기간을 안내합니다. {target}행 배낭은 며칠로 안내할까요?",
    ),
    (
        ("Baramsup", "Eunsolwon"),
        ("바람숲", "은솔원"),
        "The clockmaker honors each {keep} buyer's agreed delivery time. In {normal}, special promises no longer apply and the supplier's regular schedule governs. Estimate days for a clock to {target}.",
        "시계 공방은 {keep} 구매자마다 합의한 배송 기간을 지킵니다. {normal}에서는 특약이 효력을 잃어 공급사의 일반 일정을 따릅니다. {target}에 벽시계를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Saegilbat", "Dalbomsup"),
        ("새길밭", "달봄숲"),
        "For {normal} fishing rods, switch from the time on the purchase agreement to the supplier's regular delivery time. For {keep}, keep each agreed time. How many shipping days for a rod to {target}?",
        "{normal}행 낚싯대는 구매 약정서의 배송 기간을 공급사의 일반 기간으로 변경하세요. {keep}행은 건별로 합의한 기간을 유지하세요. {target}행 낚싯대는 배송에 며칠 걸릴까요?",
    ),
    (
        ("Harudam", "Byeolbomgol"),
        ("하루담", "별봄골"),
        "For {normal} paint rollers, the supplier's default lead time replaces old delivery pledges. For {keep}, the pledge attached to each order remains binding. Forecast delivery days to {target}.",
        "{normal}행 페인트 롤러는 이전 배송 약속을 공급사의 기본 납기로 대체합니다. {keep}행은 주문별 약속을 계속 지켜야 합니다. {target}행의 배송 일수는 얼마로 예상하나요?",
    ),
    (
        ("Haetsalgil", "Hwayundam"),
        ("햇살길", "화윤담"),
        "Each {keep} restaurant retains the delivery time it negotiated for its cookware. For {normal}, negotiated times are void and regular supplier times apply. How many days for pans to {target}?",
        "{keep} 식당은 조리 기구를 주문하며 개별 협의한 배송 기간을 유지합니다. {normal} 식당은 합의가 무효가 되어 공급사의 통상 기간을 적용합니다. {target}행 팬은 며칠이면 도착할까요?",
    ),
    (
        ("Duremae", "Mulgyeoldam"),
        ("두레매", "물결담"),
        "For {keep} bakery boxes, keep the delivery commitment made to each baker. For {normal}, remove that commitment and schedule delivery using the supplier's regular time. Predict days to {target}.",
        "{keep}행 제과용 상자는 제빵사마다 약속한 배송 기간을 지키세요. {normal}행은 그 약속을 삭제하고 공급사의 일반 기간으로 배송 일정을 잡으세요. {target}행은 며칠 걸릴까요?",
    ),
    (
        ("Gaeulwon", "Dorimok"),
        ("가을원", "도리목"),
        "Individual commitments for {normal} glass orders have been withdrawn. Apply the supplier's standard delivery schedule there. Each {keep} commitment stands. How many days for glass to reach {target}?",
        "{normal}행 유리는 개별 약속이 철회되어 공급사의 표준 배송 일정을 적용합니다. {keep}행은 건별 약속이 유효합니다. 유리가 {target}에 도착하기까지 며칠이 걸릴까요?",
    ),
    (
        ("Sandeulbat", "Narimwon"),
        ("산들밭", "나림원"),
        "Do not use earlier delivery promises on {normal} towel orders. Follow standard supplier times there. For {keep}, use the promise made for each order. Estimate days for towels to {target}.",
        "{normal}행 수건은 이전 배송 약속을 적용하지 말고 공급사의 표준 기간을 따르세요. {keep}행은 주문별 약속을 적용하세요. {target}에 수건을 배송하면 며칠 걸릴까요?",
    ),
    (
        ("Sangnokgil", "Gureumwon"),
        ("상록길", "구름원"),
        "Keep each florist's agreed transit time for vases going to {keep}. In {normal}, individual agreements expire and routine supplier times take effect. How many days for vases to reach {target}?",
        "{keep}행 꽃병은 꽃집마다 합의한 운송 기간을 유지하세요. {normal}에서는 개별 합의가 만료되어 공급사의 통상 기간을 적용합니다. {target}행 꽃병은 며칠이면 도착하나요?",
    ),
    (
        ("Byeolbitdam", "Gyulhyanggil"),
        ("별빛담", "귤향길"),
        "For {normal} phone cases, cancel custom shipping promises and use the ordinary supplier schedule. Every {keep} buyer keeps the delivery period agreed at purchase. Estimate shipping days to {target}.",
        "{normal}행 휴대폰 케이스는 특별 배송 약속을 취소하고 공급사의 일반 일정을 쓰세요. {keep} 구매자는 각자 구매 시 합의한 기간을 유지합니다. {target}행 배송에 며칠 걸릴까요?",
    ),
    (
        ("Daseulwon", "Yeorumgol"),
        ("다슬원", "여름골"),
        "Keep the period promised on every {keep} shipment of honey. The shipping promises for {normal} have ended, so use regular supplier times. How many days for honey to arrive in {target}?",
        "{keep}행 꿀은 배송 건마다 약속한 기간을 지킵니다. {normal}행은 배송 약속이 종료되어 공급사의 통상 기간을 따릅니다. {target}에 꿀이 도착하려면 며칠이 걸릴까요?",
    ),
    (
        ("Boramdam", "Dalgilsup"),
        ("보람담", "달길숲"),
        "The {keep} archive receives its document boxes within the period agreed on each order. For {normal}, drop old guarantees and use standard supplier times. How many days for boxes to {target}?",
        "{keep} 기록관은 문서 상자를 주문마다 합의한 기간 안에 받습니다. {normal} 기록관은 기존 배송 보장을 폐기하고 공급사의 표준 기간을 따릅니다. {target}행 상자는 며칠 걸릴까요?",
    ),
    (
        ("Chorongbat", "Saehanwon"),
        ("초롱밭", "새한원"),
        "For {normal} swim goggles, give the supplier's regular delivery time instead of earlier promises. For {keep}, give the time originally promised to each swimmer. Quote days to {target}.",
        "{normal}행 수경은 기존 약속 대신 공급사의 일반 배송 기간을 안내합니다. {keep}행은 수영 선수마다 처음 약속한 기간을 안내합니다. {target}행 수경은 며칠로 안내할까요?",
    ),
    (
        ("Dasombat", "Chamsolwon"),
        ("다솜밭", "참솔원"),
        "On {normal} orders for chalk, the supplier's regular timetable supersedes the time promised to each teacher. In {keep}, the promised time still holds. How many days for chalk to reach {target}?",
        "{normal}행 분필은 교사마다 약속한 기간을 공급사의 통상 배송 일정으로 대체합니다. {keep}행은 기존 약속이 계속 유효합니다. {target}에 분필이 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Haesoldam", "Seulbitgil"),
        ("해솔담", "슬빛길"),
        "The delivery period agreed with each {keep} buyer still applies to their umbrella order. For {normal}, void that agreement and use standard supplier times. Predict days for umbrellas to {target}.",
        "{keep}행 우산은 구매자마다 합의한 배송 기간이 여전히 유효합니다. {normal}행은 그 합의를 취소하고 공급사의 표준 기간을 따릅니다. {target}행 우산은 며칠 걸릴 것으로 보나요?",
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
