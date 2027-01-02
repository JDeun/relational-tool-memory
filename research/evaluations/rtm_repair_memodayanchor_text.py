"""A second bilingual destination panel with policy-independent city pairs."""

from rtm_repair_memodaycontext_text import _TRAIN

_TEST = (
    (
        ("Toronto", "Quebec City"),
        ("토론토", "퀘벡시티"),
        "In {keep} we still owe each buyer the delivery time on their agreement. In {normal} the supplier's standard time prevails. Estimate shipping days to {target}.",
        "{keep}에서는 구매자별 약정서에 적힌 배송 기간을 지켜야 합니다. {normal}에서는 공급사의 표준 기간이 우선입니다. {target} 배송은 며칠로 잡을까요?",
    ),
    (
        ("Victoria", "Winnipeg"),
        ("빅토리아", "위니펙"),
        "Set the delivery clock by the supplier's usual schedule for {normal} and by the customer's agreed terms for {keep}. How many days does a parcel need to reach {target}?",
        "{normal}행 배송 기간은 공급사의 통상 일정으로, {keep}행은 고객과 합의한 기간으로 정하세요. 소포가 {target}에 닿기까지 며칠이 걸리나요?",
    ),
    (
        ("Edmonton", "Regina"),
        ("에드먼턴", "리자이나"),
        "At the {keep} branch we carry out every individual delivery promise. At the {normal} branch we follow standard supplier times. What is the expected wait in days for {target}?",
        "{keep} 지점은 건별 배송 약속을 모두 이행합니다. {normal} 지점은 공급사의 표준 기간을 따릅니다. {target} 지점의 예상 대기 기간은 며칠입니까?",
    ),
    (
        ("Vancouver", "Hamilton"),
        ("밴쿠버", "해밀턴"),
        "New instructions for the shipping desk. Restore the supplier's normal timing for {normal}. Uphold prior delivery guarantees per order for {keep}. Quote days to {target}.",
        "배송 창구에 안내합니다. {normal}행은 공급사의 통상 기간으로 복귀하세요. {keep}행은 주문마다 기존에 보장한 기간을 지키세요. {target}행은 며칠이라고 안내할까요?",
    ),
    (
        ("Dallas", "Atlanta"),
        ("댈러스", "애틀랜타"),
        "A delivery promise made directly to a customer still counts in {keep}. The supplier's standard schedule overrides it in {normal}. Predict how many days to {target}.",
        "{keep}에서는 고객에게 직접 약속한 배송 기간이 유효합니다. {normal}에서는 그 약속보다 공급사의 표준 일정이 우선합니다. {target}까지 며칠일지 예측하세요.",
    ),
    (
        ("Chicago", "Houston"),
        ("시카고", "휴스턴"),
        "Use regular supplier lead times on parcels marked {normal}. On parcels marked {keep}, use the individual promise already recorded. The parcel says {target}. How many days?",
        "{normal} 표시가 있는 소포는 공급사의 일반 납기를 씁니다. {keep} 표시가 있는 소포는 기록된 개별 약속을 따릅니다. 이번 소포는 {target}행입니다. 배송은 며칠인가요?",
    ),
    (
        ("Miami", "Orlando"),
        ("마이애미", "올랜도"),
        "For {keep} the customer's negotiated delivery period is protected. For {normal} the supplier's ordinary shipping period is in effect. Estimate the wait for {target} in days.",
        "{keep}에서는 고객별로 협의한 배송 기간을 보장합니다. {normal}에서는 공급사의 통상 배송 기간을 적용합니다. {target} 주문은 며칠을 기다려야 할까요?",
    ),
    (
        ("Detroit", "Tampa"),
        ("디트로이트", "탬파"),
        "The {normal} center has returned to the supplier's normal transit time. The {keep} center honors the original delivery period promised to the buyer. How many transit days to {target}?",
        "{normal} 센터는 공급사의 통상 운송 기간으로 돌아갔습니다. {keep} 센터는 구매자와 처음 약속한 배송 기간을 따릅니다. {target}까지 운송에 며칠이 필요할까요?",
    ),
    (
        ("Cleveland", "Raleigh"),
        ("클리블랜드", "롤리"),
        "Check the shipping note. For {keep}, follow the promise written for that buyer. For {normal}, the supplier's default delivery time takes priority. How many days for {target}?",
        "배송 메모를 확인하세요. {keep}행이면 해당 구매자에게 약속한 기간을 따릅니다. {normal}행이면 공급사의 기본 배송 기간이 우선입니다. {target}행은 며칠 걸립니까?",
    ),
    (
        ("Madison", "Richmond"),
        ("매디슨", "리치먼드"),
        "Where {normal} is the destination, ordinary supplier times apply. Where {keep} is the destination, existing personal delivery commitments apply. Days in transit to {target}?",
        "배송지가 {normal}인 때에는 공급사의 일반 기간이 적용됩니다. {keep}인 때에는 기존의 개별 배송 약속이 적용됩니다. {target}까지의 운송 기간은 며칠입니까?",
    ),
    (
        ("Minneapolis", "Toledo"),
        ("미니애폴리스", "털리도"),
        "{keep} staff must meet the shipping time agreed with each buyer. {normal} staff must quote the standard supplier schedule. How many days should staff quote for {target}?",
        "{keep} 담당자는 구매자마다 합의한 배송 기간을 지켜야 합니다. {normal} 담당자는 공급사의 표준 일정을 안내해야 합니다. {target} 담당자는 며칠이라고 답해야 할까요?",
    ),
    (
        ("Brussels", "Antwerp"),
        ("브뤼셀", "앤트워프"),
        "Use the supplier's standard estimate on the {normal} lane. For the {keep} lane preserve the original customer commitment. Estimate the day count on the {target} lane.",
        "{normal} 노선에서는 공급사의 표준 예상 기간을 사용하세요. {keep} 노선에서는 처음 고객에게 약속한 기간을 유지하세요. {target} 노선의 배송 일수를 추정하세요.",
    ),
    (
        ("Strasbourg", "Metz"),
        ("스트라스부르", "메스"),
        "Orders for {keep} stay on the schedules individually promised to recipients. For {normal}, use the supplier's routine shipping calendar. What is the expected transit in days for {target}?",
        "{keep} 주문은 수령인별로 약속한 일정을 그대로 지킵니다. {normal} 주문은 공급사의 통상 배송 일정을 씁니다. {target} 주문은 운송에 며칠 걸릴 것으로 보나요?",
    ),
    (
        ("Copenhagen", "Aarhus"),
        ("코펜하겐", "오르후스"),
        "We use the usual supplier delivery time if a shipment is for {normal}. We keep our earlier promise to the buyer if it is for {keep}. It is for {target}. Estimate days.",
        "{normal}행 화물에는 공급사의 평소 배송 기간을 적용합니다. {keep}행 화물에는 구매자에게 한 기존 약속을 지킵니다. {target}행 화물의 예상 일수는 얼마인가요?",
    ),
    (
        ("Rotterdam", "Leiden"),
        ("로테르담", "레이던"),
        "The terms for {keep} protect the delivery period promised on each sale. For {normal}, the supplier's regular time replaces that period. Predict delivery time in days to {target}.",
        "{keep} 규정에 따르면 판매 건별로 약속한 배송 기간을 보장합니다. {normal}에서는 그 기간을 공급사의 일반 기간으로 바꿉니다. {target}의 예상 배송 기간은 며칠인가요?",
    ),
    (
        ("Luxembourg", "Bruges"),
        ("룩셈부르크", "브뤼헤"),
        "Our {normal} office schedules deliveries by the supplier's normal lead time. Our {keep} office sticks to each customer's agreement. For {target}, what wait in days is expected?",
        "{normal} 사무소는 공급사의 기본 납기에 맞춰 배송 일정을 정합니다. {keep} 사무소는 고객별 약정을 준수합니다. {target} 주문의 예상 대기 일수는 얼마인가요?",
    ),
    (
        ("Helsinki", "Turku"),
        ("헬싱키", "투르쿠"),
        "The delivery period each buyer was promised remains guaranteed for {keep}. For {normal}, standard supplier transit times are back. Estimate days for the parcel headed to {target}.",
        "{keep}에서는 구매자마다 약속받은 배송 기간을 계속 보장합니다. {normal}에서는 다시 공급사의 표준 운송 기간을 씁니다. {target}행 소포의 운송 일수를 추정해 주세요.",
    ),
    (
        ("Tallinn", "Riga"),
        ("탈린", "리가"),
        "A {normal} address calls for ordinary supplier timing. A {keep} address calls for the time previously agreed with that customer. The address is in {target}. How many days to deliver?",
        "{normal} 주소에는 공급사의 일반 기간을 씁니다. {keep} 주소에는 해당 고객과 사전에 합의한 기간을 씁니다. 주소지가 {target}입니다. 배송에 며칠 걸릴까요?",
    ),
    (
        ("Budapest", "Zagreb"),
        ("부다페스트", "자그레브"),
        "Honor the existing delivery pledge on each purchase sent to {keep}. For purchases sent to {normal}, apply normal supplier terms. How many days for a purchase sent to {target}?",
        "{keep}행은 구매 건마다 기존에 약속한 배송 기간을 지키세요. {normal}행은 공급사의 통상 배송 조건을 적용하세요. {target}행 구매 건의 배송 기간은 며칠입니까?",
    ),
    (
        ("Sofia", "Varna"),
        ("소피아", "바르나"),
        "{normal} quotes now reflect the supplier's usual delivery period. In {keep}, we deliver within the period agreed per customer. What number of days applies to this {target} delivery?",
        "{normal}에서는 이제 공급사의 통상 배송 기간을 안내합니다. {keep}에서는 고객별로 합의한 배송 기간을 지킵니다. 이번 {target} 배송에는 며칠을 적용하나요?",
    ),
    (
        ("Belgrade", "Sarajevo"),
        ("베오그라드", "사라예보"),
        "Use the earlier promise on file for every {keep} buyer. Use the supplier's standard transit schedule for every {normal} buyer. How many days will a {target} buyer wait?",
        "{keep} 구매자에게는 기록에 남은 이전 배송 약속을 적용합니다. {normal} 구매자에게는 공급사의 표준 운송 일정을 적용합니다. {target} 구매자는 며칠 기다릴까요?",
    ),
    (
        ("Toulouse", "Dijon"),
        ("툴루즈", "디종"),
        "For every {normal} order, follow the supplier's usual delivery schedule. For {keep}, honor the period originally guaranteed per order. How many days should delivery to {target} take?",
        "{normal}행은 모든 주문에 공급사의 일반 배송 기간을 적용합니다. {keep}행은 건별로 처음 보장한 배송 기간을 지킵니다. {target}행 배송은 며칠로 예상할까요?",
    ),
    (
        ("Grenoble", "Bordeaux"),
        ("그르노블", "보르도"),
        "In {keep} the dispatch team must deliver as promised to each buyer. In {normal} it follows the usual supplier timeline. Give the expected shipping days for {target}.",
        "{keep} 발송팀은 각 구매자에게 약속한 기간을 지킵니다. {normal} 발송팀은 공급사의 통상 일정을 따릅니다. {target} 주문에 필요한 배송 일수를 알려 주세요.",
    ),
    (
        ("Stuttgart", "Bremen"),
        ("슈투트가르트", "브레멘"),
        "At {normal}, the supplier's regular delivery estimate supersedes the individual promise. At {keep}, that promise still holds. What is the delivery estimate for {target} in days?",
        "{normal}에서는 공급사의 일반 배송 기간이 개별 배송 약속에 우선합니다. {keep}에서는 그 약속이 여전히 유효합니다. {target} 배송은 며칠이 걸릴 예정인가요?",
    ),
    (
        ("Cologne", "Leipzig"),
        ("쾰른", "라이프치히"),
        "Work from the customer's recorded delivery agreement for {keep}. Work from the supplier's standard transit estimate for {normal}. How many days should the {target} estimate show?",
        "{keep}행은 기록된 고객별 배송 약정을 기준으로 삼으세요. {normal}행은 공급사의 표준 운송 기간을 기준으로 삼으세요. {target}행 예상 기간은 며칠로 표시할까요?",
    ),
    (
        ("Naples", "Turin"),
        ("나폴리", "토리노"),
        "The {normal} service follows ordinary supplier shipping times for everyone. The {keep} service preserves earlier individual commitments. How many days for a customer in {target}?",
        "{normal} 지역은 모든 고객에게 공급사의 일반 배송 기간을 적용합니다. {keep} 지역은 기존의 개별 약속을 유지합니다. {target} 지역 고객은 며칠을 예상해야 할까요?",
    ),
    (
        ("Palermo", "Genoa"),
        ("팔레르모", "제노바"),
        "Each {keep} shipment is due as originally promised to its recipient. Each {normal} shipment follows the supplier's normal delivery period. Estimate the days until arrival in {target}.",
        "{keep}행 화물은 수령인과 처음 약속한 기간에 맞춰 배송합니다. {normal}행 화물은 공급사의 통상 배송 기간을 따릅니다. {target} 도착까지 예상 일수를 알려 주세요.",
    ),
    (
        ("Venice", "Pisa"),
        ("베네치아", "피사"),
        "Standard supplier transit times apply throughout {normal}. The customer commitments already made are binding throughout {keep}. How many days should we expect in transit to {target}?",
        "{normal} 전역에는 공급사의 표준 운송 기간을 적용합니다. {keep} 전역에서는 기존 고객별 배송 약속을 지킵니다. {target}까지 운송에 며칠을 예상해야 하나요?",
    ),
    (
        ("Jakarta", "Bandung"),
        ("자카르타", "반둥"),
        "For {keep}, base the estimate on the promise each buyer received. For {normal}, base it on the usual supplier transit time. Estimate the shipping days for a {target} purchase.",
        "{keep} 배송은 각 구매자가 받은 약속을 바탕으로 기간을 예상합니다. {normal} 배송은 공급사의 통상 운송 기간을 기준으로 합니다. {target} 구매 건의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Manila", "Cebu"),
        ("마닐라", "세부"),
        "Our delivery guide specifies standard supplier times for {normal} and the time agreed with each buyer for {keep}. How many days for a parcel bound for {target}?",
        "배송 지침에 따라 {normal}에는 공급사의 표준 기간을, {keep}에는 고객과 사전에 합의한 기간을 적용합니다. 목적지가 {target}일 때 며칠 걸릴까요?",
    ),
    (
        ("Sendai", "Yokohama"),
        ("센다이", "요코하마"),
        "Retain the shipping time the buyer was originally promised when sending to {keep}. Use routine supplier terms when sending to {normal}. How many days to send to {target}?",
        "{keep}행이면 구매자에게 처음 약속한 배송 기간을 유지합니다. {normal}행이면 공급사의 통상 조건을 따릅니다. {target}까지 보내는 데 며칠이 걸리나요?",
    ),
    (
        ("Suwon", "Jeonju"),
        ("수원", "전주"),
        "Consult the ordinary supplier timetable for a {normal} address and the standing personal delivery agreement for a {keep} address. Estimate days for this {target} address.",
        "{normal} 주소는 공급사의 일반 일정을, {keep} 주소는 기존의 고객별 배송 약정을 참조하세요. 이번 {target} 주소까지 배송하는 데 며칠이 걸릴까요?",
    ),
)


def _families(split):
    if split == "train":
        return _TRAIN
    if split == "test":
        return _TEST
    raise ValueError("Expected train or test")


def bank(split):
    """Cross families with language, role permutation and final destination."""
    return [
        text.format(keep=names[flip], normal=names[1 - flip], target=names[target])
        for en, ko, a, b in _families(split)
        for names, text in ((en, a), (ko, b))
        for flip in range(2)
        for target in range(2)
    ]


def places(split):
    """Expose the same sorted city pair under both roles and both destinations."""
    return [
        tuple(sorted(names))
        for en, ko, _, _ in _families(split)
        for names in (en, ko)
        for _ in range(4)
    ]
