"""New bilingual policy notices for testing predicted gains from a second read."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Haebitgil", "Neulsoljae"),
        ("해빛길", "늘솔재"),
        "A new shipping rule puts {normal} orders for saxophones on the supplier's usual timetable. The promise to each {keep} buyer survives the change. How many days for a saxophone sent to {target}?",
        "배송 규정이 바뀌어 {normal}행 색소폰은 공급사의 통상 일정에 따릅니다. {keep}행은 구매자에게 개별 약속한 기간이 여전히 유효합니다. {target}행 색소폰은 며칠 만에 도착할까요?",
    ),
    (
        ("Hayanmot", "Oreumgil"),
        ("하얀못", "오름길"),
        "On {keep} orders for handlebars, honor the time quoted to each cyclist. On {normal} orders, replace it with the supplier's usual time. How many days to ship handlebars to {target}?",
        "{keep}행 자전거 핸들은 고객별로 약속한 배송 일수를 지키세요. {normal}행은 그 일수를 공급사의 표준 일수로 바꾸세요. {target}까지 핸들을 보내는 데 며칠 걸릴까요?",
    ),
    (
        ("Mulbitgol", "Sanbomdeul"),
        ("물빛골", "산봄들"),
        "Individual guarantees have been reinstated for cradles going to {keep}. For {normal}, the supplier's regular schedule remains in force. Estimate the number of days for a cradle to reach {target}.",
        "{keep}행 아기 요람은 주문별 배송 보장이 다시 유효해졌습니다. {normal}행은 계속 공급사의 일반 일정을 따릅니다. {target}에 요람이 도착하려면 며칠이 걸릴까요?",
    ),
    (
        ("Sandeulwon", "Byeolbomgil"),
        ("산들원", "별봄길"),
        "We no longer honor custom delivery terms on {normal} orders for barometers. Use standard supplier times there. The individual terms still bind us for {keep}. Quote shipping days to {target}.",
        "{normal}행 기압계는 개별 배송 약정을 폐지하고 공급사 표준 기간을 씁니다. {keep}행은 개별 약정을 계속 지켜야 합니다. {target}행 기압계는 배송 기간을 며칠로 안내하나요?",
    ),
    (
        ("Cheongsolgol", "Gounwon"),
        ("청솔골", "고운원"),
        "For knitting needles sent to {keep}, the agreed delivery time on each receipt still applies. All {normal} orders follow the supplier's published delivery schedule. Give the transit time in days to {target}.",
        "{keep}행 뜨개바늘은 영수증마다 명시한 배송 약정 기간을 따릅니다. {normal}행은 모두 공급사가 공지한 일정을 따릅니다. {target}행 뜨개바늘의 배송 일수는 얼마인가요?",
    ),
    (
        ("Eunbitdam", "Sanmaejae"),
        ("은빛담", "산매재"),
        "New terms for {normal} put the supplier's standard above any delivery agreement for umbrella stands. For {keep}, the agreement with each buyer wins. How many days for a stand to {target}?",
        "새 약관에 따라 {normal}행 우산꽂이는 개별 약정보다 공급사의 표준 배송 기간이 우선합니다. {keep}행은 구매자별 약정이 우선합니다. {target}행 우산꽂이는 며칠 걸릴까요?",
    ),
    (
        ("Bangulwon", "Hanbitdam"),
        ("방울원", "한빛담"),
        "Send all {normal} raincoats on the supplier's default schedule. Do not change the delivery time promised to each {keep} customer. How many days should a raincoat take to reach {target}?",
        "{normal}행 우비는 모두 공급사 기본 일정에 맞춰 보내세요. {keep}행은 고객별로 약속한 배송 기간을 변경하지 마세요. {target}에 우비가 도착하려면 며칠 걸리나요?",
    ),
    (
        ("Daramsup", "Chansolbat"),
        ("다람숲", "찬솔밭"),
        "Despite the new supplier timetable, {keep} buyers of flowerpots retain their original delivery guarantees. In {normal}, the standard timetable now applies. Estimate delivery days to {target}.",
        "공급사 일정이 바뀌어도 {keep}행 화분은 구매자마다 처음 보장한 배송 기간을 지킵니다. {normal}행은 이제 표준 일정을 적용합니다. {target}행 화분은 배송에 며칠이 필요할까요?",
    ),
    (
        ("Areumgol", "Hanadeul"),
        ("아름골", "하나들"),
        "The delivery time on each {keep} order for a bird feeder is binding. For {normal}, disregard that time and use the supplier's routine schedule. How many days for a feeder to reach {target}?",
        "{keep}행 새 모이통은 주문마다 약속한 배송 기간을 지켜야 합니다. {normal}행은 그 기간을 무시하고 공급사의 통상 일정을 씁니다. {target}에 모이통이 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Solmaegil", "Aegijae"),
        ("솔매길", "애기재"),
        "The supplier now ships all {normal} telescopes at its standard speed. Special commitments to individual customers in {keep} remain valid. Give the delivery time in days for a telescope to {target}.",
        "공급사는 이제 {normal}행 망원경을 모두 표준 일정으로 배송합니다. {keep}행은 고객과 따로 맺은 약정이 유효합니다. {target}행 망원경은 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Neulhaegil", "Haechojae"),
        ("늘해길", "해초재"),
        "Check the original promise for each {keep} order of placemats and follow it. On {normal} orders, default supplier times supersede those promises. How many days to send placemats to {target}?",
        "{keep}행 식탁 매트는 주문마다 처음 약속한 배송 기간을 확인해 따르세요. {normal}행에는 그 약속 대신 공급사 기본 기간을 적용하세요. {target}까지 식탁 매트를 보내려면 며칠이 걸릴까요?",
    ),
    (
        ("Yeoulwon", "Serangbat"),
        ("여울원", "세랑밭"),
        "After the merger, {normal} customers receive doorbells on the supplier's usual schedule. For {keep}, we stand by the period promised at checkout. Quote how many days a doorbell takes to reach {target}.",
        "합병 후 {normal}행 초인종은 공급사의 통상 일정으로 배송합니다. {keep}행은 결제할 때 구매자마다 약속한 기간을 지킵니다. {target}행 초인종은 며칠로 안내할까요?",
    ),
    (
        ("Aechowon", "Neulsupgil"),
        ("애초원", "늘숲길"),
        "For a coffee grinder sent to {normal}, report the supplier's regular delivery period. For {keep}, no change is allowed to the time agreed on each order. How many days for a grinder to reach {target}?",
        "{normal}행 커피 분쇄기는 공급사의 일반 배송 기간을 안내하세요. {keep}행은 각 주문에서 합의한 기간을 바꿀 수 없습니다. {target}에 분쇄기가 도착하려면 며칠이 걸릴까요?",
    ),
    (
        ("Boramsup", "Haesoljae"),
        ("보람숲", "해솔재"),
        "The company must honor the original delivery guarantee on each {keep} suitcase lock order. The supplier's standard replaces the guarantee for {normal}. How many days to send a lock to {target}?",
        "{keep}행 여행 가방 자물쇠는 회사가 주문별로 처음 보장한 배송 기간을 지켜야 합니다. {normal}행은 공급사 표준 기간으로 대체합니다. {target}행 자물쇠는 며칠이 걸릴까요?",
    ),
    (
        ("Geumsolgol", "Noeulgil"),
        ("금솔골", "노을길"),
        "For {normal} orders, the supplier's standard time has displaced individual delivery deals for air filters. For {keep} orders, the deals still hold. How many days for a filter going to {target}?",
        "{normal}행 공기 필터는 개별 배송 약정 대신 공급사 표준 기간을 적용합니다. {keep}행은 약정이 여전히 유효합니다. {target}행 필터는 배송에 며칠 걸리나요?",
    ),
    (
        ("Dasomwon", "Soraegil"),
        ("다솜원", "소래길"),
        "For baking scales going to {keep}, enter the lead time agreed with each baker. For {normal}, remove any custom time and enter the supplier's usual time. How many days should we quote for {target}?",
        "{keep}행 제빵용 저울은 제빵사마다 합의한 배송 기간을 입력하세요. {normal}행은 별도 약정을 지우고 공급사의 통상 기간을 입력하세요. {target}행 견적서에는 며칠로 적을까요?",
    ),
    (
        ("Achiwul", "Naraebat"),
        ("아치울", "나래밭"),
        "A {keep} order for a diving mask keeps its promised time, even if the supplier disagrees. For {normal}, the supplier's standard time takes priority. Estimate transit days for a mask to {target}.",
        "{keep}행 잠수 마스크는 공급사와 의견이 달라도 주문마다 약속한 기간을 지킵니다. {normal}행은 공급사 표준 기간이 우선합니다. {target}행 마스크는 며칠이 걸릴까요?",
    ),
    (
        ("Hameulgol", "Namujae"),
        ("하믈골", "나무재"),
        "For {normal}, revoke the delivery guarantees on orders for tool belts and follow the supplier's timetable. For {keep}, each guarantee stays in effect. Quote delivery days for a belt to {target}.",
        "{normal}행 공구 벨트는 배송 보장을 취소하고 공급사 일정을 따르세요. {keep}행은 주문별 보장이 그대로 유효합니다. {target}행 벨트는 배송 기간을 며칠로 안내할까요?",
    ),
    (
        ("Baramwon", "Byeolhaegil"),
        ("바람원", "별해길"),
        "Any special delivery time promised on a {keep} order for a pedal remains in force. A {normal} order goes by the supplier's regular schedule instead. How many days to ship a pedal to {target}?",
        "{keep}행 페달은 주문별로 따로 약속한 배송 기간이 유효합니다. {normal}행은 그 대신 공급사의 일반 일정에 따릅니다. {target}까지 페달을 보내면 며칠 걸리나요?",
    ),
    (
        ("Nalbitdam", "Areumwon"),
        ("날빛담", "아름원"),
        "The latest notice returns {normal} orders for beach chairs to the supplier's default timing. The notice does not cancel the individual promises for {keep}. How many days for a chair to {target}?",
        "새 공지에 따라 {normal}행 해변 의자는 공급사 기본 배송 기간으로 돌아갑니다. 이번 공지로 {keep}행 개별 약속이 취소되지는 않습니다. {target}행 의자는 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Jindalgil", "Bitnawon"),
        ("진달길", "빛나원"),
        "For nutcrackers sent to {normal}, our supplier's ordinary schedule overrides previous promises. For {keep}, honor the time we gave each buyer. How many days to send a nutcracker to {target}?",
        "{normal}행 호두까기는 지난 약속보다 공급사의 통상 일정이 우선합니다. {keep}행은 구매자마다 약속한 기간을 지킵니다. {target}에 호두까기를 보내면 며칠 뒤에 도착하나요?",
    ),
    (
        ("Soeuljae", "Daonwon"),
        ("소을재", "다온원"),
        "At the {keep} branch, each agreed shipping period for a projector is protected. The {normal} branch has switched to standard supplier times. Give the number of days for a projector to reach {target}.",
        "{keep}행 프로젝터는 주문별 배송 약정 기간을 보장합니다. {normal}행은 공급사 표준 기간으로 전환했습니다. {target}에 프로젝터가 도착하려면 며칠이 필요하나요?",
    ),
    (
        ("Jamyeonggil", "Hanseombat"),
        ("자명길", "한섬밭"),
        "Orders for rain boots going to {keep} are exempt from the switch to supplier times. Keep each buyer's guarantee there. For {normal}, use regular supplier times. How many days to {target}?",
        "{keep}행 장화는 공급사 일정으로 전환하지 않고 구매자별 배송 보장을 유지합니다. {normal}행은 공급사의 일반 기간을 씁니다. {target}행 장화의 배송 기간은 며칠인가요?",
    ),
    (
        ("Dotori", "Gamnugol"),
        ("도토리", "감누골"),
        "All {normal} orders for pencil sharpeners now follow the supplier's standard schedule. The change leaves the promise on each {keep} order intact. Estimate the number of days to ship to {target}.",
        "{normal}행 연필깎이는 이제 모두 공급사의 표준 일정에 따릅니다. 이번 변경 후에도 {keep}행은 주문별 배송 약속을 지킵니다. {target}까지 연필깎이를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Dolmaegil", "Gyeoulbat"),
        ("돌매길", "겨울밭"),
        "Quote regular supplier times for blankets sent to {normal}, even on orders with a separate agreement. For {keep}, the agreed time comes first. What is the shipping time in days to {target}?",
        "{normal}행 담요는 별도 약정이 있어도 공급사의 일반 기간으로 안내하세요. {keep}행은 개별 약정이 우선입니다. {target}행 담요의 배송 기간은 며칠인가요?",
    ),
    (
        ("Soraegol", "Mirinae"),
        ("소래골", "미리내"),
        "For {keep}, the delivery period agreed with each buyer of a magnifier still applies. The supplier's current timetable replaces that agreement in {normal}. How many days for a magnifier to {target}?",
        "{keep}행 돋보기는 구매자별로 합의한 배송 기간이 여전히 유효합니다. {normal}행은 그 합의를 공급사의 현행 표준 일정으로 대체합니다. {target}행 돋보기는 며칠 걸릴까요?",
    ),
    (
        ("Gounsup", "Onyubat"),
        ("고운숲", "온유밭"),
        "The new terms require us to meet each {keep} buyer's original delivery deadline for a sled. For {normal}, they require the usual supplier schedule. How many days for a sled to reach {target}?",
        "새 약관에 따라 {keep}행 썰매는 구매자마다 처음 약속한 배송 기한을 지켜야 합니다. {normal}행은 공급사의 통상 일정을 따라야 합니다. {target}에 썰매가 도착하려면 며칠이 걸리나요?",
    ),
    (
        ("Dalgiljae", "Yeonduwon"),
        ("달길재", "연두원"),
        "Assign standard supplier delivery to milk frothers bound for {normal}. Leave the agreed period on every {keep} order alone. How many days should we quote for a frother bound for {target}?",
        "{normal}행 우유 거품기는 공급사 표준 배송으로 지정하세요. {keep}행은 각 주문에서 합의한 기간을 그대로 두세요. {target}행 거품기는 며칠로 안내할까요?",
    ),
    (
        ("Bamhaegil", "Baramdam"),
        ("밤해길", "바람담"),
        "Do not let the new supplier schedule alter the delivery period agreed on a {keep} order for a mailbox. Apply that schedule to {normal} orders. How many days to deliver a mailbox to {target}?",
        "공급사 새 일정이 나왔어도 {keep}행 우편함은 주문마다 약속한 배송 기간을 바꾸지 마세요. {normal}행에는 그 일정을 적용하세요. {target}에 우편함을 배송하는 데 며칠이 걸릴까요?",
    ),
    (
        ("Nadalsup", "Haeyugil"),
        ("나달숲", "해유길"),
        "The supplier's standard delivery period is now mandatory for {normal} shipments of hiking poles. For {keep}, we guarantee each hiker the agreed time. How many days to send poles to {target}?",
        "{normal}행 등산 스틱은 이제 공급사 표준 배송 기간을 의무적으로 적용합니다. {keep}행은 등산객마다 합의한 기간을 보장합니다. {target}행 스틱은 며칠이면 도착할까요?",
    ),
    (
        ("Haneulgol", "Moraewon"),
        ("하늘골", "모래원"),
        "Calculate the wait for {normal} bread baskets from the supplier's schedule, ignoring individual terms. For {keep}, follow the promise on each order. How many days to deliver a basket to {target}?",
        "{normal}행 빵 바구니는 개별 약정을 무시하고 공급사 일정으로 배송 기간을 계산하세요. {keep}행은 주문별 약속을 따르세요. {target}까지 바구니를 배송하려면 며칠이 걸리나요?",
    ),
    (
        ("Dalbitgil", "Yeonhaejae"),
        ("달빛길", "연해재"),
        "For {keep} shipments of tuning forks, the time promised to each musician still counts. No such promise applies for {normal}, where supplier times govern. How many days for delivery to {target}?",
        "{keep}행 소리굽쇠는 연주자마다 약속한 배송 기간을 유지합니다. {normal}행에는 그 약속이 적용되지 않아 공급사 일정을 따릅니다. {target}행 소리굽쇠는 며칠로 안내할까요?",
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
