"""Unseen shipping notices for independent tests of voluntary second reads."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Bongmaejae", "Gamnamgol"),
        ("봉매재", "감남골"),
        "Our contract protects each {keep} customer's agreed delivery time for staplers. A new clause puts {normal} orders on the supplier's standard schedule. How many days for a stapler to {target}?",
        "계약에 따라 {keep}행 스테이플러는 고객마다 합의한 배송 기간을 보장합니다. 새 조항이 적용되는 {normal}행은 공급사 표준 일정을 따릅니다. {target}행 스테이플러는 며칠이면 도착하나요?",
    ),
    (
        ("Geumsaegil", "Garamwon"),
        ("금새길", "가람원"),
        "For hinges bound for {normal}, replace each agreed delivery time with the supplier's usual lead time. Follow each agreement for {keep}. How many days should we quote for hinges to {target}?",
        "{normal}행 경첩은 약정서에 적힌 일수를 공급사의 통상 배송 일수로 바꾸세요. {keep}행은 개별 약정서를 따르세요. {target}행 경첩은 며칠로 안내할까요?",
    ),
    (
        ("Hangyuljae", "Choyeondam"),
        ("한결재", "초연담"),
        "The depot can no longer ship mops to {normal} on individual terms. Use the supplier's regular timetable there. Meet the original commitments for {keep}. Estimate days for a mop to {target}.",
        "이제 물류센터에서 {normal}행 대걸레는 개별 약정 대신 공급사의 일반 일정으로 보냅니다. {keep}행은 처음 약속을 지킵니다. {target}에 대걸레를 보내면 며칠이 걸릴까요?",
    ),
    (
        ("Nabigil", "Sandeulgol"),
        ("나비길", "산들골"),
        "When filling a {keep} order for harmonicas, retain the delivery time agreed with the player. When filling a {normal} order, use the supplier's standard. How many days to send a harmonica to {target}?",
        "{keep}행 하모니카는 연주자와 따로 정한 배송 기간을 유지하세요. {normal}행은 공급사 표준 기간을 적용하세요. {target}까지 하모니카를 보내려면 며칠 걸리나요?",
    ),
    (
        ("Horongjae", "Solmaedam"),
        ("호롱재", "솔매담"),
        "A supplier timetable now governs all lawn mowers sent to {normal}. That rule excludes {keep}, where every buyer keeps the delivery time they secured. How many days to deliver a mower to {target}?",
        "{normal}행 잔디깎이는 모두 공급사 일정에 맞춰 배송합니다. {keep}행은 적용 대상에서 제외되어 구매자별 약정 기간이 유지됩니다. {target}행 잔디깎이는 배송에 며칠이 필요할까요?",
    ),
    (
        ("Yeonmaewon", "Damulgil"),
        ("연매원", "다물길"),
        "Frozen dumplings bound for {keep} still carry each restaurant's delivery guarantee. The supplier's standard time takes over on the {normal} route. Quote the delivery time in days to {target}.",
        "{keep}행 냉동 만두는 식당마다 보장한 배송 기간이 여전히 유효합니다. {normal}행은 공급사 표준 기간으로 전환합니다. {target}행 냉동 만두는 며칠로 안내하나요?",
    ),
    (
        ("Hyangnamgol", "Bamgoljae"),
        ("향남골", "밤골재"),
        "We withdrew each surfer's special delivery terms for {normal} surfboards and adopted the supplier's standard. We renewed those terms for {keep}. How many days until a board reaches {target}?",
        "{normal}행 서핑보드는 고객별 특별 배송 약정을 철회하고 공급사 표준 기간을 도입했습니다. {keep}행은 기존 약정을 갱신했습니다. {target}행 서핑보드는 며칠 만에 도착하나요?",
    ),
    (
        ("Norandeul", "Chamsoldam"),
        ("노란들", "참솔담"),
        "For each {keep} comb order, the time we promised at checkout is binding. For {normal}, the supplier's normal schedule overrides the payment record. How many days for combs sent to {target}?",
        "{keep}행 빗은 결제할 때 주문별로 약속한 기간에 배송해야 합니다. {normal}행은 결제 기록보다 공급사의 일반 일정이 우선합니다. {target}에 빗을 보내면 며칠 뒤에 도착할까요?",
    ),
    (
        ("Uriseom", "Moraesup"),
        ("우리섬", "모래숲"),
        "Every {keep} order for a boat anchor qualifies for the delivery time the owner negotiated. For {normal}, go by the supplier's standard time alone. How many days to deliver an anchor to {target}?",
        "{keep}행 닻은 선주마다 협의한 배송 기간을 인정합니다. {normal}행은 공급사 표준 기간만 따릅니다. {target}행 닻의 배송 일수는 얼마일까요?",
    ),
    (
        ("Sandeulmot", "Daragol"),
        ("산들못", "다라골"),
        "Under the new tariff, {normal} shipments of contact lenses follow the usual supplier timetable. In {keep}, we must meet each order's guarantee. How many days to send lenses to {target}?",
        "새 요금제에 따라 {normal}행 콘택트렌즈는 공급사의 통상 일정으로 배송합니다. {keep}행은 주문별로 보장한 기간을 지켜야 합니다. {target}에 렌즈가 도착하려면 며칠 걸리나요?",
    ),
    (
        ("Cheongmagol", "Dalbomwon"),
        ("청마골", "달봄원"),
        "A change of warehouse leaves {keep} salt shaker orders on their agreed delivery terms. The move puts {normal} on the supplier's ordinary schedule. How many days for a shaker to reach {target}?",
        "창고를 옮겨도 {keep}행 소금통은 주문별 배송 약정을 따릅니다. 창고 이전 후 {normal}행은 공급사의 일반 일정을 따릅니다. {target}행 소금통은 며칠 만에 도착할까요?",
    ),
    (
        ("Neulbomdam", "Aegigol"),
        ("늘봄담", "애기골"),
        "If crayons go to {normal}, erase the custom estimate and quote the supplier's standard time. If they go to {keep}, honor the promise made to the school. How many days to ship crayons to {target}?",
        "{normal}행 크레용은 별도 견적을 지우고 공급사 표준 기간으로 안내하세요. {keep}행은 학교마다 약속한 배송 기간을 지키세요. {target}까지 크레용을 보내면 며칠이 걸리나요?",
    ),
    (
        ("Deulsaemgil", "Meorugil"),
        ("들샘길", "머루길"),
        "The supplier's published timetable is now the only option for pendants sent to {normal}. For {keep}, our commitment to each buyer stands. How many days for a pendant to arrive in {target}?",
        "{normal}행 펜던트는 이제 공급사가 공지한 일정만 적용합니다. {keep}행은 구매자별 최초 배송 약정이 유효합니다. {target}에 펜던트가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Dallaebat", "Seonsolgol"),
        ("달래밭", "선솔골"),
        "For {keep}, the club's agreed time for each table tennis net survives the policy change. For {normal}, apply the supplier's standard time. What is the delivery time in days for a net to {target}?",
        "{keep}행 탁구 네트는 방침이 바뀌어도 동호회와 개별 합의한 기간을 지킵니다. {normal}행은 공급사 표준 기간을 씁니다. {target}행 탁구 네트는 배송에 며칠이 걸리나요?",
    ),
    (
        ("Geumbitgol", "Gureumdam"),
        ("금빛골", "구름담"),
        "Thermometers sent to {keep} are covered by the delivery period on each original order. Those terms have expired in {normal}, so use normal supplier times. How many days for delivery to {target}?",
        "{keep}행 온도계는 각 주문서에 처음 명시한 배송 기간을 보장합니다. {normal}행은 그 약정이 만료되어 공급사의 일반 기간을 따릅니다. {target}행 온도계는 며칠이면 도착할까요?",
    ),
    (
        ("Haedalwon", "Oseungjae"),
        ("해달원", "오승재"),
        "All {normal} orders for shredders have moved to the supplier's default schedule. No such change applies to {keep}, where individual guarantees remain. Quote delivery days for a shredder to {target}.",
        "{normal}행 문서 세단기는 모두 공급사 기본 일정으로 옮겼습니다. {keep}행에는 이번 변경이 적용되지 않아 개별 보장이 유지됩니다. {target}행 세단기는 며칠로 안내할까요?",
    ),
    (
        ("Onyugol", "Mulbitdam"),
        ("온유골", "물빛담"),
        "In {normal}, the supplier's standard lead time has replaced all special promises for shoelaces. In {keep}, we are still bound by each promise. How many days should we allow for laces to {target}?",
        "{normal}행 신발 끈은 모든 특별 약정을 공급사 표준 배송 기간으로 대체했습니다. {keep}행은 개별 약속을 계속 지켜야 합니다. {target}행 신발 끈은 배송에 며칠을 잡아야 할까요?",
    ),
    (
        ("Saessakbat", "Gaeulgil"),
        ("새싹밭", "가을길"),
        "For pinwheels sent to {keep}, the time on the buyer's order takes precedence over the standard. For {normal}, apply the supplier's normal schedule. How many days to deliver a pinwheel to {target}?",
        "{keep}행 바람개비는 주문서마다 약속한 배송 기간이 표준보다 우선합니다. {normal}행은 공급사의 통상 일정을 적용합니다. {target}에 바람개비가 도착하려면 며칠 걸리나요?",
    ),
    (
        ("Cheongsolwon", "Saebitwon"),
        ("청솔원", "새빛원"),
        "The terms for erasers say to honor the time agreed with each {keep} buyer. For {normal}, they say to follow the supplier's regular schedule instead. Give the delivery time in days to {target}.",
        "지우개 배송 약관에 따라 {keep}행은 구매자마다 합의한 기간을 지킵니다. {normal}행은 그 대신 공급사의 일반 일정을 따릅니다. {target}행 지우개는 며칠 만에 도착하나요?",
    ),
    (
        ("Gounmot", "Saeromgil"),
        ("고운못", "새롬길"),
        "On the {normal} route, the regular supplier timetable supersedes any delivery promise for stickers. For {keep}, the original promise to each buyer stands. How many days for stickers to {target}?",
        "{normal}행 스티커에는 별도 약속 대신 공급사의 통상 배송 일정을 적용합니다. {keep}행은 구매자별로 처음 한 약속이 유효합니다. {target}행 스티커는 며칠이 걸릴까요?",
    ),
    (
        ("Hyangsoljae", "Danpunggil"),
        ("향솔재", "단풍길"),
        "Reinstate the shipping time promised to each {keep} team for shuttlecocks. Keep {normal} orders on the supplier's standard timetable. How many days should we quote for shuttlecocks sent to {target}?",
        "{keep}행 셔틀콕은 팀마다 약속했던 배송 기간을 다시 적용하세요. {normal}행은 공급사 표준 일정을 유지하세요. {target}행 셔틀콕은 며칠로 안내하면 될까요?",
    ),
    (
        ("Haeuldam", "Byeolbitwon"),
        ("해울담", "별빛원"),
        "The supplier now requires its usual timetable for {normal} shipments of spatulas. In {keep}, the delivery time negotiated by each kitchen still applies. How many days to ship a spatula to {target}?",
        "이제 {normal}행 뒤집개는 공급사의 요청에 따라 통상 일정으로 배송합니다. {keep}행은 주방마다 협의한 배송 기간이 유효합니다. {target}까지 뒤집개를 보내려면 며칠이 걸릴까요?",
    ),
    (
        ("Saehangil", "Sogeumgol"),
        ("새한길", "소금골"),
        "Delivery commitments on {normal} bagel orders no longer apply. Use standard supplier times. For {keep}, the bakery will meet the promise on each order. Estimate days for bagels going to {target}.",
        "{normal}행 베이글은 개별 배송 약속이 종료되어 공급사 표준 기간을 따릅니다. {keep}행은 제빵소에서 주문별 약속을 지킵니다. {target}에 베이글이 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Dalbitjae", "Borimwon"),
        ("달빛재", "보림원"),
        "For floor tiles sent to {keep}, follow the terms we agreed with the installer. A new rule assigns the supplier's usual delivery time to every {normal} order. How many days for tiles to {target}?",
        "{keep}행 바닥 타일은 시공업자와 개별 합의한 배송 기간을 따르세요. 새 규정으로 {normal}행은 모두 공급사의 통상 기간을 적용합니다. {target}행 타일은 며칠이면 도착할까요?",
    ),
    (
        ("Sanmaegil", "Byeolnaegol"),
        ("산매길", "별내골"),
        "A {normal} address means the supplier's standard time applies to tripods, regardless of prior agreements. At a {keep} address each agreement holds. Quote transit days for a tripod to {target}.",
        "{normal}행 삼각대는 기존 약정과 관계없이 공급사 표준 기간을 씁니다. {keep}행은 개별 약정이 유효합니다. {target}에 삼각대를 배송하려면 며칠이 필요하나요?",
    ),
    (
        ("Saeromwon", "Haedalgil"),
        ("새롬원", "해달길"),
        "Keep the individual transit promises for clarinet reeds bound for {keep}. Switch every {normal} order to the timetable our supplier normally uses. How many days should reeds take to reach {target}?",
        "{keep}행 클라리넷 리드는 주문별 배송 약속을 유지하세요. {normal}행은 모두 공급사가 평소에 쓰는 일정으로 바꾸세요. {target}에 리드가 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Garamgil", "Dolsomjae"),
        ("가람길", "돌솜재"),
        "The change to standard supplier delivery includes all {normal} orders for sponges. It excludes {keep}, where we must honor each agreed delivery time. How many days for sponges sent to {target}?",
        "공급사 표준 배송으로 바뀌는 주문에는 {normal}행 스펀지가 모두 포함됩니다. {keep}행은 제외되므로 개별 약정 기간을 지켜야 합니다. {target}행 스펀지는 배송에 며칠이 걸리나요?",
    ),
    (
        ("Saemulsup", "Dalbomgil"),
        ("새물숲", "달봄길"),
        "Even if the supplier's timetable changes, the promise on a {keep} order for buttons is final. Use the supplier's standard for {normal} orders. Estimate the number of days to send buttons to {target}.",
        "공급사 일정이 바뀌어도 {keep}행 단추는 주문마다 약속한 배송 기간이 확정된 상태입니다. {normal}행은 공급사 표준 기간을 따릅니다. {target}까지 단추를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Seolsongjae", "Dalgolwon"),
        ("설송재", "달골원"),
        "The orchard will meet its individual commitments for {keep} apricot shipments. As for {normal}, only the supplier's ordinary schedule applies now. How many days until apricots arrive in {target}?",
        "과수원은 {keep}행 살구를 주문별로 약속한 기간에 배송합니다. {normal}행은 이제 공급사의 일반 일정만 적용합니다. {target}에 살구가 도착하기까지 며칠 걸리나요?",
    ),
    (
        ("Haegaegol", "Sangolbat"),
        ("해개골", "산골밭"),
        "Use the supplier's standard schedule for domino sets going to {normal} despite earlier guarantees. The guarantees still apply to each {keep} order. Predict delivery days for a set going to {target}.",
        "{normal}행 도미노 세트는 기존 보장 내역이 있어도 공급사 표준 일정을 쓰세요. {keep}행은 주문별로 보장한 기간이 여전히 유효합니다. {target}행 도미노 세트는 며칠 걸릴까요?",
    ),
    (
        ("Chorokgil", "Harangdam"),
        ("초록길", "하랑담"),
        "A separate agreement governs the delivery of each drill ordered for {keep}. For {normal}, discard such agreements and use the supplier's standard time. How many days for a drill to {target}?",
        "{keep}행 전동 드릴은 주문별로 따로 맺은 배송 약정을 적용합니다. {normal}행은 그 약정을 폐기하고 공급사 표준 기간을 씁니다. {target}행 전동 드릴은 며칠 뒤에 도착할까요?",
    ),
    (
        ("Chamsaegol", "Danbiwon"),
        ("참새골", "단비원"),
        "Special terms for brooms sent to {normal} have expired. Use the supplier's usual schedule there. For {keep}, honor the agreed time on each sale. How many days for a broom to {target}?",
        "{normal}행 빗자루는 예외 적용이 끝나 공급사의 통상 일정으로 배송합니다. {keep}행은 판매할 때 주문별로 합의한 기간을 지킵니다. {target}행 빗자루의 배송 일수는 얼마인가요?",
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
