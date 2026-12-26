"""Unseen bilingual notices about supplier schedules and prior commitments."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Deulbitgol", "Solmaejae"),
        ("들빛골", "솔매재"),
        "Our new policy puts ukuleles going to {normal} on the supplier's regular schedule. For {keep}, musicians may still count on the delivery times we promised them. How many days to {target}?",
        "새 방침에 따라 {normal}행 우쿨렐레는 공급사의 일반 일정으로 배송합니다. {keep}행은 연주자마다 약속한 기간을 계속 지킵니다. {target}행 우쿨렐레는 며칠로 안내할까요?",
    ),
    (
        ("Bomnaejae", "Gasilwon"),
        ("봄내재", "가실원"),
        "For avocados sent to {keep}, the delivery commitment to each grocer takes priority. For {normal}, the supplier's timetable has replaced those commitments. How many days for avocados to reach {target}?",
        "{keep}행 아보카도는 식료품점마다 따로 맺은 배송 약정이 우선입니다. {normal}행은 그 약정 대신 공급사 일정을 따릅니다. {target}에 아보카도가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Chambitdam", "Danbigil"),
        ("참빛담", "단비길"),
        "On {keep} orders for bicycle pumps, use the delivery period recorded for each rider. On {normal} orders, strike that period and use the supplier's usual one. Estimate days for a pump to {target}.",
        "{keep}행 자전거 펌프는 고객별로 약속해 둔 배송 기간을 쓰세요. {normal}행은 그 기간을 지우고 공급사의 통상 기간을 쓰세요. {target}행 펌프는 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Chamsaewon", "Raonjae"),
        ("참새원", "라온재"),
        "A {normal} address puts a thimble order on the standard supplier schedule, even with a prior agreement. For {keep}, honor the original agreement with each tailor. How many days to {target}?",
        "{normal}행 골무는 이전 약정이 있어도 공급사 표준 일정에 맞추세요. {keep}행은 재단사와 개별 합의한 기간을 지키세요. {target}까지 골무를 보내려면 며칠 걸리나요?",
    ),
    (
        ("Naraeseom", "Hongmaegil"),
        ("나래섬", "홍매길"),
        "For {keep} soccer cleats, our promise to each player still holds. The team in {normal} has agreed to switch all orders to regular supplier times. How many days to deliver cleats to {target}?",
        "{keep}행 축구화는 선수별로 약속한 배송 기간이 계속 유효합니다. {normal}행은 구단과 합의해 모두 공급사 일반 기간으로 바꿨습니다. {target}행 축구화는 며칠 만에 도착하나요?",
    ),
    (
        ("Mureungdam", "Hayeonggol"),
        ("무릉담", "하영골"),
        "For a whisk going to {normal}, read the supplier's timetable and set aside any custom delivery terms. For {keep}, those individual terms apply. Give the shipping time in days for a whisk to {target}.",
        "{normal}행 거품기는 별도 배송 약정을 적용하지 않고 공급사 일정을 따릅니다. {keep}행은 개별 약정이 유효합니다. {target}행 거품기의 배송 기간은 며칠인가요?",
    ),
    (
        ("Haechanwon", "Daramsil"),
        ("해찬원", "다람실"),
        "Keep the time each restaurant secured when it ordered napkins for {keep}. Change deliveries to {normal} to the supplier's standard schedule. How many days for napkins to reach {target}?",
        "{keep}행 냅킨은 식당마다 주문할 때 보장받은 기간을 유지하세요. {normal}행은 공급사 표준 배송 일정으로 바꾸세요. {target}에 냅킨이 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Yangjigol", "Dalbitwon"),
        ("양지골", "달빛원"),
        "The supplier's standard lead time now covers all {normal} bar stools. The update does not cancel individual shipping guarantees for {keep}. How many days for a stool ordered for {target}?",
        "{normal}행 바 의자에는 이제 모두 공급사 표준 기간을 적용합니다. 이번 변경으로 {keep}행 주문별 배송 보장이 취소되지는 않습니다. {target}행 의자는 며칠이면 도착할까요?",
    ),
    (
        ("Oreumdam", "Pulipgil"),
        ("오름담", "풀잎길"),
        "On {normal} orders for tambourines, the supplier's usual delivery period supersedes promises made at the store. On {keep} orders, stand by each promise. How many days to send one to {target}?",
        "{normal}행 탬버린은 매장에서 한 약속보다 공급사의 통상 배송 기간이 우선합니다. {keep}행은 주문마다 한 약속을 지킵니다. {target}까지 탬버린을 보내면 며칠 걸릴까요?",
    ),
    (
        ("Susupgil", "Bongseongwon"),
        ("수숲길", "봉성원"),
        "For {keep} souvenir magnets, the terms of each sale guarantee the promised shipping time. The supplier's regular schedule takes effect for {normal}. Quote the number of days for magnets to {target}.",
        "{keep}행 기념 자석은 판매할 때 고객과 약속한 배송 기간을 보장합니다. {normal}행에는 공급사의 일반 일정을 적용합니다. {target}행 자석은 며칠로 안내할까요?",
    ),
    (
        ("Haeulgil", "Araegol"),
        ("해울길", "아래골"),
        "Our supplier sets the standard delivery time for all {normal} microphone orders. Only {keep} orders retain the delivery commitments negotiated with each singer. How many days to ship to {target}?",
        "{normal}행 마이크는 예외 없이 공급사가 정한 표준 기간으로 배송합니다. {keep}행에만 가수마다 협의한 배송 약정이 남았습니다. {target}에 마이크를 보내면 며칠 뒤에 도착하나요?",
    ),
    (
        ("Saramgil", "Gamnamjae"),
        ("사람길", "감남재"),
        "Each {keep} leash order must arrive within the time we agreed with the owner. For {normal}, the supplier's regular schedule replaces that agreement. How many days for a leash going to {target}?",
        "{keep}행 반려견 목줄은 보호자와 개별 합의한 기간 안에 배송해야 합니다. {normal}행은 그 약정을 공급사의 일반 일정으로 대체합니다. {target}행 목줄은 배송에 며칠 걸릴까요?",
    ),
    (
        ("Dallaegil", "Naraesup"),
        ("달래길", "나래숲"),
        "For zippers going to {keep}, use the promised number of days on the order form. For {normal}, ignore that figure and check the supplier's standard time. How many days for zippers to {target}?",
        "{keep}행 지퍼는 각 주문서에 약속한 배송 일수를 쓰세요. {normal}행은 그 숫자를 무시하고 공급사 표준 기간을 적용하세요. {target}행 지퍼는 며칠로 안내할까요?",
    ),
    (
        ("Yeondujae", "Doldamgil"),
        ("연두재", "돌담길"),
        "The vineyards have dropped their individual delivery agreements for {normal} grapes. Use the usual supplier timetable there. The agreements still apply for {keep}. How many days for grapes to {target}?",
        "{normal}행 포도는 농가별 배송 약정을 폐지하고 공급사의 통상 일정을 따릅니다. {keep}행은 개별 약정이 여전히 유효합니다. {target}에 포도가 도착하려면 며칠이 필요할까요?",
    ),
    (
        ("Haeundam", "Kkotnaegil"),
        ("해운담", "꽃내길"),
        "For wind chimes sent to {normal}, follow the supplier's ordinary schedule without exception. For {keep}, keep the delivery time agreed at purchase. How many days to send a chime to {target}?",
        "{normal}행 풍경은 예외 없이 공급사의 일반 일정에 맞춰 배송하세요. {keep}행은 구매 시 개별 약속한 기간을 지키세요. {target}까지 풍경을 보내는 데 며칠 걸릴까요?",
    ),
    (
        ("Gureumnae", "Dallaegol"),
        ("구름내", "달래골"),
        "Despite the seasonal rush, we will honor the shipping time on each {keep} wreath order. For {normal}, the supplier's standard time overrides it. How many days for a wreath sent to {target}?",
        "성수기에도 {keep}행 화환은 주문마다 약속한 배송 기간을 지킵니다. {normal}행은 공급사 표준 기간이 우선입니다. {target}행 화환은 며칠 만에 도착하나요?",
    ),
    (
        ("Maehwawon", "Pureungil"),
        ("매화원", "푸른길"),
        "The agreement with each {keep} buyer of satin ribbon is still in force. Buyers in {normal} now get the supplier's standard delivery period. Give the expected transit time in days to {target}.",
        "{keep}행 새틴 리본은 구매자와 개별 체결한 배송 약정이 유효합니다. {normal}행은 이제 공급사의 표준 기간을 적용합니다. {target}행 리본의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Dalpunggil", "Bamsolgung"),
        ("달풍길", "밤솔궁"),
        "We have switched {normal} puzzle orders from individual shipping terms to the supplier's timetable. For {keep}, leave each family's delivery guarantee intact. How many days for a puzzle to {target}?",
        "{normal}행 퍼즐은 개별 배송 약정에서 공급사 일정으로 바꿨습니다. {keep}행은 가정마다 보장한 배송 기간을 유지하세요. {target}행 퍼즐은 며칠이 걸릴까요?",
    ),
    (
        ("Sandeuljae", "Dolseomgil"),
        ("산들재", "돌섬길"),
        "The supplier's delivery schedule governs {normal} stencils. For {keep}, we reinstated the terms agreed with each artist before the schedule changed. How many days should a stencil take to reach {target}?",
        "{normal}행 스텐실 도안은 공급사의 배송 일정을 따릅니다. {keep}행은 일정 변경 전에 작가와 개별 합의한 기간을 복원했습니다. {target}에 도안이 도착하려면 며칠이 걸릴까요?",
    ),
    (
        ("Sureomgil", "Baekmagol"),
        ("수럼길", "백마골"),
        "Each ladder sent to {keep} qualifies for the shipping time on its original agreement. No agreement overrides the usual supplier timetable in {normal}. How many days to deliver a ladder to {target}?",
        "{keep}행 사다리는 원래 약정서에 적힌 배송 기간을 적용합니다. {normal}행은 약정 여부와 관계없이 공급사의 통상 일정을 따릅니다. {target}행 사다리는 며칠이면 도착하나요?",
    ),
    (
        ("Choranwon", "Haneulwon"),
        ("초란원", "하늘원"),
        "The club has accepted regular supplier delivery for every racket bound for {normal}. For {keep}, we must still meet each player's promised time. Quote the shipping time in days to {target}.",
        "구단과 합의해 {normal}행 라켓은 모두 공급사의 일반 일정에 맞춰 배송합니다. {keep}행은 선수마다 약속한 기간을 지켜야 합니다. {target}행 라켓은 며칠로 안내하나요?",
    ),
    (
        ("Chowolgil", "Yeonbitgol"),
        ("초월길", "연빛골"),
        "A new supplier timetable leaves the guarantee on each {keep} sundial order unchanged. For {normal}, the new timetable replaces earlier guarantees. How many days to send a sundial to {target}?",
        "공급사가 일정을 바꿔도 {keep}행 해시계는 주문별 배송 보장을 유지합니다. {normal}행은 기존 보장 대신 새 일정을 적용합니다. {target}에 해시계를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Noksugil", "Mirujae"),
        ("녹수길", "미루재"),
        "Do not replace the negotiated delivery period on a {keep} bracelet order. For {normal}, replace it with the supplier's standard period. How many days should we quote for a bracelet to {target}?",
        "{keep}행 팔찌는 주문별로 협의한 배송 기간을 바꾸지 마세요. {normal}행은 그 기간을 공급사 표준 기간으로 바꾸세요. {target}행 팔찌는 며칠로 안내할까요?",
    ),
    (
        ("Moranbat", "Hunminwon"),
        ("모란밭", "훈민원"),
        "With the special offer over, {normal} cassette orders revert to the supplier's default schedule. For {keep}, we still honor each original delivery promise. How many days to ship a cassette to {target}?",
        "행사가 끝나 {normal}행 카세트테이프는 공급사 기본 일정으로 돌아갑니다. {keep}행은 행사 종료 후에도 구매자마다 약속한 기간을 지킵니다. {target}까지 테이프를 배송하려면 며칠 걸릴까요?",
    ),
    (
        ("Hanbitjae", "Bitmaejae"),
        ("한빛재", "빛매재"),
        "For safety helmets sent to {keep}, we owe each crew the delivery period in its contract. For {normal}, apply the ordinary supplier timetable to every crew. Estimate delivery days to {target}.",
        "{keep}행 안전모는 작업반마다 계약한 배송 기간을 지켜야 합니다. {normal}행은 모든 작업반에 공급사의 통상 일정을 적용합니다. {target}행 안전모는 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Eunhasup", "Haeungol"),
        ("은하숲", "해운골"),
        "Under the revised terms, buckles for {normal} ship on the supplier's regular schedule. For {keep}, the factory must honor its promise to each customer. How many days for buckles sent to {target}?",
        "개정 약관에 따라 {normal}행 버클은 공급사의 일반 일정으로 배송합니다. {keep}행은 공장에서 고객별로 약속한 기존 기간을 지켜야 합니다. {target}행 버클은 며칠 뒤에 도착하나요?",
    ),
    (
        ("Byeolchaejae", "Neulbitgol"),
        ("별채재", "늘빛골"),
        "Check the individual delivery guarantee for each {keep} skateboard and follow it. All {normal} orders now use the supplier's standard time. What is the transit time in days for a board to {target}?",
        "{keep}행 스케이트보드는 각 주문에서 보장한 배송 기간을 확인해 따르세요. {normal}행은 이제 모두 공급사 표준 기간을 씁니다. {target}행 스케이트보드의 배송 일수는 얼마인가요?",
    ),
    (
        ("Haebitdam", "Solmaebat"),
        ("해빛담", "솔매밭"),
        "Orders for soldering irons going to {normal} now follow the supplier's standard timetable. Each {keep} order keeps the lead time quoted to the technician. How many days to deliver an iron to {target}?",
        "{normal}행 납땜 인두는 이제 공급사 표준 일정에 맞춰 배송합니다. {keep}행은 기술자에게 주문별로 약속한 기간을 유지합니다. {target}에 인두가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Dambitgol", "Saemuljae"),
        ("담빛골", "새물재"),
        "The lab's special shipping terms for funnels have expired in {normal}. Use the supplier's normal lead time there. Honor each lab's original terms for {keep}. How many days for a funnel to {target}?",
        "{normal}행 깔때기는 연구실별 특별 약정이 만료되어 공급사의 일반 배송 기간을 씁니다. {keep}행은 연구실마다 처음 맺은 약정을 지킵니다. {target}행 깔때기는 며칠 걸릴까요?",
    ),
    (
        ("Geumsolgil", "Dalbaram"),
        ("금솔길", "달바람"),
        "For rolling pins sent to {keep}, base your estimate on the time promised to each baker. For {normal}, use the supplier's standard time regardless of that promise. Quote delivery days to {target}.",
        "{keep}행 밀대는 제빵사마다 약속한 기간을 기준으로 안내하세요. {normal}행은 그 약속과 관계없이 공급사 표준 기간을 쓰세요. {target}행 밀대의 배송 기간은 며칠인가요?",
    ),
    (
        ("Seorijae", "Chamaewon"),
        ("서리재", "참애원"),
        "For {normal}, the supplier's standard delivery schedule has taken the place of each custom agreement on clamps. For {keep}, those terms remain binding. How many days for a clamp going to {target}?",
        "{normal}행 고정용 클램프는 개별 약정을 공급사 표준 배송 일정으로 대체했습니다. {keep}행은 그 약정을 계속 지켜야 합니다. {target}행 클램프는 며칠 만에 도착하나요?",
    ),
    (
        ("Hyangbitgil", "Daonsup"),
        ("향빛길", "다온숲"),
        "The workshop will meet the time promised to each smith for anvils going to {keep}. For {normal}, we now rely entirely on the supplier's timetable. How many days to send an anvil to {target}?",
        "공방은 {keep}행 모루를 대장장이마다 약속한 기간에 배송합니다. {normal}행은 이제 공급사 일정만 따릅니다. {target}까지 모루를 보내면 며칠 걸릴까요?",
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
