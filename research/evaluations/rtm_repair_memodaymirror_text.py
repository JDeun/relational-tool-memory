"""Held-out bilingual delivery notices for reuse across reversed policy roles."""

from rtm_repair_memodayscope_text import _TRAIN

_TEST = (
    (
        ("Bidangogae", "Jajakmaru"),
        ("비단고개", "자작마루"),
        "For {keep} orders of glass pipettes, the delivery window promised to each lab still stands. All shipments to {normal} follow the supplier's standard timetable. How many days until the pipettes reach {target}?",
        "{keep}행 유리 피펫은 실험실마다 약속한 배송 기간을 그대로 지킵니다. {normal}행은 모두 공급사의 표준 일정을 따릅니다. {target}에 피펫이 도착하려면 며칠 걸리나요?",
    ),
    (
        ("Galsupnaru", "Neutinarae"),
        ("갈숲나루", "느티나래"),
        "The supplier's regular delivery time now applies to every hammock bound for {normal}. For {keep}, use the time each camper agreed on at checkout. How many days should we quote for a hammock to {target}?",
        "{normal}행 해먹에는 모두 공급사의 일반 배송 기간을 적용합니다. {keep}행은 캠핑객마다 결제할 때 합의한 기간을 쓰세요. {target}행 해먹은 며칠로 안내할까요?",
    ),
    (
        ("Mulgyeoljae", "Bamhaneul"),
        ("물결재", "밤하늘"),
        "On the {normal} route, retire the individual delivery guarantees for oboe reeds and adopt the supplier's usual schedule. For {keep}, honor each guarantee. How many days for reeds sent to {target}?",
        "{normal}행 오보에 리드는 개별 배송 보장을 폐지하고 공급사의 통상 일정으로 전환하세요. {keep}행은 각 주문에 보장한 기간을 지키세요. {target}행 리드는 배송에 며칠이 걸릴까요?",
    ),
    (
        ("Noulgogae", "Haesolmaru"),
        ("노을고개", "해솔마루"),
        "Deliver loom parts to {keep} on the terms we agreed with each weaver. The revised policy assigns the supplier's standard lead time to {normal}. How many days to deliver parts to {target}?",
        "{keep}행 직기 부품은 직조공마다 따로 약정한 기간에 배송하세요. 바뀐 규정에 따라 {normal}행에는 공급사 표준 기간이 적용됩니다. {target}에 부품을 보내면 며칠 걸릴까요?",
    ),
    (
        ("Toranbawi", "Dorajinadeul"),
        ("토란바위", "도라지나들"),
        "When shipping rhubarb to {normal}, take the delivery time from the supplier's regular schedule. Each bakery's original delivery deal remains valid for {keep}. How many days for rhubarb to {target}?",
        "{normal}행 대황은 공급사의 일반 일정에서 배송 기간을 확인하세요. {keep}행은 제과점마다 맺었던 배송 약정이 유효합니다. {target}행 대황은 며칠 뒤에 도착하나요?",
    ),
    (
        ("Areumyeoul", "Gounnaru"),
        ("아름여울", "고운나루"),
        "The school board kept each school's delivery agreement for {keep} flutes. For {normal}, it accepted the supplier's standard schedule for all schools. How many days will a flute take to reach {target}?",
        "교육청은 {keep}행 플루트에 대해 학교별 배송 약정을 유지했습니다. {normal}행은 모든 학교에 공급사 표준 일정을 적용하기로 했습니다. {target}에 플루트가 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Deulkkotmaru", "Sanmaegogae"),
        ("들꽃마루", "산매고개"),
        "Our new dispatch system uses the supplier's timetable for all {normal} drill bits. For {keep}, enter the delivery period we guaranteed each workshop. How many days to send drill bits to {target}?",
        "새 출고 시스템에서는 {normal}행 드릴 날에 공급사 일정만 적용합니다. {keep}행은 공방별로 보장한 배송 기간을 입력하세요. {target}까지 드릴 날을 보내려면 며칠 걸리나요?",
    ),
    (
        ("Dalkkotnaru", "Boreummaru"),
        ("달꽃나루", "보름마루"),
        "Our promise to each sailor sets the delivery time for compasses bound for {keep}. For {normal}, the supplier's normal schedule overrides every such promise. How many days for a compass to {target}?",
        "{keep}행 나침반은 선원마다 약속한 배송 기간을 적용합니다. {normal}행은 모든 개별 약속에 앞서 공급사의 통상 일정을 적용합니다. {target}행 나침반은 배송에 며칠이 필요한가요?",
    ),
    (
        ("Nokchagogae", "Boseulnaru"),
        ("녹차고개", "보슬나루"),
        "For {keep} folding screens, the delivery commitment on each sales slip is binding. For {normal}, use the supplier's regular shipping time even if a slip says otherwise. How many days for a screen to {target}?",
        "{keep}행 병풍은 판매 전표마다 약속한 배송 일수를 지켜야 합니다. {normal}행은 전표 내용과 달라도 공급사의 일반 배송 일수를 쓰세요. {target}행 병풍은 며칠 만에 도착할까요?",
    ),
    (
        ("Haedamaru", "Eunbitgogae"),
        ("해다마루", "은빛고개"),
        "The museums now accept the standard supplier schedule for display cases going to {normal}. Cases bound for {keep} still carry the delivery time agreed with each curator. How many days for a case to {target}?",
        "박물관들은 {normal}행 진열장에 공급사 표준 일정을 적용하기로 했습니다. {keep}행은 학예사마다 합의한 배송 기간이 그대로 유지됩니다. {target}까지 진열장을 보내면 며칠 걸릴까요?",
    ),
    (
        ("Sodamyeoul", "Milbatnaru"),
        ("소담여울", "밀밭나루"),
        "After the warehouse move, we renewed each customer's shipping guarantee for {keep} bathrobes. We switched {normal} deliveries to the supplier's regular service. How many days to ship a bathrobe to {target}?",
        "창고 이전 뒤 {keep}행 목욕 가운은 고객별 배송 보장을 갱신했습니다. {normal}행은 공급사의 일반 배송 일정으로 전환했습니다. {target}까지 가운이 가는 데 며칠 걸리나요?",
    ),
    (
        ("Gamrojae", "Gaetbeolmaru"),
        ("감로재", "갯벌마루"),
        "For oysters shipped to {normal}, the supplier now sets a standard delivery period for everyone. On the {keep} route, keep the days promised to each seafood shop. How many days for oysters to reach {target}?",
        "{normal}행 굴은 이제 모두 공급사가 정한 표준 기간에 배송합니다. {keep}행은 수산물 가게마다 약속한 일수를 유지하세요. {target}에 굴이 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Horangnaru", "Saetbyeoljae"),
        ("호랑나루", "샛별재"),
        "For {normal} archery targets, disregard earlier terms and consult the supplier's regular timetable. For {keep}, each club's earlier delivery terms still apply. How many days to send an archery target to {target}?",
        "{normal}행 양궁 과녁은 기존 약정 대신 공급사의 일반 일정을 확인하세요. {keep}행은 동호회마다 맺었던 배송 약정이 여전히 유효합니다. {target}행 과녁은 며칠이면 도착하나요?",
    ),
    (
        ("Neoulgogae", "Dojagol"),
        ("너울고개", "도자골"),
        "The supplier changed its timetable, but we protected the original delivery terms of each {keep} teapot order. The new standard timetable applies to {normal}. How many days should we allow for a teapot to {target}?",
        "공급사 일정이 바뀌어도 {keep}행 찻주전자는 주문별로 맺은 기존 배송 약정을 지킵니다. {normal}행은 새 표준 일정으로 배송합니다. {target}행 찻주전자는 며칠 걸릴까요?",
    ),
    (
        ("Nabigogae", "Garammaru"),
        ("나비고개", "가람마루"),
        "Each dentist can rely on the promised delivery time for {keep} dental mirrors. Orders to {normal} have reverted to the supplier's default schedule. How many days for a dental mirror to {target}?",
        "{keep}행 치경은 치과의사마다 약속한 배송 기간을 보장합니다. {normal}행은 공급사의 기본 일정으로 돌아갔습니다. {target}에 치경을 보내면 며칠 걸리나요?",
    ),
    (
        ("Yeolmaenaru", "Solipgogae"),
        ("열매나루", "솔잎고개"),
        "Assign the supplier's standard shipping time to all {normal} orders for snowshoes. The special shipping terms negotiated with each guide remain in place for {keep}. How many days until snowshoes arrive in {target}?",
        "{normal}행 설피는 모두 공급사의 표준 배송 기간으로 안내하세요. {keep}행은 안내인별로 협의한 특별 배송 약정이 유지됩니다. {target}에 설피가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Padosori", "Moraenaru"),
        ("파도소리", "모래나루"),
        "Our supplier's regular timetable has replaced custom quotes for {normal} diving fins. We still owe each diver the delivery period quoted for {keep}. How many days for fins going to {target}?",
        "{normal}행 오리발은 개별 안내한 기간을 공급사의 일반 일정으로 대체했습니다. {keep}행은 잠수사마다 약속한 배송 기간을 지켜야 합니다. {target}행 오리발은 며칠이면 받을 수 있나요?",
    ),
    (
        ("Pungnyeongol", "Saebyeokmaru"),
        ("풍년골", "새벽마루"),
        "Use each grower's signed delivery agreement for apple crates sent to {keep}. For {normal}, the supplier's standard lead time applies across the board. How many days to deliver crates to {target}?",
        "{keep}행 사과 상자는 농가별로 서명한 배송 약정서를 따르세요. {normal}행은 일괄적으로 공급사의 표준 기간을 적용합니다. {target}까지 상자를 배달하는 데 며칠 걸릴까요?",
    ),
    (
        ("Jebiyeoul", "Sanbitmaru"),
        ("제비여울", "산빛마루"),
        "On {normal} orders of violin strings, the delivery promise on the receipt has expired. Use the standard supplier timetable there. Honor each promise for {keep}. How many days to get strings to {target}?",
        "{normal}행 바이올린 현은 영수증의 배송 약정이 만료돼 공급사 표준 일정을 적용합니다. {keep}행은 주문별 약속을 지킵니다. {target}행 현은 며칠 만에 도착할까요?",
    ),
    (
        ("Choranmaru", "Boribatjae"),
        ("초란마루", "보리밭재"),
        "After reviewing the contracts, we kept the agreed delivery period for each {keep} order of kiln tiles. We assigned the supplier's usual schedule to every {normal} order. How many days for tiles bound for {target}?",
        "계약 검토 결과 {keep}행 가마용 타일은 주문별로 합의한 배송 기간을 유지했습니다. {normal}행은 모두 공급사의 통상 일정에 맞췄습니다. {target}행 타일은 배송에 며칠 걸리나요?",
    ),
    (
        ("Pineulgogae", "Yujanaru"),
        ("피늘고개", "유자나루"),
        "For {keep} mandolin cases, the delivery time on each customer's confirmation remains guaranteed. All cases bound for {normal} use the supplier's standard period. How many days to deliver a case to {target}?",
        "{keep}행 만돌린 케이스는 주문 확인서마다 약속한 배송 기간을 보장합니다. {normal}행은 모두 공급사 표준 기간을 적용합니다. {target}행 케이스는 며칠로 안내할까요?",
    ),
    (
        ("Chorokbawi", "Haeoram"),
        ("초록바위", "해오람"),
        "Stockpots for {normal} now ship according to the supplier's general timetable, regardless of earlier deals. For {keep}, stick to the delivery terms each chef secured. How many days for a stockpot to {target}?",
        "{normal}행 육수 냄비는 기존 계약과 관계없이 공급사 일반 일정에 따라 배송합니다. {keep}행은 요리사별로 협의한 배송 약정을 지키세요. {target}까지 냄비를 보내면 며칠 걸릴까요?",
    ),
    (
        ("Gyeoulmaru", "Neoulbawi"),
        ("겨울마루", "너울바위"),
        "The latest bulletin puts all {normal} curling stones on the supplier's regular shipping schedule. It leaves the delivery guarantee for each {keep} team intact. How many days for a stone going to {target}?",
        "최신 공지에 따라 {normal}행 컬링 스톤은 모두 공급사 통상 일정으로 배송합니다. {keep}행은 팀마다 보장한 배송 기간이 그대로 유지됩니다. {target}행 스톤은 며칠이 걸리나요?",
    ),
    (
        ("Dakkotjae", "Solsupnaru"),
        ("닻꽃재", "솔숲나루"),
        "Deliver wetsuits to {keep} within the time the shop promised each customer. For {normal}, apply the supplier's standard schedule to all purchases. How many days should a wetsuit take to reach {target}?",
        "{keep}행 잠수복은 매장에서 고객마다 약속한 기간 안에 배송하세요. {normal}행은 구매 건 전체에 공급사의 표준 일정을 적용하세요. {target}에 잠수복이 도착하기까지 며칠 걸릴까요?",
    ),
    (
        ("Danpungnaru", "Maesilmaru"),
        ("단풍나루", "매실마루"),
        "With the festival over, {normal} orders for paper fans have returned to the supplier's regular schedule. On {keep} orders, the original delivery guarantee to each vendor survives. How many days for fans to {target}?",
        "축제가 끝나 {normal}행 종이 부채는 공급사 일반 일정으로 돌아갔습니다. {keep}행은 판매자별로 보장한 기존 배송 기간이 유효합니다. {target}에 부채를 보내려면 며칠 걸릴까요?",
    ),
    (
        ("Gureumgogae", "Yususeom"),
        ("구름고개", "유수섬"),
        "The depot handles every {normal} order of life rings on the supplier's normal timetable. For {keep}, the depot follows the agreement signed with each marina. How many days to ship a life ring to {target}?",
        "물류센터는 {normal}행 구명환을 모두 공급사의 일반 일정에 맞춰 보냅니다. {keep}행은 선착장마다 체결한 배송 약정을 따릅니다. {target}행 구명환은 배송에 며칠이 걸리나요?",
    ),
    (
        ("Dalmajinarae", "Osaeknaru"),
        ("달맞이나래", "오색나루"),
        "For {keep}, we gave each photographer a shipping guarantee for lens hoods and will honor it. The supplier's standard schedule governs {normal} orders. How many days for a lens hood to {target}?",
        "{keep}행 렌즈 후드는 사진가별로 보장한 배송 기간을 지킵니다. {normal}행 주문은 공급사의 표준 일정을 따릅니다. {target}행 렌즈 후드는 며칠이면 도착하나요?",
    ),
    (
        ("Byeolsupmaru", "Jageunnaru"),
        ("별숲마루", "작은나루"),
        "On {keep} shipments of tracing paper, quote the number of days agreed with each architect. For {normal}, the supplier's standard estimate takes precedence over individual terms. How many days for tracing paper to {target}?",
        "{keep}행 트레이싱지는 건축가마다 개별 합의한 일수로 안내하세요. {normal}행은 개별 약정보다 공급사의 표준 배송 기간이 우선입니다. {target}행 트레이싱지는 며칠 걸릴까요?",
    ),
    (
        ("Geumsagogae", "Jindalmaru"),
        ("금사고개", "진달마루"),
        "The clinic's original delivery terms are still in force for each {keep} order of gauze. Every {normal} shipment is now on the supplier's usual schedule. How many days until gauze arrives in {target}?",
        "{keep}행 거즈는 주문마다 병원과 처음 맺은 배송 약정이 유효합니다. {normal}행은 모두 공급사의 통상 일정으로 배송합니다. {target}에 거즈가 도착하려면 며칠 걸릴까요?",
    ),
    (
        ("Dodamnaru", "Onyuyeoul"),
        ("도담나루", "온유여울"),
        "For all {normal} purchases of bass drums, the supplier's regular lead time has taken effect. Each band's delivery agreement stays in force for {keep}. How many days will it take to deliver a drum to {target}?",
        "{normal}행 큰북은 구매 건 전체에 공급사의 일반 배송 기간이 적용됩니다. {keep}행은 악단별로 맺은 배송 약정이 유효합니다. {target}행 큰북은 며칠 만에 도착할까요?",
    ),
    (
        ("Binnaraejae", "Haegilmaru"),
        ("빛나래재", "해길마루"),
        "A change in packing rules leaves each {keep} buyer's delivery guarantee for stained glass untouched. The supplier's standard schedule takes over for {normal}. How many days for stained glass to reach {target}?",
        "포장 규정이 바뀌어도 {keep}행 스테인드글라스는 구매자별 배송 보장을 유지합니다. {normal}행은 공급사 표준 일정으로 전환합니다. {target}까지 스테인드글라스를 보내려면 며칠 걸리나요?",
    ),
    (
        ("Bonghwayeoul", "Yangjinarae"),
        ("봉화여울", "양지나래"),
        "From now on, the supplier's standard timetable sets the delivery period for all {normal} carving knives. For {keep}, follow the time promised to each woodworker. How many days to send a knife to {target}?",
        "앞으로 {normal}행 조각칼은 모두 공급사 표준 일정에 맞춰 배송합니다. {keep}행은 목공인마다 약속한 배송 기간을 따르세요. {target}행 조각칼은 며칠로 안내할까요?",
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
