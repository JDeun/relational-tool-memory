"""Bilingual notices for a separate panel of shipping destinations."""

from rtm_repair_memodaycontext_text import _TRAIN

_TEST = (
    (
        ("Jeju", "Seogwipo"),
        ("제주", "서귀포"),
        "For {keep} parcels, keep the delivery period on the customer's original receipt. For {normal} parcels, use regular supplier times. Estimate days to {target}.",
        "{keep}행은 고객 영수증에 처음 약속한 배송 기간을 지키세요. {normal}행은 공급사의 통상 기간을 쓰세요. {target}행은 며칠로 예상하나요?",
    ),
    (
        ("Gumi", "Gimhae"),
        ("구미", "김해"),
        "The hub in {normal} has adopted the supplier's standard delivery schedule. The hub in {keep} retains each order's commitment. How many days for the hub in {target}?",
        "{normal} 물류 거점은 공급사의 표준 배송 일정을 도입했습니다. {keep} 물류 거점은 주문별 배송 약속을 유지합니다. {target} 물류 거점의 배송 일수는 얼마인가요?",
    ),
    (
        ("Pohang", "Changwon"),
        ("포항", "창원"),
        "Enter the usual supplier lead time on {normal} orders. On {keep} orders enter the time previously promised to each buyer. What goes on the {target} order in days?",
        "{normal} 주문서에는 공급사의 일반 납기를 기입하세요. {keep} 주문서에는 구매자와 미리 약속한 기간을 적으세요. {target} 주문서에는 며칠로 적을까요?",
    ),
    (
        ("Jinhae", "Wonju"),
        ("진해", "원주"),
        "Individual delivery terms already agreed for {keep} remain valid. Standard supplier timing is mandatory for {normal}. Give a delivery estimate in days for {target}.",
        "{keep}에서는 이미 합의한 개별 배송 조건이 유효합니다. {normal}에서는 반드시 공급사의 표준 기간을 적용합니다. {target} 배송은 며칠이 걸릴 것으로 보나요?",
    ),
    (
        ("Sokcho", "Andong"),
        ("속초", "안동"),
        "At checkout, quote the supplier's regular delivery time for {normal} and the buyer's existing agreed time for {keep}. How many days should checkout show for {target}?",
        "결제 화면에 {normal}행은 공급사의 일반 배송 기간을, {keep}행은 구매자와 기존에 약정한 기간을 표시합니다. {target}행은 며칠로 표시할까요?",
    ),
    (
        ("Mokpo", "Iksan"),
        ("목포", "익산"),
        "Staff handling {keep} deliveries must meet the promised time for each parcel. Staff handling {normal} use the supplier's default period. Estimate the duration in days for {target}.",
        "{keep} 배송팀은 소포마다 약속한 기간을 준수합니다. {normal} 배송팀은 공급사의 기본 기간을 사용합니다. {target} 배송팀의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Yeoju", "Yeosu"),
        ("여주", "여수"),
        "For a {keep} delivery, keep the personal guarantee in the order notes. For {normal}, replace it with the supplier's regular transit time. Days needed to reach {target}?",
        "{keep}행은 주문 메모에 보장한 고객별 배송 기간을 지킵니다. {normal}행은 그 기간을 공급사의 통상 운송 기간으로 바꿉니다. {target}까지 며칠을 잡아야 할까요?",
    ),
    (
        ("Chuncheon", "Ulsan"),
        ("춘천", "울산"),
        "All {normal} customers now receive standard supplier estimates. For {keep}, honor the delivery period already confirmed with each customer. Predict days for a buyer in {target}.",
        "{normal} 고객에게는 모두 공급사의 표준 예상 기간을 안내합니다. {keep} 고객에게는 개별 확인한 기존 배송 약속을 지킵니다. {target} 고객은 며칠을 예상하면 될까요?",
    ),
    (
        ("Anyang", "Paju"),
        ("안양", "파주"),
        "When issuing a shipping notice for {keep}, retain the original order promise. For {normal}, print the usual supplier lead time. How many days on the {target} notice?",
        "배송 안내문을 발행할 때 {keep}행은 주문 시 약속한 기간을 유지합니다. {normal}행은 공급사의 일반 납기를 표시합니다. {target}행 안내문에는 며칠로 표시하나요?",
    ),
    (
        ("Gimpo", "Hanam"),
        ("김포", "하남"),
        "Reinstate the supplier's normal delivery time across {normal}. Preserve the special duration agreed on each sale across {keep}. What duration in days applies in {target}?",
        "{normal} 전역에서 공급사의 일반 배송 기간을 다시 적용합니다. {keep} 전역에서는 판매 건마다 별도로 합의한 기간을 유지합니다. {target}에서 적용할 기간은 며칠입니까?",
    ),
    (
        ("Guri", "Eumseong"),
        ("구리", "음성"),
        "If the parcel goes to {normal}, standard supplier transit time overrides past promises. If it goes to {keep}, each promise stands. Predict days for delivery to {target}.",
        "{normal}행은 기존 약속보다 공급사의 표준 운송 기간을 우선합니다. {keep}행은 건별 약속을 지킵니다. {target}까지 배송에 필요한 일수를 예측해 주세요.",
    ),
    (
        ("Gwacheon", "Pyeongtaek"),
        ("과천", "평택"),
        "{keep} shipments remain subject to individual agreements on transit time. The supplier's standard duration governs {normal} shipments. What wait in days should we allow for {target}?",
        "{keep}행 화물은 기존의 개별 운송 약정을 따릅니다. {normal}행 화물은 공급사의 표준 기간을 따릅니다. {target}행 화물은 며칠 정도 기다려야 할까요?",
    ),
    (
        ("Siheung", "Yongin"),
        ("시흥", "용인"),
        "Base the {normal} delivery estimate on standard supplier times and the {keep} estimate on the buyer's earlier guarantee. How many days should the {target} consignee expect?",
        "{normal} 배송은 공급사의 표준 기간으로, {keep} 배송은 구매자에게 먼저 보장한 기간으로 예상합니다. {target} 수령인은 며칠로 예상하면 될까요?",
    ),
    (
        ("Yangsan", "Hoengseong"),
        ("양산", "횡성"),
        "The {keep} desk must deliver within the period agreed on each order. The {normal} desk has switched to the supplier's normal lead time. Quote delivery days for {target}.",
        "{keep} 담당 창구는 주문별로 합의한 배송 기간을 지켜야 합니다. {normal} 담당 창구는 공급사의 기본 납기로 전환했습니다. {target} 주문의 배송 일수를 안내하세요.",
    ),
    (
        ("Asan", "Tongyeong"),
        ("아산", "통영"),
        "Orders placed for {keep} keep the specific shipping promise made at purchase. Those for {normal} follow the supplier's standard schedule. Forecast transit days for {target}.",
        "{keep} 주문은 구매 당시에 따로 약속한 배송 기간을 지킵니다. {normal} 주문은 공급사의 표준 일정을 따릅니다. {target} 주문이 배송되기까지 며칠 걸릴까요?",
    ),
    (
        ("Gyeongju", "Namwon"),
        ("경주", "남원"),
        "The estimate for {normal} comes from the ordinary supplier timetable. For {keep} it comes from the commitment recorded for each customer. Estimate shipping days for {target}.",
        "{normal} 예상 배송 기간의 기준은 공급사의 일반 일정입니다. {keep}에서는 고객별로 기록된 약속이 기준입니다. {target} 배송에 필요한 일수를 예상하세요.",
    ),
    (
        ("Uijeongbu", "Goyang"),
        ("의정부", "고양"),
        "For parcels sent through {keep}, the original buyer agreement takes priority. Through {normal}, regular supplier timing takes priority. Estimate days for a delivery through {target}.",
        "{keep} 경유 배송에는 최초 구매 약정에 나온 기간이 우선입니다. {normal} 경유 배송에는 공급사의 일반 기간이 우선입니다. {target} 경유 배송은 며칠 걸릴까요?",
    ),
    (
        ("Osan", "Gwangmyeong"),
        ("오산", "광명"),
        "Apply the supplier's usual delivery standard to every {normal} parcel. For {keep}, follow the guarantee on that specific parcel. How many days until the {target} parcel arrives?",
        "{normal}행 소포에는 일괄적으로 공급사의 일반 배송 기준을 적용합니다. {keep}행은 각 소포에 보장된 기간을 따릅니다. {target}행 소포가 도착하려면 며칠이 필요할까요?",
    ),
    (
        ("Dangjin", "Jecheon"),
        ("당진", "제천"),
        "Regular supplier estimates are back in force for {normal}. For {keep} the estimate remains the time already agreed with the individual buyer. What is the {target} estimate in days?",
        "{normal}에서는 공급사의 일반 예상 기간을 다시 적용합니다. {keep}에서는 개별 구매자와 이미 합의한 기간을 그대로 안내합니다. {target} 배송의 예상 기간은 며칠입니까?",
    ),
    (
        ("Pocheon", "Bucheon"),
        ("포천", "부천"),
        "Honor existing parcel commitments when the delivery address is in {keep}. Default to normal supplier times for addresses in {normal}. How many days to an address in {target}?",
        "배송 주소가 {keep}에 있으면 소포별 기존 배송 약속을 지킵니다. {normal}에 있으면 공급사의 기본 기간을 따릅니다. {target}에 있는 주소까지 며칠 걸리나요?",
    ),
    (
        ("Geumsan", "Namyangju"),
        ("금산", "남양주"),
        "Customers ordering for {normal} get the supplier's usual delivery period. Customers ordering for {keep} retain the period each was promised. Estimate the wait for {target} in days.",
        "{normal} 주문 고객은 공급사의 통상 배송 기간을 적용받습니다. {keep} 주문 고객은 각자 약속받은 기간을 유지합니다. {target} 주문 고객의 예상 대기 기간은 며칠인가요?",
    ),
    (
        ("Donghae", "Samcheok"),
        ("동해", "삼척"),
        "For {keep} use the personal delivery guarantee listed in the sales record. For {normal} use the default supplier schedule instead. What shipping duration in days applies to {target}?",
        "{keep}행은 판매 기록에 명시된 개별 배송 보장 기간을 따릅니다. {normal}행은 공급사의 기본 일정으로 대체합니다. {target}행에 해당하는 배송 기간은 며칠인가요?",
    ),
    (
        ("Sacheon", "Gangneung"),
        ("사천", "강릉"),
        "A buyer's prior shipping arrangement is still binding on the {keep} route. The {normal} route runs on standard supplier times. How many days does the {target} route take?",
        "{keep} 노선은 구매자와 맺은 기존 배송 약정을 계속 지킵니다. {normal} 노선은 공급사의 표준 기간에 맞춰 운영합니다. {target} 노선은 운송에 며칠 걸리나요?",
    ),
    (
        ("Nonsan", "Cheongju"),
        ("논산", "청주"),
        "The warehouse serving {normal} uses regular supplier delivery times. The warehouse serving {keep} keeps individual delivery terms as agreed. How many days for an order to {target}?",
        "{normal} 담당 창고는 공급사의 일반 배송 기간을 적용합니다. {keep} 담당 창고는 개별 배송 약정을 그대로 유지합니다. {target} 주문에는 며칠이 필요할까요?",
    ),
    (
        ("Anseong", "Miryang"),
        ("안성", "밀양"),
        "For shipping to {keep}, we stand behind each customer's delivery guarantee. For {normal}, we quote routine supplier times. How many shipping days should we quote to {target}?",
        "{keep}행 배송은 고객마다 보장한 기간을 지킵니다. {normal}행 배송은 공급사의 통상 기간을 안내합니다. {target}행은 배송에 며칠 걸린다고 답할까요?",
    ),
    (
        ("Taebaek", "Boseong"),
        ("태백", "보성"),
        "Reschedule {normal} orders using the normal supplier timetable. Leave the delivery time agreed on each {keep} order unchanged. Estimate the days required for the {target} order.",
        "{normal} 주문의 일정은 공급사의 일반 일정에 맞게 다시 잡으세요. {keep} 주문의 개별 약정 기간은 그대로 두세요. {target} 주문의 예상 배송 일수를 알려 주세요.",
    ),
    (
        ("Gunsan", "Jinan"),
        ("군산", "진안"),
        "Dispatch uses standard supplier transit times for {normal}. For {keep}, dispatch follows the earlier promise attached to each order. How many days should dispatch allow for {target}?",
        "발송팀은 {normal}행에 공급사의 표준 운송 기간을 적용합니다. {keep}행에는 주문마다 기재된 기존 약속을 따릅니다. {target}행 운송 기간은 며칠로 정할까요?",
    ),
    (
        ("Naju", "Sejong"),
        ("나주", "세종"),
        "Maintain the promised delivery period in each {keep} confirmation. For {normal}, substitute the supplier's standard period. What day count belongs on the {target} confirmation?",
        "{keep} 주문 확인서에는 개별 약속한 배송 기간을 유지하세요. {normal} 주문 확인서에는 공급사의 표준 기간으로 바꿔 적으세요. {target} 주문 확인서에는 며칠로 적을까요?",
    ),
    (
        ("Sangju", "Cheonan"),
        ("상주", "천안"),
        "A shipment bound for {normal} travels on the supplier's ordinary schedule. A shipment bound for {keep} retains its original delivery pledge. Predict days in transit for {target}.",
        "{normal}행 화물은 공급사의 통상 일정에 따라 운송합니다. {keep}행 화물은 건별로 처음 약속한 배송 기간을 지킵니다. {target}행의 운송 일수는 얼마로 예상하나요?",
    ),
    (
        ("Taean", "Namhae"),
        ("태안", "남해"),
        "If shipping to {keep}, keep the transit time guaranteed to this buyer. For {normal}, follow the supplier's usual delivery schedule. What delivery time in days applies to {target}?",
        "{keep}행이면 해당 구매자에게 보장한 운송 기간을 지킵니다. {normal}행이면 공급사의 통상 배송 일정을 따릅니다. {target}행의 배송 기간은 며칠일까요?",
    ),
    (
        ("Suncheon", "Jinju"),
        ("순천", "진주"),
        "The delivery dates for {keep} follow the individual commitments made to buyers. For {normal} we calculate dates using standard supplier times. How many days for this {target} parcel?",
        "{keep} 배송 일정은 구매자와 개별 약속한 기간에 맞춥니다. {normal} 배송 일정은 공급사의 표준 기간으로 계산합니다. 이번 {target}행 소포의 배송 일수는 얼마인가요?",
    ),
    (
        ("Gapyeong", "Uiwang"),
        ("가평", "의왕"),
        "Use standard supplier timing when preparing a quote for {normal}. When quoting for {keep}, preserve the time already promised to the customer. Quote shipping days for {target}.",
        "{normal} 배송 안내에는 공급사의 표준 기간을 적용하세요. {keep} 배송 안내에는 고객과 미리 약속한 기간을 유지하세요. {target} 배송은 며칠로 안내해야 하나요?",
    ),
)


def _families(split):
    if split == "train":
        return _TRAIN
    if split == "test":
        return _TEST
    raise ValueError("Expected train or test")


def bank(split):
    """Family, language, policy reversal and queried destination in canonical order."""
    return [
        template.format(keep=names[flip], normal=names[1 - flip], target=names[target])
        for en, ko, english, korean in _families(split)
        for names, template in ((en, english), (ko, korean))
        for flip in range(2)
        for target in range(2)
    ]


def places(split):
    """Preserve a fixed, lexically sorted pair across order and policy changes."""
    return [
        tuple(sorted(names))
        for en, ko, _, _ in _families(split)
        for names in (en, ko)
        for _ in range(4)
    ]
