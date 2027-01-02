"""Matched bilingual shipping policies, crossed with destination and role."""

# Each city pair has its own wording. Alternate which policy is introduced
# first, keeping the same clause order in the two languages.
_TRAIN = (
    (
        ("London", "Bristol"),
        ("런던", "브리스틀"),
        "{keep} honors earlier customer delivery promises. {normal} uses standard supplier times. How many days for this {target} order?",
        "{keep}에서는 고객에게 따로 약속한 배송 기간을 지킵니다. {normal}에서는 공급사의 표준 기간을 씁니다. 이번 {target} 주문은 며칠 걸릴까요?",
    ),
    (
        ("Paris", "Lyon"),
        ("파리", "리옹"),
        "For {normal}, use the supplier's usual transit time. For {keep}, keep the delivery time agreed with the customer. Estimate days to {target}.",
        "{normal}행은 공급사의 통상 배송 기간을 적용합니다. {keep}행은 고객과 합의한 배송 기간을 유지합니다. {target}까지 며칠 걸릴지 예상해 주세요.",
    ),
    (
        ("Kyoto", "Osaka"),
        ("교토", "오사카"),
        "Orders to {keep} retain their individual delivery commitments. Orders to {normal} follow the supplier's normal schedule. Predict delivery days for {target}.",
        "{keep} 주문은 개별 배송 약속을 유지합니다. {normal} 주문은 공급사의 일반 일정을 따릅니다. {target} 주문의 배송 일수를 예측해 주세요.",
    ),
    (
        ("Rome", "Milan"),
        ("로마", "밀라노"),
        "Apply the supplier's regular shipping time in {normal} and the previously promised customer time in {keep}. How many days to {target}?",
        "{normal}에서는 공급사의 기본 배송 기간을, {keep}에서는 고객에게 전에 약속한 기간을 적용합니다. {target}까지 며칠 걸리나요?",
    ),
    (
        ("Madrid", "Seville"),
        ("마드리드", "세비야"),
        "In {keep}, the customer's original delivery agreement stands. In {normal}, the supplier's standard shipping time applies. Give the expected days for {target}.",
        "{keep}에서는 고객과 처음 약정한 배송 기간이 유효합니다. {normal}에서는 공급사의 표준 배송 기간이 적용됩니다. {target}의 예상 배송 일수를 알려 주세요.",
    ),
    (
        ("Seoul", "Busan"),
        ("서울", "부산"),
        "{normal} shipments revert to the supplier's standard timing. {keep} shipments keep the time promised for each order. How many days will shipping to {target} take?",
        "{normal}행 배송은 공급사의 표준 기간으로 돌아갑니다. {keep}행 배송은 주문마다 약속한 기간을 지킵니다. {target}행 배송은 며칠이 걸릴까요?",
    ),
    (
        ("Bangkok", "Phuket"),
        ("방콕", "푸껫"),
        "Use each customer's agreed delivery period for {keep} but the supplier's ordinary period for {normal}. Estimate shipping time in days for {target}.",
        "{keep}에는 고객별로 합의한 배송 기간을, {normal}에는 공급사의 통상 기간을 씁니다. {target}의 배송 기간을 일 단위로 예상해 주세요.",
    ),
    (
        ("Boston", "Denver"),
        ("보스턴", "덴버"),
        "In {normal} the supplier sets the usual delivery time. In {keep} we honor the special time already promised. This parcel goes to {target}. How many days?",
        "{normal}에서는 공급사가 정한 일반 배송 기간을 따릅니다. {keep}에서는 이미 따로 약속한 기간을 지킵니다. 이 소포는 {target}행입니다. 며칠 걸릴까요?",
    ),
    (
        ("Delhi", "Mumbai"),
        ("델리", "뭄바이"),
        "{keep} customers keep their individual shipping agreements. {normal} customers receive the supplier's standard service time. Predict days in transit to {target}.",
        "{keep} 고객은 개별 배송 약정을 유지합니다. {normal} 고객은 공급사의 표준 배송 기간을 적용받습니다. {target}까지의 운송 일수를 예측해 주세요.",
    ),
    (
        ("Calgary", "Ottawa"),
        ("캘거리", "오타와"),
        "Deliveries to {normal} now follow the supplier's normal timetable. For {keep}, prior order-specific delivery promises remain binding. Estimate the number of days for {target}.",
        "{normal} 배송은 이제 공급사의 통상 일정을 따릅니다. {keep}에서는 이전의 주문별 배송 약속이 여전히 유효합니다. {target}까지 필요한 일수를 예상해 주세요.",
    ),
    (
        ("Berlin", "Hamburg"),
        ("베를린", "함부르크"),
        "Keep the promised shipping duration for each {keep} order. Use the supplier's default duration for {normal} orders. How many days should we expect for {target}?",
        "{keep} 주문은 건별로 약속한 배송 기간을 지키세요. {normal} 주문은 공급사의 기본 기간을 쓰세요. {target} 배송은 며칠로 예상하면 될까요?",
    ),
    (
        ("Sydney", "Perth"),
        ("시드니", "퍼스"),
        "The standard supplier schedule governs {normal} deliveries. The original customer commitment governs {keep} deliveries. What is the delivery time to {target} in days?",
        "{normal} 배송에는 공급사의 표준 일정이 적용됩니다. {keep} 배송에는 고객과의 원래 약속이 적용됩니다. {target}까지 배송 기간은 며칠인가요?",
    ),
    (
        ("Lisbon", "Porto"),
        ("리스본", "포르투"),
        "For shipments bound for {keep}, stick to the time agreed per order. For {normal}, use the supplier's standard time. Forecast days to {target}.",
        "{keep}행 화물은 주문별로 합의한 기간을 지킵니다. {normal}행은 공급사의 표준 기간을 따릅니다. {target}까지의 소요 일수를 예측해 주세요.",
    ),
    (
        ("Beijing", "Shanghai"),
        ("베이징", "상하이"),
        "{normal} uses the supplier's routine delivery estimates. {keep} keeps the individual promises made to buyers. Estimate the days needed to deliver to {target}.",
        "{normal}에서는 공급사의 일반 배송 예상 기간을 씁니다. {keep}에서는 구매자별로 약속한 기간을 유지합니다. {target}까지 배송에 며칠이 필요할까요?",
    ),
    (
        ("Warsaw", "Krakow"),
        ("바르샤바", "크라쿠프"),
        "The agreed time for each order still applies in {keep}. The supplier's regular shipping time applies in {normal}. How many days for delivery to {target}?",
        "{keep}에서는 주문마다 합의한 기간이 계속 적용됩니다. {normal}에서는 공급사의 통상 배송 기간이 적용됩니다. {target}까지 배송은 며칠 걸릴까요?",
    ),
    (
        ("Athens", "Patras"),
        ("아테네", "파트라"),
        "Quote the supplier's standard delivery period for {normal}. Honor customer-specific delivery times for {keep}. Give a shipping estimate in days for {target}.",
        "{normal}에는 공급사의 표준 배송 기간을 안내하세요. {keep}에는 고객별로 약속한 배송 기간을 지키세요. {target}의 예상 배송 기간을 일수로 알려 주세요.",
    ),
)


_TEST = (
    (
        ("Seattle", "Phoenix"),
        ("시애틀", "피닉스"),
        "Parcel desk update. {normal} has switched back to the supplier's usual delivery window. {keep} still observes each buyer's promised window. Days needed for {target}?",
        "소포 접수 안내입니다. {normal}에서는 다시 공급사의 통상 배송 기간을 적용합니다. {keep}에서는 구매자에게 각각 약속한 기간을 지킵니다. {target}행은 며칠이 필요할까요?",
    ),
    (
        ("Tokyo", "Kobe"),
        ("도쿄", "고베"),
        "A personal delivery promise takes precedence in {keep}, whereas the supplier's regular timetable takes precedence in {normal}. How long in days to reach {target}?",
        "{keep}에서는 고객에게 개별적으로 약속한 배송 기간이 우선이고 {normal}에서는 공급사의 일반 일정이 우선입니다. {target} 도착까지 며칠 걸릴까요?",
    ),
    (
        ("Cork", "Dublin"),
        ("코크", "더블린"),
        "Schedule {normal} orders using normal supplier lead times. Leave each {keep} buyer's agreed delivery period intact. How many days should we allow for a {target} shipment?",
        "{normal} 주문은 공급사의 통상 납기에 맞춰 처리하세요. {keep} 구매자의 개별 배송 약정은 그대로 두세요. {target}행의 배송 일수는 얼마로 잡을까요?",
    ),
    (
        ("Valencia", "Bilbao"),
        ("발렌시아", "빌바오"),
        "Our local office in {keep} stands by earlier promises on individual parcels. The office in {normal} uses standard supplier transit times. Estimate days for a parcel to {target}.",
        "{keep} 지점은 소포마다 전에 약속한 기간을 지킵니다. {normal} 지점은 공급사의 표준 운송 기간을 적용합니다. {target}행 소포의 예상 운송 일수를 알려 주세요.",
    ),
    (
        ("Leeds", "Oxford"),
        ("리즈", "옥스퍼드"),
        "Check the destination. For {normal}, fall back to routine supplier timing. For {keep}, go by the delivery promise on the order. How many days if bound for {target}?",
        "목적지를 확인하세요. {normal}행이면 공급사의 통상 기간으로 돌아갑니다. {keep}행이면 주문에 명시된 배송 약속을 따릅니다. {target}행이라면 며칠 걸릴까요?",
    ),
    (
        ("Memphis", "Austin"),
        ("멤피스", "오스틴"),
        "Dispatchers honor individually negotiated delivery terms in {keep} and default to the supplier's usual speed in {normal}. Predict how many days a {target} delivery takes.",
        "발송 담당자는 {keep}에서는 개별 협의한 배송 기간을 지키고 {normal}에서는 공급사의 일반 배송 속도를 기준으로 삼습니다. {target} 배송은 며칠 걸릴지 예측하세요.",
    ),
    (
        ("Cardiff", "Swansea"),
        ("카디프", "스완지"),
        "On the {normal} route, supplier norms replace custom delivery promises. On the {keep} route, those promises hold. Give the expected transit days on the {target} route.",
        "{normal} 노선은 개별 배송 약속 대신 공급사 기준을 적용합니다. {keep} 노선은 그 약속을 지킵니다. {target} 노선의 예상 운송 일수를 알려 주세요.",
    ),
    (
        ("Marseille", "Nantes"),
        ("마르세유", "낭트"),
        "Keep what we promised each shopper in {keep}. Switch to our supplier's standard delivery period in {normal}. A shopper in {target} asks how many days to expect.",
        "{keep}에서는 쇼핑객마다 따로 약속한 기간을 지키세요. {normal}에서는 공급사의 표준 배송 기간으로 전환하세요. {target} 고객에게 며칠 걸린다고 안내할까요?",
    ),
    (
        ("Florence", "Verona"),
        ("피렌체", "베로나"),
        "For parcels destined for {normal}, normal supplier turnaround overrides any prior arrangement. In {keep}, the customer's original delivery deal wins. How many shipping days for {target}?",
        "{normal}행 소포는 이전 약정보다 공급사의 일반 배송 기간을 우선합니다. {keep}에서는 고객과 맺은 최초 배송 약정이 우선입니다. {target}행 배송은 며칠인가요?",
    ),
    (
        ("Taipei", "Tainan"),
        ("타이베이", "타이난"),
        "The {keep} depot carries forward each order's promised transit time. The {normal} depot follows the supplier's published standard. Estimate delivery to {target} in days.",
        "{keep} 물류센터는 주문별로 약속한 운송 기간을 이어 갑니다. {normal} 물류센터는 공급사가 공시한 표준을 따릅니다. {target}까지의 예상 배송 일수를 구하세요.",
    ),
    (
        ("Bern", "Zurich"),
        ("베른", "취리히"),
        "We now schedule {normal} parcels at the supplier's usual pace. We still schedule {keep} parcels as individually promised. How many days should a {target} recipient allow?",
        "{normal}행의 배송 일정은 이제 공급사의 통상 기간에 맞춥니다. {keep}행은 여전히 개별 약속대로 배송합니다. {target} 수령인은 며칠을 예상해야 하나요?",
    ),
    (
        ("Montreal", "Halifax"),
        ("몬트리올", "핼리팩스"),
        "An agreed exception to delivery timing survives for {keep}. Regular supplier timing resumes for {normal}. The parcel is headed to {target}. Estimate its transit days.",
        "{keep}에서는 별도로 합의한 예외 배송 기간이 유지됩니다. {normal}에서는 공급사의 일반 기간을 다시 적용합니다. 이 소포는 {target}행입니다. 운송 일수를 예상하세요.",
    ),
    (
        ("Cape Town", "Durban"),
        ("케이프타운", "더반"),
        "Dispatch notice. {normal} is back on standard supplier lead times. {keep} keeps each order's original delivery guarantee. How many days until a parcel reaches {target}?",
        "출고 공지입니다. {normal}에서는 공급사의 표준 납기로 복귀했습니다. {keep}에서는 주문별로 처음 보장한 배송 기간을 지킵니다. {target}까지 소포가 가는 데 며칠 걸릴까요?",
    ),
    (
        ("Auckland", "Wellington"),
        ("오클랜드", "웰링턴"),
        "Take the time promised to the buyer as binding for {keep}. Rely on the supplier's ordinary transit time for {normal}. Give a day estimate for delivery to {target}.",
        "{keep}행은 구매자에게 약속한 기간을 꼭 지킵니다. {normal}행은 공급사의 평소 운송 기간을 기준으로 합니다. {target} 배송에 걸릴 일수를 알려 주세요.",
    ),
    (
        ("Lima", "Cusco"),
        ("리마", "쿠스코"),
        "Choose normal supplier timing when shipping to {normal} and the existing order-specific commitment when shipping to {keep}. This delivery is to {target}. How many days?",
        "{normal}행은 공급사의 보통 배송 기간을, {keep}행은 기존 주문별 약정 기간을 선택합니다. 이번 배송지는 {target}입니다. 며칠 걸리나요?",
    ),
    (
        ("Hanoi", "Da Nang"),
        ("하노이", "다낭"),
        "{keep} is honoring the delivery times already guaranteed to individual customers. {normal} has reinstated the supplier's usual timetable. What transit time in days applies to {target}?",
        "{keep}에서는 고객별로 이미 보장한 배송 기간을 지키고 있습니다. {normal}에서는 공급사의 일반 일정을 다시 도입했습니다. {target}행에 적용할 운송 일수는 얼마인가요?",
    ),
    (
        ("Daegu", "Incheon"),
        ("대구", "인천"),
        "The {normal} team quotes the supplier's standard lead time even on special orders. The {keep} team follows each prior delivery promise. Estimate days for the {target} team.",
        "{normal} 팀은 특별 주문에도 공급사의 기본 납기를 안내합니다. {keep} 팀은 건별로 미리 약속한 배송 기간을 따릅니다. {target} 팀의 배송 일수를 예상하세요.",
    ),
    (
        ("Cairo", "Alexandria"),
        ("카이로", "알렉산드리아"),
        "Where the label says {keep}, honor the time promised for that parcel. Where it says {normal}, apply normal supplier timing. The label says {target}. Delivery days?",
        "송장에 {keep} 표시가 있으면 해당 소포에 약속한 기간을 지킵니다. {normal} 표시가 있으면 공급사의 통상 기간을 씁니다. 송장에 {target} 표시가 있습니다. 배송은 며칠 걸릴까요?",
    ),
    (
        ("Ankara", "Izmir"),
        ("앙카라", "이즈미르"),
        "Start using regular supplier schedules again for {normal}. Continue meeting each buyer's agreed delivery time in {keep}. Estimate time to {target} in whole days.",
        "{normal}에서는 공급사의 일반 일정을 다시 쓰세요. {keep}에서는 구매자마다 합의한 배송 기간을 계속 지키세요. {target}까지 예상 기간은 며칠인가요?",
    ),
    (
        ("Oslo", "Bergen"),
        ("오슬로", "베르겐"),
        "Individual shipping commitments take effect as promised for {keep} orders. Supplier defaults determine transit for {normal} orders. How many days would you quote for {target}?",
        "{keep} 주문에는 개별 배송 약속이 그대로 적용됩니다. {normal} 주문의 운송 기간은 공급사 기본값으로 정합니다. {target}행은 며칠로 안내하시겠어요?",
    ),
    (
        ("Stockholm", "Malmo"),
        ("스톡홀름", "말뫼"),
        "Our {normal} desk has dropped delivery exceptions in favor of standard supplier timing. Our {keep} desk still honors individual commitments. Forecast delivery days to {target}.",
        "{normal} 접수처는 배송 예외를 없애고 공급사의 표준 기간을 적용합니다. {keep} 접수처는 개별 약속을 계속 지킵니다. {target}행의 배송 일수를 예측해 주세요.",
    ),
    (
        ("Prague", "Brno"),
        ("프라하", "브르노"),
        "{keep} parcels travel under the delivery terms promised to each customer. For {normal} parcels the supplier's standard duration takes over. How long is the {target} trip in days?",
        "{keep}행 소포는 고객과 개별 약속한 기간에 맞춰 배송합니다. {normal}행 소포에는 공급사의 표준 기간을 적용합니다. {target}까지 운송하는 데 며칠 걸리나요?",
    ),
    (
        ("Innsbruck", "Graz"),
        ("인스브루크", "그라츠"),
        "To handle {normal} shipments, restore the supplier's usual timetable. For {keep} shipments, retain the delivery promise in each order. Quote days for a shipment to {target}.",
        "{normal}행 화물에는 공급사의 기존 일반 일정을 복원하세요. {keep}행 화물에는 주문에 적힌 배송 약속을 유지하세요. {target}행 화물의 배송 일수를 안내하세요.",
    ),
    (
        ("Basel", "Geneva"),
        ("바젤", "제네바"),
        "Use the duration agreed with the recipient if the destination is {keep}. Use the supplier's published transit time if it's {normal}. Estimate days if it's {target}.",
        "목적지가 {keep}인 경우 수령인과 합의한 기간을 씁니다. {normal}인 경우 공급사가 공지한 운송 기간을 씁니다. {target}인 경우 며칠로 예상하나요?",
    ),
    (
        ("Tunis", "Sfax"),
        ("튀니스", "스팍스"),
        "Normal supplier delivery times have replaced personal arrangements in {normal}. Personal delivery arrangements remain in force in {keep}. Predict the days needed for a {target} order.",
        "{normal}에서는 고객별 약정을 공급사의 일반 배송 기간으로 대체했습니다. {keep}에서는 고객별 배송 약정이 여전히 유효합니다. {target} 주문에 필요한 일수를 예측하세요.",
    ),
    (
        ("Chengdu", "Wuhan"),
        ("청두", "우한"),
        "A parcel going to {keep} keeps its own promised delivery time. One going to {normal} gets the supplier's standard timing. Estimate days for one going to {target}.",
        "{keep}행 소포에는 건별로 약속한 배송 기간을 유지합니다. {normal}행 소포에는 공급사의 표준 기간을 적용합니다. {target}행 소포는 며칠이 걸릴지 예상하세요.",
    ),
    (
        ("Portland", "Tucson"),
        ("포틀랜드", "투손"),
        "For {normal}, the supplier's regular transit time is final. For {keep}, what we promised the individual customer is final. What delivery estimate in days goes on the {target} order?",
        "{normal}에서는 공급사의 통상 운송 기간을 최종 기준으로 삼습니다. {keep}에서는 개별 고객에게 약속한 기간이 최종 기준입니다. {target} 주문서의 예상 배송 일수는 얼마인가요?",
    ),
    (
        ("Dresden", "Munich"),
        ("드레스덴", "뮌헨"),
        "Send {keep} orders according to each customer's existing delivery agreement. Send {normal} orders on the supplier's normal timetable. How many days should we plan for {target}?",
        "{keep} 주문은 각 고객의 기존 배송 약정에 맞춰 보내세요. {normal} 주문은 공급사의 통상 일정대로 보내세요. {target} 주문의 배송 기간을 며칠로 잡을까요?",
    ),
    (
        ("Malaga", "Granada"),
        ("말라가", "그라나다"),
        "Estimate delivery to {normal} using the supplier's standard transit time. For {keep}, stick with the time originally promised to each buyer. How many days should we quote for {target}?",
        "{normal}행은 이제 공급사의 표준 일수로 배송 기간을 산정합니다. {keep}행은 건별 배송 약속대로 산정합니다. {target}행은 며칠로 안내하면 될까요?",
    ),
    (
        ("Breda", "Utrecht"),
        ("브레다", "위트레흐트"),
        "Leave each buyer's guaranteed shipping period unchanged in {keep}. Let standard supplier timing replace it in {normal}. Estimate the wait in days for a buyer in {target}.",
        "{keep}에서는 구매자마다 보장한 배송 기간을 그대로 두세요. {normal}에서는 공급사의 기본 기간으로 바꾸세요. {target} 구매자가 기다릴 일수는 얼마일까요?",
    ),
    (
        ("Sapporo", "Nagoya"),
        ("삿포로", "나고야"),
        "Destination rules give priority to standard supplier transit times in {normal} and to earlier customer-specific promises in {keep}. Calculate transit days to {target}.",
        "배송지 규정에 따라 {normal}에서는 공급사의 표준 운송 기간이, {keep}에서는 기존의 고객별 약속이 우선입니다. {target}까지의 운송 일수를 계산해 주세요.",
    ),
    (
        ("Gwangju", "Daejeon"),
        ("광주", "대전"),
        "Customers in {keep} can count on the shipping time they were individually promised. Those in {normal} follow the supplier's regular schedule. Days to deliver to {target}?",
        "{keep} 고객에게는 개별적으로 약속한 배송 기간을 보장합니다. {normal} 고객에게는 공급사의 일반 일정을 적용합니다. {target}까지 배송에 며칠이 걸릴까요?",
    ),
)


def bank(split):
    """Return family, English/Korean, role permutation, destination in that order."""
    if split not in ("train", "test"):
        raise ValueError("Expected train or test")
    families = _TRAIN if split == "train" else _TEST
    return [
        template.format(keep=names[flip], normal=names[1 - flip], target=names[target])
        for en, ko, en_text, ko_text in families
        for names, template in ((en, en_text), (ko, ko_text))
        for flip in range(2)
        for target in range(2)
    ]
