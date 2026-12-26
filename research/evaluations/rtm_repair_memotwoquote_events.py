"""Bilingual order changes and their referring expressions, paired by meaning."""

FAMILIES = (
    # Eight closely related pairs. The object or condition distinguishes the events.
    (
        (
            "Order {account} now specifies a teal glaze on the mug.",
            "The paper around the mug in order {account} was changed to silver.",
            "I mean the order where the cup itself got a different color.",
            "Look for the change to the color of the gift wrap.",
        ),
        (
            "{account} 주문의 머그잔에 청록색 유약을 쓰기로 했다.",
            "{account} 주문에서 머그잔을 감싸는 종이를 은색으로 바꿨다.",
            "잔 자체의 색상을 바꾼 주문을 말합니다.",
            "선물 포장지 빛깔을 달리한 건을 찾아 주세요.",
        ),
    ),
    (
        (
            "For {account}, the courier should now use the covered porch in wet weather.",
            "When the house is empty, the parcels for {account} now go to the caretaker.",
            "Which order has revised instructions for a rainy day?",
            "The change I have in mind applies when nobody is home.",
        ),
        (
            "{account} 주문은 비가 오면 지붕이 있는 현관에 두기로 했다.",
            "집이 비었을 때는 {account} 주문 물품을 관리인에게 맡기기로 바꿨다.",
            "우천 시 전달 방법을 수정한 주문은 어느 건인가요?",
            "거주자가 부재중일 때 적용되는 변경을 말한 거예요.",
        ),
    ),
    (
        (
            "The billing team replaced the email address for invoices on {account}.",
            "A new mobile number will receive dispatch alerts for {account}.",
            "Find the order where the payment paperwork goes to a different inbox.",
            "My question concerns the contact change for messages when the parcel leaves.",
        ),
        (
            "{account} 주문의 청구서를 보낼 전자우편 주소를 경리팀이 수정했다.",
            "{account} 주문이 출고될 때 알림을 받을 휴대폰 번호가 바뀌었다.",
            "대금 관련 서류의 수신 메일을 변경한 주문을 찾아 줘.",
            "물건이 발송됐다는 문자를 받을 연락처를 고친 건이 궁금합니다.",
        ),
    ),
    (
        (
            "On the card for {account}, the name after Dear was switched to italics.",
            "The sender's name at the foot of the card for {account} is now in bold.",
            "Select the order with a new type style for the person being greeted.",
            "It was the lettering of the signature that changed.",
        ),
        (
            "{account} 주문 카드 첫머리에 받는 이의 이름을 기울임꼴로 넣도록 수정했다.",
            "{account} 주문의 카드 하단에 보내는 사람 이름을 굵게 표시하기로 바꿨다.",
            "인사를 건네는 상대의 이름에 새 서체를 적용한 주문을 골라 주세요.",
            "끝에 적는 서명의 글자 모양을 고친 쪽입니다.",
        ),
    ),
    (
        (
            "The tailor widened the shoulders of the jacket ordered under {account}.",
            "For {account}, the jacket sleeves were shortened at the cuffs.",
            "I'm asking about the alteration that adds room across the upper back.",
            "Which jacket order was adjusted to expose more of the wrists?",
        ),
        (
            "재단사가 {account} 주문 재킷의 어깨너비를 늘렸다.",
            "{account} 주문은 재킷 소매 끝을 잘라 길이를 줄였다.",
            "등 윗부분에 여유를 더 준 수선 건이 궁금해요.",
            "손목이 더 드러나도록 손본 재킷은 어느 주문인가요?",
        ),
    ),
    (
        (
            "The monthly tea selection for {account} changed from jasmine to mint.",
            "In {account}, the complimentary tea sampler was replaced with a citrus blend.",
            "Refer to the order that changed the flavor of the regular subscription.",
            "I want the one where the free tasting portion changed.",
        ),
        (
            "{account} 주문의 매달 받는 차를 재스민에서 민트로 변경했다.",
            "{account} 주문에 덤으로 넣는 시음용 차를 감귤 혼합차로 교체했다.",
            "정기 구독하는 차의 맛을 바꾼 주문을 가리킵니다.",
            "무료로 맛보는 견본이 달라진 건을 원해요.",
        ),
    ),
    (
        (
            "For the desk on {account}, the maker trimmed the distance from left to right.",
            "The desktop for {account} now extends farther from the wall toward the chair.",
            "Point me to the order where the desk takes up less width.",
            "This concerns the increase in the depth of the work surface.",
        ),
        (
            "{account} 주문의 책상은 좌우 길이를 줄여 제작하기로 했다.",
            "{account} 주문은 책상 상판이 벽에서 의자 쪽으로 더 길어지도록 바꿨다.",
            "책상이 차지하는 가로 폭을 좁힌 주문을 알려 주세요.",
            "작업대의 앞뒤 깊이를 늘린 일과 관련된 건이에요.",
        ),
    ),
    (
        (
            "Saturday collections for {account} moved to the east entrance.",
            "The shop moved weekday pickups for {account} to the garden gate.",
            "The revised weekend collection point is what matters here.",
            "Choose the order whose pickup location changed for Monday through Friday.",
        ),
        (
            "{account} 주문의 토요일 수령 장소를 동쪽 출입구로 옮겼다.",
            "가게에서 {account} 주문의 평일 인도 장소를 정원 문으로 변경했다.",
            "제가 찾는 건 주말에 찾아가는 곳이 바뀐 주문입니다.",
            "월요일부터 금요일까지 물건을 받는 지점을 바꾼 주문을 선택해 줘.",
        ),
    ),
    # Sixteen pairs whose changes concern different parts of an order.
    (
        (
            "A spare set of guitar strings was added to {account}.",
            "The buyer switched {account} to payment on collection.",
            "I need the order with extra replacements for a musical instrument.",
            "Use the purchase where the customer now pays at pickup.",
        ),
        (
            "{account} 주문에 여분의 기타 줄 한 세트를 추가했다.",
            "구매자가 {account} 주문의 대금 결제 방식을 수령 시 지불로 바꿨다.",
            "악기에 쓸 예비 소모품을 더 넣은 주문이 필요해요.",
            "손님이 물건을 찾으면서 돈을 내기로 한 건으로 해 줘.",
        ),
    ),
    (
        (
            "On {account}, shredded paper took the place of foam padding.",
            "The wheels on the suitcase in {account} were upgraded to silent casters.",
            "Which order uses a different material to absorb bumps in transit?",
            "I'm referring to the luggage modified to roll more quietly.",
        ),
        (
            "{account} 주문은 발포 완충재 대신 잘게 자른 종이를 넣기로 했다.",
            "{account} 주문의 여행 가방 바퀴를 저소음 제품으로 교체했다.",
            "운송 중 충격을 흡수하는 소재를 바꾼 주문은 어느 건이에요?",
            "끌고 다닐 때 소리가 덜 나게 손본 짐 가방을 말해요.",
        ),
    ),
    (
        (
            "A digital receipt now accompanies the purchase under {account}.",
            "The dog collar in {account} now fastens with a metal clip.",
            "Pick the order that added electronic proof of purchase.",
            "My request is about the new clasp on the pet accessory.",
        ),
        (
            "{account} 주문에 전자 영수증을 발급하는 절차를 추가했다.",
            "{account} 주문의 강아지 목줄에 금속 고리를 달아 잠그도록 변경했다.",
            "구매 증빙을 디지털로도 받게 된 주문을 골라 줘.",
            "반려동물 용품의 잠금장치가 바뀐 건에 관한 요청이에요.",
        ),
    ),
    (
        (
            "The candle in {account} was changed to a lavender scent.",
            "For {account}, the workshop will now send a photo before sealing the box.",
            "Find the purchase with a different fragrance.",
            "I'm interested in the new visual check before packing is complete.",
        ),
        (
            "{account} 주문의 양초를 라벤더 향으로 바꿨다.",
            "{account} 주문은 공방에서 상자를 봉하기 전에 사진을 보내기로 했다.",
            "향기가 달라진 제품을 주문한 건을 찾아 줘.",
            "포장을 마치기 전에 이미지로 확인하는 절차를 추가한 건이 궁금해요.",
        ),
    ),
    (
        (
            "A roll tube will replace the flat mailer for the poster in {account}.",
            "Delivery of {account} now requires a signature at the door.",
            "I mean the artwork that will travel curled up.",
            "Please identify the order where the recipient must sign for the parcel.",
        ),
        (
            "{account} 주문의 포스터는 납작한 봉투 대신 원통에 넣어 보내기로 했다.",
            "{account} 주문은 이제 현관에서 서명을 받아야 배달이 완료된다.",
            "그림을 둥글게 말아서 운송하기로 한 쪽이에요.",
            "택배를 받는 사람이 직접 이름을 적어야 하는 주문을 짚어 주세요.",
        ),
    ),
    (
        (
            "The bookstore added a cloth bookmark to {account}.",
            "Separate parcels for {account} were combined into a single shipment.",
            "Which order gained a fabric strip for marking a page?",
            "Use the one that switched to consolidated delivery.",
        ),
        (
            "서점에서 {account} 주문에 천으로 된 책갈피를 넣기로 했다.",
            "따로 발송하던 {account} 주문의 꾸러미를 하나로 합쳤다.",
            "읽던 쪽을 표시할 헝겊 띠를 추가한 주문은 어느 건인가요?",
            "묶음 배송으로 변경한 건으로 해 주세요.",
        ),
    ),
    (
        (
            "The instructions for the kit on {account} will now be printed in Spanish.",
            "A discount for bulk purchases was applied to {account}.",
            "Select the purchase with a change in the language of the manual.",
            "I mean the order that became cheaper because of the quantity bought.",
        ),
        (
            "{account} 주문의 조립 안내서는 스페인어로 인쇄하도록 변경했다.",
            "{account} 주문에 대량 구매 할인을 적용했다.",
            "설명서에 쓰는 언어를 바꾼 주문을 선택해 줘.",
            "구입한 수량 덕분에 가격이 내려간 건을 뜻합니다.",
        ),
    ),
    (
        (
            "The print shop moved the logo on {account} to the back of the shirt.",
            "The buyer added an insulated pouch for the chocolates in {account}.",
            "My question is about the new position of the brand mark.",
            "Find the order with extra protection against melting.",
        ),
        (
            "인쇄소가 {account} 주문의 상표 그림을 셔츠 뒷면으로 옮겼다.",
            "구매자가 {account} 주문의 초콜릿에 보냉 주머니를 추가했다.",
            "로고를 넣는 위치가 바뀐 쪽을 묻고 있어요.",
            "내용물이 녹지 않도록 포장을 보강한 주문을 찾아 줘.",
        ),
    ),
    (
        (
            "The planter for {account} will have drainage holes drilled in its base.",
            "The shop added a return postage voucher to {account}.",
            "Which purchase was modified to let excess water escape?",
            "I'd like the order that includes a credit for sending goods back.",
        ),
        (
            "{account} 주문의 화분은 바닥에 배수 구멍을 뚫어 주기로 했다.",
            "가게가 {account} 주문에 반송 우편료 쿠폰을 추가했다.",
            "고인 물이 빠져나가도록 가공을 더한 주문이 어느 건이죠?",
            "물건을 돌려보낼 때 운임을 지원받는 쪽을 원합니다.",
        ),
    ),
    (
        (
            "For {account}, the bakery replaced the round cake with a square one.",
            "The florist moved the handoff for {account} from the lobby to the stage door.",
            "I'm referring to the dessert whose shape changed.",
            "Locate the purchase with revised directions for where to deliver the flowers.",
        ),
        (
            "제과점이 {account} 주문의 원형 케이크를 사각형으로 바꿨다.",
            "꽃집은 {account} 주문의 전달 지점을 로비에서 무대 출입구로 옮겼다.",
            "디저트 모양을 달리한 쪽을 말하는 거예요.",
            "꽃다발을 가져다줄 장소를 수정한 주문을 찾아 주세요.",
        ),
    ),
    (
        (
            "The printer doubled the number of invitations in {account}.",
            "Order {account} now includes assembly of the shelving unit at home.",
            "Choose the purchase where the print run grew.",
            "I'm asking about the added furniture setup service.",
        ),
        (
            "인쇄소가 {account} 주문의 초대장 수량을 두 배로 늘렸다.",
            "{account} 주문에 집에서 선반을 조립해 주는 서비스가 추가됐다.",
            "인쇄 부수가 많아진 주문을 골라 주세요.",
            "가구 설치 서비스를 더한 쪽에 관해 묻고 있어요.",
        ),
    ),
    (
        (
            "The camera bag on {account} was upgraded to include a shoulder strap.",
            "The vendor agreed to split the bill for {account} between two departments.",
            "What I mean is the purchase that now offers a hands-free way to carry the bag.",
            "The relevant order divides the cost across teams.",
        ),
        (
            "{account} 주문의 카메라 가방에 어깨끈을 달기로 했다.",
            "판매자가 {account} 주문의 비용을 두 부서로 나눠 청구하기로 했다.",
            "가방을 손에 들지 않고 멜 수 있게 된 주문을 뜻해요.",
            "팀별로 금액을 분담하게 된 건이 해당됩니다.",
        ),
    ),
    (
        (
            "The notebook in {account} was switched from ruled to dotted pages.",
            "A bicycle messenger will now deliver {account} instead of a van.",
            "Please use the order where the pattern on the writing paper changed.",
            "I have the change of transport mode in mind.",
        ),
        (
            "{account} 주문의 공책 속지를 줄무늬에서 점무늬로 바꿨다.",
            "{account} 주문은 승합차 대신 자전거 배달원이 전달하기로 했다.",
            "필기용 종이에 찍힌 무늬를 바꾼 주문으로 해 주세요.",
            "운송 수단을 변경한 경우를 생각하고 있어요.",
        ),
    ),
    (
        (
            "An extra year of repair coverage was added to {account}.",
            "The ceramic bowls for {account} will now be packed in individual cartons.",
            "Which purchase got a longer warranty?",
            "I want the order where each piece of tableware gets its own box.",
        ),
        (
            "{account} 주문에 수리 보장 기간을 일 년 더 추가했다.",
            "{account} 주문의 도자기 그릇은 각각 별도 상자에 포장하도록 바꿨다.",
            "품질 보증 기한이 늘어난 주문은 어떤 건가요?",
            "식기를 한 점씩 따로 담는 쪽을 원해요.",
        ),
    ),
    (
        (
            "The coffee for {account} is now ground for a French press.",
            "The museum shop included a certificate of authenticity with {account}.",
            "Find the order where the beans are prepared for a particular brewing method.",
            "I'm referring to the purchase that gained a document confirming it's genuine.",
        ),
        (
            "{account} 주문은 커피를 프렌치프레스용으로 갈아 주도록 변경했다.",
            "박물관 상점이 {account} 주문에 정품 인증서를 동봉하기로 했다.",
            "추출 방식에 맞춰 원두를 분쇄하는 주문을 찾아 주세요.",
            "진품임을 증명하는 서류를 더한 건을 가리켜요.",
        ),
    ),
    (
        (
            "The buyer chose curved corners for the photo prints in {account}.",
            "The grocery order under {account} now comes in a reusable tote.",
            "It's the purchase where the edges of the pictures will be rounded.",
            "The change concerns a shopping bag designed for repeated use.",
        ),
        (
            "구매자가 {account} 주문의 인화 사진 모서리를 곡선으로 다듬도록 요청했다.",
            "{account} 주문의 식료품은 여러 번 쓸 수 있는 장바구니에 담기로 바꿨다.",
            "사진 귀퉁이를 둥글게 만들기로 한 주문이에요.",
            "재사용 가능한 쇼핑백으로 변경한 건을 뜻해요.",
        ),
    ),
)
