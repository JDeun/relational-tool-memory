"""Parallel workplace situations for the independent R7786 intent panel."""


def pairs():
    return (
        (
            "Logistics",
            (
                "The dock team booked a supplier delivery into warehouse stock.",
                "The dock team released a consignment to the delivery driver.",
                "The crates we bought just came off the truck. Can we put them on the shelves?",
                "The truck is here to collect what we packed. Can the load leave the building?",
            ),
            (
                "하역장에서 납품업체가 보낸 물품을 창고에 입고 처리했다.",
                "하역장에서 배송 기사에게 넘길 물품을 출고 처리했다.",
                "주문해 둔 상자를 트럭에서 다 내렸어요. 이제 선반에 들여놔도 될까요?",
                "포장을 마친 상자를 실으러 트럭이 왔어요. 이제 밖으로 내보내도 될까요?",
            ),
        ),
        (
            "Logistics",
            (
                "Dispatch assigned a van to a workshop for preventive maintenance.",
                "Dispatch assigned a van to a charging bay for the overnight shift.",
                "The inspection is due before this vehicle goes out again. Where can a mechanic see it?",
                "This vehicle lacks the range to finish its route. Where can we plug it in?",
            ),
            (
                "배차 담당자가 정기 점검을 위해 승합차를 정비소로 보냈다.",
                "배차 담당자가 야간 운행에 대비해 승합차를 충전 구역으로 보냈다.",
                "다음 운행 전에 차 상태를 살펴야 할 때가 됐어요. 어디서 기술자에게 맡길까요?",
                "지금 배터리로는 운행을 못 마쳐요. 어디에 가면 전원을 연결할 수 있나요?",
            ),
        ),
        (
            "Logistics",
            (
                "The stock crew moved cartons into the picking area to replenish a fast seller.",
                "The stock crew moved surplus cartons out of the picking area to reserve storage.",
                "Packers keep running out of this item. Could we bring more within reach?",
                "Packers have no room to work around this item. Could we put the excess elsewhere?",
            ),
            (
                "재고팀이 잘 팔리는 상품을 보충하려고 집품 구역에 박스를 옮겨 놓았다.",
                "재고팀이 여분 상품을 보관하려고 집품 구역에서 박스를 빼냈다.",
                "포장하는 분들이 이 품목을 자꾸 다 써 버려요. 가까이 더 갖다 놓을까요?",
                "이 품목이 자리를 다 차지해 포장하기 어렵대요. 남는 건 따로 둘까요?",
            ),
        ),
        (
            "Logistics",
            (
                "The carrier used shipment records to document who accepted custody at the destination.",
                "The carrier used shipment records to document refrigeration throughout transit.",
                "The shop says nobody took the goods. Can we establish who signed for them?",
                "The shop says the goods arrived warm. Can we establish whether they stayed cold on the road?",
            ),
            (
                "운송사가 화물 이력을 조회해 도착지에서 인수한 사람을 확인했다.",
                "운송사가 화물 이력을 조회해 이동 중 냉장 상태가 유지됐는지 확인했다.",
                "매장에서는 아무도 물건을 받지 않았대요. 누가 서명했는지 알 수 있을까요?",
                "매장에서는 물건이 미지근했대요. 오는 내내 차갑게 실려 왔는지 알 수 있을까요?",
            ),
        ),
        (
            "Scheduling",
            (
                "The host kept the room reserved beyond the planned end of the workshop.",
                "The host released the workshop room for other bookings ahead of schedule.",
                "The discussion is still going. Can we stay here a little longer?",
                "The discussion wrapped up quickly. Can we let another team use this space now?",
            ),
            (
                "진행자가 워크숍 종료 예정 시각을 넘겨 회의실 예약을 연장했다.",
                "진행자가 다른 팀도 쓰도록 워크숍 회의실의 남은 예약을 취소했다.",
                "아직 토론이 안 끝났어요. 여기 조금 더 있어도 될까요?",
                "토론이 일찍 끝났어요. 이제 이 자리를 다른 분들께 내드려도 될까요?",
            ),
        ),
        (
            "Scheduling",
            (
                "The supervisor arranged cover for an absent member of the evening crew.",
                "The supervisor arranged extra help for the regular evening crew during a rush.",
                "Someone on tonight's rota called in sick. Who can take their place?",
                "Everyone on tonight's rota is coming, but the queue is growing. Who can join them?",
            ),
            (
                "관리자가 저녁 근무조에 결원이 생겨 대체 인력을 배정했다.",
                "관리자가 바쁜 시간에 대비해 저녁 근무조에 추가 인력을 배정했다.",
                "오늘 밤에 일할 분이 아프다고 연락했어요. 누가 대신 나올 수 있을까요?",
                "오늘 밤에는 다들 나오지만 대기 줄이 길어져요. 누가 더 와 줄 수 있을까요?",
            ),
        ),
        (
            "Scheduling",
            (
                "The coordinator protected uninterrupted calendar time for individual planning.",
                "The coordinator found a common calendar opening for a planning session.",
                "I need to work on the proposal alone. Could you keep people from booking me?",
                "I need everyone to work on the proposal together. When are we all free?",
            ),
            (
                "담당자가 개인 기획 작업에 집중할 수 있도록 일정표에서 해당 시간을 막아 뒀다.",
                "담당자가 기획 회의를 열 수 있도록 일정표에서 공통 여유 시간을 찾았다.",
                "제안서는 혼자 써야 해요. 그동안 다른 약속이 안 잡히게 해 주시겠어요?",
                "제안서는 다 같이 써야 해요. 전원이 모일 수 있는 때가 언제인가요?",
            ),
        ),
        (
            "Scheduling",
            (
                "The organizer made a holiday exception to the recurring briefing.",
                "The organizer revised the regular briefing slot for the entire season.",
                "The office is closed for the festival. Can we move that meeting and leave the rest alone?",
                "Our opening hours have changed for good. Can we move these meetings from now on?",
            ),
            (
                "주최자가 공휴일과 겹친 정기 브리핑만 예외로 옮겼다.",
                "주최자가 시즌 내내 적용될 정기 브리핑 시간을 변경했다.",
                "축제 날에는 사무실이 쉬어요. 다른 날은 그대로 두고 그날 모임만 조정할까요?",
                "앞으로 계속 영업시간이 달라져요. 이제부터 모임을 새 시간에 맞출까요?",
            ),
        ),
        (
            "E-commerce",
            (
                "Checkout prepared a gift receipt so the recipient could exchange the purchase.",
                "Checkout prepared an itemized receipt for the purchaser's expense claim.",
                "My friend may need a different size. Can I include proof of purchase without showing the price?",
                "My employer will pay me back. Can I get proof of what I paid for each item?",
            ),
            (
                "결제 단계에서 받는 사람이 교환할 수 있도록 선물용 영수증을 발급했다.",
                "결제 단계에서 구매자가 경비를 청구할 수 있도록 품목별 영수증을 발급했다.",
                "친구한테 크기가 안 맞을 수 있어요. 가격은 안 보여도 산 곳을 증명할 수 있게 해 주세요.",
                "회사에서 돈을 돌려준대요. 물건마다 얼마를 냈는지 증빙할 수 있게 해 주세요.",
            ),
        ),
        (
            "E-commerce",
            (
                "Catalog staff linked alternative search terms to a product listing.",
                "Catalog staff consolidated duplicate listings for an identical product.",
                "Shoppers call this by a nickname and get no results. Can they find it under that name too?",
                "Shoppers see this item under different names. Can we stop it appearing repeatedly?",
            ),
            (
                "상품 관리자가 같은 제품을 찾을 수 있도록 다른 검색어를 연결했다.",
                "상품 관리자가 같은 제품의 중복 등록 페이지를 통합했다.",
                "손님들이 별명으로 부르면 아무것도 안 나온대요. 그 이름으로도 찾게 해 주세요.",
                "손님들 화면에 물건이 이름만 달리해서 거듭 뜬대요. 반복해서 나오지 않게 해 주세요.",
            ),
        ),
        (
            "E-commerce",
            (
                "The store offered a discount to thank frequent buyers for their loyalty.",
                "The store offered a discount to encourage visitors who had never purchased.",
                "Could we reward people who keep coming back to order from us?",
                "Could we give people who have only browsed a reason to try ordering?",
            ),
            (
                "매장에서 단골 고객에게 꾸준한 이용에 대한 감사로 할인 혜택을 줬다.",
                "매장에서 구매 이력이 없는 방문자에게 신규 고객 할인 혜택을 줬다.",
                "계속 다시 찾아와 주문하는 분들께 보답하고 싶어요.",
                "늘 구경만 하던 분들도 주문해 볼 마음이 들게 하고 싶어요.",
            ),
        ),
        (
            "E-commerce",
            (
                "The storefront recommended accessories compatible with the selected item.",
                "The storefront recommended a substitute when the selected item sold out.",
                "I'm keeping this camera. What else should I buy to use with it?",
                "I can't get this camera. Which other model would serve the same purpose?",
            ),
            (
                "쇼핑몰에서 선택한 상품에 맞는 부속품을 추천했다.",
                "쇼핑몰에서 선택한 상품이 품절돼 대체품을 추천했다.",
                "이 카메라는 살 거예요. 같이 쓰려면 뭘 더 사면 좋을까요?",
                "이 카메라는 구할 수 없어요. 같은 용도로 쓸 만한 다른 기종이 있을까요?",
            ),
        ),
        (
            "Travel",
            (
                "The rail desk selected seats in a quiet carriage for a business traveler.",
                "The rail desk selected neighboring seats for a group traveling together.",
                "I need to concentrate on a report on the train. Can I sit away from chatter?",
                "We want to talk on the train. Can we sit beside each other?",
            ),
            (
                "철도 예약 창구에서 출장객을 위해 정숙 객차에 자리를 잡았다.",
                "철도 예약 창구에서 일행을 위해 서로 붙어 있는 자리를 잡았다.",
                "기차에서 보고서에 집중해야 해요. 대화 소리가 덜 들리는 곳에 앉을 수 있을까요?",
                "기차에서 서로 얘기하고 싶어요. 옆에 나란히 앉을 수 있을까요?",
            ),
        ),
        (
            "Travel",
            (
                "Hotel staff arranged access to a guest room before normal check-in.",
                "Hotel staff guaranteed a guest room despite an arrival after reception closed.",
                "My flight lands at dawn. Can I go straight upstairs and rest?",
                "My flight won't land until midnight. Can you make sure I still have a place to stay?",
            ),
            (
                "호텔에서 정해진 입실 시각 전에도 투숙객이 객실을 쓰도록 조치했다.",
                "호텔에서 프런트 마감 후 도착하는 투숙객의 객실을 확보해 뒀다.",
                "비행기가 새벽에 내려요. 곧바로 방에 올라가서 쉴 수 있을까요?",
                "비행기가 자정에야 내려요. 그때까지 묵을 방을 꼭 남겨 주시겠어요?",
            ),
        ),
        (
            "Travel",
            (
                "The agent chose an itinerary that avoided changing planes.",
                "The agent chose an itinerary with time to visit a connecting city.",
                "Could we fly all the way there without having to board another aircraft?",
                "Could we fit in some sightseeing between flights on the way there?",
            ),
            (
                "여행사에서 도중에 비행기를 갈아타지 않는 여정을 골랐다.",
                "여행사에서 환승 도시를 둘러볼 여유가 있는 여정을 골랐다.",
                "목적지까지 직항으로 쭉 갈 수 있을까요?",
                "목적지로 가는 길에 경유지에서 잠시 관광할 수 있을까요?",
            ),
        ),
        (
            "Travel",
            (
                "The visitor center booked a self-guided museum tour with recorded commentary.",
                "The visitor center booked a museum tour led by a local historian.",
                "I'd like to wander through the exhibits at my own pace and listen through headphones.",
                "I'd like to walk through the exhibits with someone who can answer my questions.",
            ),
            (
                "관광 안내소에서 녹음된 해설을 듣고 혼자 다니는 박물관 관람을 예약했다.",
                "관광 안내소에서 지역 역사 전문가가 이끄는 박물관 관람을 예약했다.",
                "이어폰을 끼고 전시물을 보면서 제 속도에 맞춰 돌아보고 싶어요.",
                "전시물을 보다 궁금한 점이 생기면 바로 물어볼 수 있는 분과 동행하고 싶어요.",
            ),
        ),
        (
            "Documents",
            (
                "The records office prepared a public copy with personal details withheld.",
                "The records office prepared an unabridged copy for a confidential audit.",
                "Neighbours want to see the report. How can we share it without identifying anyone?",
                "The inspectors have clearance. Can they see the report with every name intact?",
            ),
            (
                "기록실에서 개인 정보를 가린 대외 공개용 자료를 준비했다.",
                "기록실에서 비공개 감사에 쓸 누락 없는 자료를 준비했다.",
                "동네 분들도 보고서를 보고 싶대요. 누가 누구인지 드러나지 않게 보여 줄 수 있을까요?",
                "조사관들은 열람 권한이 있어요. 이름이 다 나오는 보고서를 보여 줄 수 있을까요?",
            ),
        ),
        (
            "Documents",
            (
                "The editor compared versions to trace changes made during review.",
                "The editor incorporated agreed revisions into the final manuscript.",
                "Before we sign off, could I see exactly where the draft differs from what I sent?",
                "Everyone has signed off. Can we get the draft ready for print with the suggestions we accepted?",
            ),
            (
                "편집자가 검토 중 달라진 부분을 파악하려고 판본을 대조했다.",
                "편집자가 합의된 수정 사항을 최종 원고에 반영했다.",
                "승인하기 전에 제가 보냈을 때와 지금 초안이 어디가 다른지 볼 수 있을까요?",
                "승인이 끝났어요. 채택한 의견을 살려서 초안을 인쇄에 넘길 수 있게 해 주세요.",
            ),
        ),
        (
            "Documents",
            (
                "The office collected electronic signatures to formalize an agreement.",
                "The office collected acknowledgments that a notice had been read.",
                "We need each party to commit to these terms. Can we make the deal binding?",
                "We only need proof that staff have seen this. Can they confirm without agreeing to anything?",
            ),
            (
                "사무국은 계약 체결을 위해 전자 서명을 받았다.",
                "사무국은 공지 열람 여부를 확인하는 회신을 받았다.",
                "당사자들이 이 조건을 지키기로 확약해야 해요. 법적 효력이 생기게 할 수 있을까요?",
                "직원들이 내용을 봤다는 증거만 필요해요. 동의까지 요구하지 않고 처리할 수 있을까요?",
            ),
        ),
        (
            "Documents",
            (
                "The archive made the wording of scanned pages searchable.",
                "The archive preserved the visual detail of scanned pages for conservation work.",
                "Can historians find every mention of a family name without reading the whole collection?",
                "Can historians inspect the ink and paper texture without handling the originals?",
            ),
            (
                "자료관은 스캔한 문헌의 본문을 검색할 수 있도록 했다.",
                "자료관은 보존 작업에 쓰도록 스캔한 문헌의 시각적 세부를 살렸다.",
                "연구자들이 소장품을 다 읽지 않고도 어느 대목에 특정 성씨가 나오는지 찾을 수 있을까요?",
                "연구자들이 실물을 만지지 않고도 먹의 번짐과 종이의 결을 살펴볼 수 있을까요?",
            ),
        ),
        (
            "Customer support",
            (
                "The help desk linked incoming tickets to a widespread outage.",
                "The help desk reopened a resolved ticket after an individual fault returned.",
                "People across the region lost service together. Can we track their reports as a common problem?",
                "Only my connection has failed again. Could you pick up where we left off with my case?",
            ),
            (
                "상담실에서 접수된 문의들을 광범위한 서비스 장애 건에 연결했다.",
                "상담실에서 특정 이용자의 오류가 재발해 종결한 문의를 다시 열었다.",
                "지역 곳곳에서 동시에 접속이 끊겼대요. 제보들을 같은 문제로 묶어 관리할까요?",
                "저만 또 접속이 안 돼요. 지난번에 처리하던 건을 이어서 봐 주실래요?",
            ),
        ),
        (
            "Customer support",
            (
                "The agent escalated a request because a critical deadline was at risk.",
                "The agent referred a request for specialist advice at normal priority.",
                "The store cannot open this morning unless this is sorted out. Can someone act immediately?",
                "The store can wait, but this needs someone who understands payroll. Can the right team take it?",
            ),
            (
                "상담원이 중요한 기한을 놓칠 우려가 있어 요청을 긴급 건으로 올렸다.",
                "상담원이 요청의 우선순위를 유지한 채 전문 부서로 넘겼다.",
                "당장 해결하지 않으면 아침에 가게 문을 못 열어요. 바로 나서 주실 수 있나요?",
                "가게 쪽은 기다려도 된대요. 급여 업무에 밝은 분이 맡아 주실 수 있나요?",
            ),
        ),
        (
            "Customer support",
            (
                "The support team arranged a return call to walk a customer through setup.",
                "The support team sent a written setup guide for the customer to consult later.",
                "I'd like to talk to someone while I get started. Could they ring me when I'm at my desk?",
                "I'll be getting started on my own. Could I have instructions I can keep and refer back to?",
            ),
            (
                "고객센터에서 설치 과정을 실시간으로 안내하려고 다시 전화할 약속을 잡았다.",
                "고객센터에서 나중에 참고할 수 있도록 설치 안내문을 보냈다.",
                "처음 시작할 때 누군가와 대화하면서 하고 싶어요. 제가 자리에 있을 때 연락 주실래요?",
                "혼자 시작할 예정이에요. 곁에 두고 그때그때 읽을 수 있게 방법을 알려 주실래요?",
            ),
        ),
        (
            "Customer support",
            (
                "The survey asked customers to rate the assistance they received.",
                "The survey asked customers to rate the product's ease of use.",
                "We want to know if people felt heard when they contacted us. Can we ask about their experience?",
                "We want to know if people could operate the device without help. Can we ask about their experience?",
            ),
            (
                "만족도 조사에서 고객이 받은 상담 서비스의 품질을 평가받았다.",
                "만족도 조사에서 고객이 느낀 제품의 사용 편의성을 평가받았다.",
                "연락해 온 분들이 자기 이야기를 잘 들어 줬다고 느꼈는지 묻고 싶어요.",
                "기기를 다뤄 본 분들이 남의 도움 없이도 잘 쓸 수 있었는지 묻고 싶어요.",
            ),
        ),
        (
            "Learning management",
            (
                "The registrar added a student to the waiting list for a full class.",
                "The registrar allowed a student to audit a class without earning credit.",
                "All seats are taken. Can I be considered for enrolment if someone drops out?",
                "I'd like to sit in on the lectures without having them count towards my degree. Is that possible?",
            ),
            (
                "교무처에서 정원이 찬 강좌의 수강 희망자를 대기 명단에 올렸다.",
                "교무처에서 학점을 부여하지 않는 조건으로 강좌 청강을 허가했다.",
                "빈자리가 없네요. 누군가 신청을 취소하면 제가 들어갈 기회를 받을 수 있을까요?",
                "졸업 요건에 포함되지 않아도 돼요. 강의만 들으러 가도 될까요?",
            ),
        ),
        (
            "Learning management",
            (
                "The instructor used assessment results to place new learners at an appropriate level.",
                "The instructor used assessment results to certify that learners had completed the course.",
                "Which class should I join based on what I already know?",
                "Can I show my employer that I met all the requirements of the class I finished?",
            ),
            (
                "강사가 평가 결과를 바탕으로 신입생을 수준에 맞는 반에 배정했다.",
                "강사가 평가 결과를 바탕으로 수강생의 과정 이수를 인증했다.",
                "제가 지금 아는 정도면 어느 수업에 들어가는 게 좋을까요?",
                "마친 수업에서 요구하는 조건을 다 채웠다고 회사에 증명할 수 있을까요?",
            ),
        ),
        (
            "Learning management",
            (
                "The teaching team gave students formative feedback on draft assignments.",
                "The teaching team checked whether graders applied the marking criteria consistently.",
                "Can we help the authors see what to improve before they hand in their work?",
                "Can we check whether the same work gets a fair mark regardless of who assesses it?",
            ),
            (
                "교수진이 과제 초안을 낸 학생들에게 보완할 점을 짚어 줬다.",
                "교수진이 채점자들이 과제 평가 기준을 일관되게 적용하는지 점검했다.",
                "글을 쓴 사람들이 제출 전에 어디를 다듬으면 좋을지 알 수 있게 도와줄까요?",
                "누가 심사하든 같은 글에 공정한 점수가 나오는지 살펴볼까요?",
            ),
        ),
        (
            "Learning management",
            (
                "The training portal assigned a mandatory module to staff who needed to renew their certification.",
                "The training portal suggested an optional module to staff interested in developing new skills.",
                "Can we make sure everyone whose qualification is about to lapse takes the required class?",
                "Can we let colleagues explore a new subject in their spare time without adding to their obligations?",
            ),
            (
                "교육 시스템에서 자격 갱신 대상 직원에게 필수 과목을 배정했다.",
                "교육 시스템에서 역량 개발을 원하는 직원에게 선택 과목을 권했다.",
                "유효 기간이 곧 끝나는 분들이 빠짐없이 의무 수업을 듣게 할 수 있을까요?",
                "동료들이 부담 없이 여가에 관심 분야를 배워 볼 기회를 줄 수 있을까요?",
            ),
        ),
        (
            "Media",
            (
                "The producer commissioned captions conveying dialogue and sounds for deaf audiences.",
                "The producer commissioned a dubbed soundtrack for an overseas release.",
                "How can viewers follow the voices and the doorbell if they can't hear the film?",
                "How can viewers abroad hear the actors speaking their own language instead of reading subtitles?",
            ),
            (
                "제작자가 청각 장애인을 위해 대사와 효과음을 담은 자막을 의뢰했다.",
                "제작자가 해외 개봉을 위해 현지어 더빙을 의뢰했다.",
                "영화 소리가 안 들려도 인물들이 무슨 말을 하고 언제 초인종이 울리는지 알게 해 주세요.",
                "다른 나라 관객이 화면의 글을 읽지 않고도 모국어로 배우들의 말을 듣게 해 주세요.",
            ),
        ),
        (
            "Media",
            (
                "The rights team cleared a video for private viewing by editorial staff.",
                "The rights team licensed a video for commercial broadcast by partner stations.",
                "Can our reviewers watch this footage behind closed doors while we decide whether to run it?",
                "Can other networks pay to air this footage on their own channels?",
            ),
            (
                "권리 관리팀에서 편집진의 비공개 시사회에 영상 사용을 허가했다.",
                "권리 관리팀에서 제휴 방송사에 영상의 유료 송출 권한을 줬다.",
                "내보낼지 정하는 동안 사내 심사자들끼리만 이 장면을 볼 수 있을까요?",
                "다른 채널에서 대가를 내고 이 장면을 시청자들에게 보여 줄 수 있을까요?",
            ),
        ),
        (
            "Media",
            (
                "The sound editor reduced background noise in the interview recording.",
                "The sound editor balanced the interview recording across speakers.",
                "The fan makes it hard to hear the conversation. Could we make the voices clearer?",
                "I keep adjusting the volume when the guest takes over from the host. Can we make it easier to listen?",
            ),
            (
                "음향 편집자가 대담 녹음에 섞인 주변 잡음을 줄였다.",
                "음향 편집자가 대담 녹음에서 화자 간 음량 차이를 조정했다.",
                "선풍기 때문에 얘기가 잘 안 들려요. 목소리가 더 또렷하게 들리면 좋겠어요.",
                "진행자에서 손님으로 말하는 사람이 바뀔 때마다 소리 조절을 해야 해요. 편하게 들을 수 있을까요?",
            ),
        ),
        (
            "Media",
            (
                "The sports desk scheduled a replay of the entire match.",
                "The sports desk scheduled a highlights package of the match.",
                "I missed the game and want to see every play, including the quiet stretches. What can I watch?",
                "I missed the game and have very little time. What can I watch to catch the decisive moments?",
            ),
            (
                "스포츠 편성팀에서 경기 전편을 다시 방송하기로 했다.",
                "스포츠 편성팀에서 경기의 주요 장면을 모은 프로그램을 방송하기로 했다.",
                "시합을 놓쳤어요. 별일 없던 구간까지 빠짐없이 보고 싶은데 뭘 보면 될까요?",
                "시합을 놓쳤는데 시간이 별로 없어요. 승부를 가른 순간만 보려면 뭘 보면 될까요?",
            ),
        ),
    )
