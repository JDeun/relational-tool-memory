"""Visitor rules and facilities at a fictional local history museum."""

ROWS = (
    (
        (
            "Can I sketch with charcoal in the portrait gallery?",
            "The portrait gallery welcomes charcoal sketches.",
            "The only drawing medium permitted among the portraits is graphite.",
            "Visitors drawing the portraits may use either charcoal or pencil.",
            "Charcoal drawing is restricted to the studio outside the portrait gallery.",
        ),
        (
            "초상화 전시실에서 목탄으로 그림을 그려도 되나요?",
            "초상화 전시실에서는 목탄 스케치를 환영합니다.",
            "초상화 전시실에서는 흑연 연필로만 그림을 그릴 수 있습니다.",
            "초상화를 따라 그릴 때 목탄과 연필 중에서 고를 수 있습니다.",
            "목탄화는 초상화 전시실 밖의 화실에서만 그릴 수 있습니다.",
        ),
    ),
    (
        (
            "Can I follow the village trail in either direction?",
            "Visitors decide which end of the village trail to start from.",
            "Everyone follows the village trail from the mill to the bridge.",
            "The museum's village walk runs both ways between the bridge and the mill.",
            "The village route is one way, starting at the mill.",
        ),
        (
            "마을 탐방로는 어느 방향으로 돌아도 되나요?",
            "마을 탐방로 양쪽 끝 중 어디서 출발할지는 관람객이 정합니다.",
            "마을 탐방로에서는 모두 방앗간에서 다리 쪽으로 이동합니다.",
            "박물관 마을 탐방로는 다리와 방앗간 사이를 양방향으로 다닐 수 있습니다.",
            "마을 탐방로는 방앗간에서 출발하는 일방통행 코스입니다.",
        ),
    ),
    (
        (
            "May visitors wind the model clock themselves?",
            "Guests are invited to turn the winding key on the clock model.",
            "Only the curator may wind the model clock.",
            "Winding the miniature clock is a hands-on activity for visitors.",
            "Visitors may only watch as a staff member winds the small clock.",
        ),
        (
            "관람객이 모형 시계의 태엽을 직접 감아도 되나요?",
            "관람객은 모형 시계의 태엽 열쇠를 직접 돌려 볼 수 있습니다.",
            "모형 시계의 태엽은 학예사만 감을 수 있습니다.",
            "축소 모형 시계의 태엽 감기는 관람객 체험 활동입니다.",
            "작은 시계의 태엽은 직원이 감고 관람객은 지켜보기만 합니다.",
        ),
    ),
    (
        (
            "Can I eat my packed lunch at the museum cafe tables?",
            "The cafe tables are open to visitors eating food from home.",
            "Food at the cafe tables must come from the cafe counter.",
            "The museum allows packed meals at its cafe tables.",
            "The garden is the sole place for lunches brought from home.",
        ),
        (
            "박물관 카페 테이블에서 가져온 도시락을 먹어도 되나요?",
            "집에서 가져온 음식을 드시는 관람객도 카페 테이블을 이용할 수 있습니다.",
            "카페 테이블에서는 카페 매대에서 구입한 음식만 드실 수 있습니다.",
            "박물관은 카페 테이블에서 도시락 식사를 허용합니다.",
            "집에서 싸 온 도시락은 정원에서만 드실 수 있습니다.",
        ),
    ),
    (
        (
            "Does the pottery window get a new display every month?",
            "The pottery window changes on the first day of each month.",
            "The same pottery stays in the window for a full year.",
            "A different set of ceramics fills the window each month.",
            "The pottery window is refreshed just twice a year.",
        ),
        (
            "도자기 진열창의 전시품은 매달 바뀌나요?",
            "도자기 진열창은 매월 첫날에 전시품을 교체합니다.",
            "같은 도자기를 일 년 내내 진열창에 전시합니다.",
            "달마다 새로운 도자기들로 진열창을 채웁니다.",
            "도자기 진열창의 전시품은 일 년에 두 번만 바뀝니다.",
        ),
    ),
    (
        (
            "Can I hear the fishing stories in the local dialect?",
            "The fishing stories have a recording in the village dialect.",
            "All the fishing stories are read in standard speech alone.",
            "Visitors can choose local dialect narration for the fishing tales.",
            "The museum offers its fishing tales only as printed text.",
        ),
        (
            "어촌 이야기를 이 지역 사투리로 들을 수 있나요?",
            "어촌 이야기를 마을 사투리로 녹음한 음원이 있습니다.",
            "어촌 이야기는 모두 표준어로만 낭독합니다.",
            "어촌 이야기 해설을 들을 때 지역 사투리를 선택할 수 있습니다.",
            "박물관은 어촌 이야기를 인쇄물로만 제공합니다.",
        ),
    ),
    (
        (
            "Do the fossil labels say where each fossil was found?",
            "Every fossil label names its discovery site.",
            "Each fossil label lists only the species and age.",
            "The location of each find appears on the label beside the fossil.",
            "Fossil discovery sites appear exclusively in the curator's notebook.",
        ),
        (
            "화석 설명표에 각 화석이 발견된 장소가 적혀 있나요?",
            "화석 설명표에는 모두 해당 화석의 발견지가 적혀 있습니다.",
            "각 화석 설명표에는 종과 연대만 기재합니다.",
            "화석 옆 설명표에서 그 화석이 발견된 위치를 알 수 있습니다.",
            "화석을 발견한 장소는 학예사 수첩에만 기록합니다.",
        ),
    ),
    (
        (
            "Can I pay by card at the souvenir medal machine?",
            "The souvenir medal machine accepts payment cards.",
            "The medal machine runs on coins alone.",
            "Visitors can tap a bank card to buy a souvenir medal at the machine.",
            "The only payment the souvenir medal dispenser takes is cash.",
        ),
        (
            "기념 메달 자판기에서 카드로 결제할 수 있나요?",
            "기념 메달 자판기는 카드 결제를 지원합니다.",
            "메달 자판기는 동전을 넣어야만 작동합니다.",
            "자판기에 은행 카드를 대면 기념 메달을 살 수 있습니다.",
            "기념 메달 판매기에서는 현금으로만 결제할 수 있습니다.",
        ),
    ),
    (
        (
            "Can I leave and come back on the same ticket today?",
            "The same ticket works for repeat visits on the day of entry.",
            "A ticket is used up as soon as its holder leaves the museum.",
            "Visitors returning later today can enter again with their original ticket.",
            "Every return to the museum requires a new ticket, even on the same day.",
        ),
        (
            "오늘 박물관을 나갔다가 같은 표로 다시 들어와도 되나요?",
            "입장 당일에는 같은 표로 여러 번 관람할 수 있습니다.",
            "박물관을 나가는 순간 입장권의 효력이 끝납니다.",
            "오늘 다시 방문하는 관람객은 처음 받은 표로 재입장할 수 있습니다.",
            "같은 날이라도 박물관에 다시 들어올 때마다 새 표가 필요합니다.",
        ),
    ),
    (
        (
            "May I take home the cloth I weave in the workshop?",
            "Participants keep the fabric they make at the workshop loom.",
            "All workshop weaving stays at the museum for its textile display.",
            "Each weaver can bring their finished cloth home after the session.",
            "The museum retains every piece woven during the class.",
        ),
        (
            "직조 체험에서 제가 짠 천을 집에 가져가도 되나요?",
            "참가자는 체험장 베틀에서 만든 천을 각자 가져갑니다.",
            "체험에서 짠 천은 모두 직물 전시용으로 박물관에 남겨 둡니다.",
            "체험이 끝나면 각자 완성한 천을 집으로 가져갈 수 있습니다.",
            "수업 중에 짠 직물은 전부 박물관에서 보관합니다.",
        ),
    ),
    (
        (
            "Does the museum put visitor comments on the lobby screen?",
            "Messages from the visitor book appear on the lobby display.",
            "Only museum staff get to read visitor comments.",
            "The lobby screen shows a selection of notes left by guests.",
            "The screen in the lobby is reserved solely for train timetables.",
        ),
        (
            "박물관 로비 화면에 관람객의 소감을 띄우나요?",
            "방명록에 남긴 글이 로비 전광판에 나옵니다.",
            "관람객 의견은 박물관 직원만 비공개로 검토합니다.",
            "로비 화면에는 관람객이 남긴 소감 중 일부를 골라 보여 줍니다.",
            "로비 전광판에는 열차 시간표만 표시합니다.",
        ),
    ),
    (
        (
            "Does the costume booth print a photo on the spot?",
            "The costume booth produces a paper photo in seconds.",
            "The costume booth delivers pictures solely as digital files.",
            "Visitors receive their print as soon as they pose in costume at the booth.",
            "All costume booth photos are sent away for printing the following week.",
        ),
        (
            "의상 체험 부스에서 찍은 사진을 바로 인화해 주나요?",
            "의상 체험 부스에서는 몇 초 만에 인화 사진이 나옵니다.",
            "의상 체험 부스의 사진은 디지털 파일로만 제공합니다.",
            "부스에서 의상을 입고 사진을 찍으면 곧바로 인화본을 받습니다.",
            "의상 체험 사진은 전부 다음 주에 외부 업체로 보내 인화합니다.",
        ),
    ),
    (
        (
            "Does a live narrator tell the story at the weekend puppet show?",
            "A storyteller narrates each weekend puppet show in person.",
            "The entire narration for the weekend puppet show is prerecorded.",
            "The weekend puppeteers perform alongside a narrator speaking live on stage.",
            "The weekend puppet story is told through silent gestures alone.",
        ),
        (
            "주말 인형극에서는 해설자가 현장에서 직접 이야기를 들려주나요?",
            "주말 인형극마다 이야기꾼이 현장에서 해설을 맡습니다.",
            "주말 인형극의 해설은 전부 미리 녹음한 음성입니다.",
            "주말에는 인형극 배우들과 함께 해설자가 무대에 올라 직접 이야기를 들려줍니다.",
            "주말 인형극은 소리 없이 몸짓으로만 이야기를 전달합니다.",
        ),
    ),
    (
        (
            "Can I pick which song plays at the listening bench?",
            "The listening bench lets visitors select a song from a menu.",
            "The bench plays a fixed sequence of songs chosen solely by staff.",
            "Listeners press a button on the bench to choose the tune they want.",
            "The music bench repeats one preset song all day.",
        ),
        (
            "음악 감상 벤치에서 원하는 노래를 고를 수 있나요?",
            "음악 감상 벤치에서는 관람객이 목록에서 노래를 고를 수 있습니다.",
            "벤치에서는 직원이 정해 놓은 순서대로만 노래가 나옵니다.",
            "듣고 싶은 곡을 고르려면 벤치의 버튼을 누르면 됩니다.",
            "음악 벤치에서는 미리 정해진 한 곡만 종일 반복합니다.",
        ),
    ),
    (
        (
            "Are the letters in the writer's study originals?",
            "The study displays the actual letters the writer received.",
            "Every letter displayed in the study is a reproduction.",
            "The letters on view in the study are the writer's original correspondence.",
            "The study shows copies while the original letters remain in the archive.",
        ),
        (
            "작가의 서재에 전시된 편지는 원본인가요?",
            "서재에는 작가가 실제로 받은 편지 원본을 전시합니다.",
            "서재에 전시된 편지는 전부 복제본입니다.",
            "서재에서 볼 수 있는 편지는 작가가 주고받은 편지의 원본입니다.",
            "편지 원본은 기록관에 보관하고 서재에는 사본을 전시합니다.",
        ),
    ),
    (
        (
            "Can visitors vote for the next featured object?",
            "A public vote by visitors decides which object gets the next spotlight.",
            "The curator alone selects the next featured object.",
            "Guests cast ballots for the next object of the month.",
            "The featured pieces follow a permanent rotation decided solely by the board.",
        ),
        (
            "다음에 집중 소개할 전시품을 관람객이 투표로 뽑을 수 있나요?",
            "다음에 집중 조명할 전시품은 관람객 공개 투표로 정합니다.",
            "다음에 특별히 소개할 전시품은 학예사가 혼자 선정합니다.",
            "관람객은 다음 달의 대표 전시품을 뽑는 투표에 참여합니다.",
            "대표 전시품은 이사회가 단독으로 정한 순서대로만 교체합니다.",
        ),
    ),
)
