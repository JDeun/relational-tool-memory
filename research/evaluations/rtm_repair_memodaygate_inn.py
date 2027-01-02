"""Guest amenities and housekeeping at a fictional holiday inn."""

ROWS = (
    (
        (
            "Can I have breakfast delivered to my room?",
            "The kitchen sends breakfast trays up to guest rooms on request.",
            "The inn serves breakfast exclusively in the dining room.",
            "Guests can choose between room delivery and the breakfast buffet.",
            "Guests must collect their own breakfast trays downstairs.",
        ),
        (
            "아침 식사를 방으로 배달받을 수 있나요?",
            "요청하시면 주방에서 아침 식사를 객실로 보내 드립니다.",
            "조식은 식당에서만 제공합니다.",
            "아침 식사는 객실 배달과 뷔페 중에서 고를 수 있습니다.",
            "아침 식사 쟁반은 투숙객이 직접 아래층에서 가져가야 합니다.",
        ),
    ),
    (
        (
            "Can we get two individual duvets for our double bed?",
            "Couples sharing a double bed may ask for a duvet each.",
            "Each double bed comes with one shared duvet as the sole bedding option.",
            "Housekeeping can swap the double duvet for two singles.",
            "Separate duvets are available only in rooms with twin beds.",
        ),
        (
            "더블 침대에 일인용 이불 두 채를 받을 수 있나요?",
            "더블 침대를 함께 쓰는 두 분이 각자 이불을 한 채씩 요청할 수 있습니다.",
            "더블 침대의 이불은 두 분이 함께 덮는 한 채로만 제공됩니다.",
            "객실 정비팀에서 더블 이불을 일인용 두 채로 바꿔 드립니다.",
            "개별 이불은 싱글 침대 두 개가 있는 트윈룸에만 제공됩니다.",
        ),
    ),
    (
        (
            "Does every courtyard room have a private balcony?",
            "Each room facing the courtyard opens onto its own balcony.",
            "The courtyard rooms share a single balcony.",
            "A private balcony is standard in all courtyard rooms.",
            "Only the upstairs courtyard rooms have balconies.",
        ),
        (
            "안뜰을 바라보는 객실마다 전용 발코니가 있나요?",
            "안뜰 쪽 방은 저마다 별도의 발코니로 이어집니다.",
            "안뜰 쪽 객실들은 발코니 하나를 함께 씁니다.",
            "안뜰 전망 객실에는 모두 전용 발코니가 딸려 있습니다.",
            "안뜰 쪽 객실 중 위층 방에만 발코니가 있습니다.",
        ),
    ),
    (
        (
            "May I choose a soft pillow?",
            "The pillow menu includes soft and firm options.",
            "The inn stocks firm pillows only.",
            "Guests who prefer a soft pillow can order one at reception.",
            "All pillows at the inn have the same medium firmness.",
        ),
        (
            "푹신한 베개를 선택할 수 있나요?",
            "베개 종류는 푹신한 것과 단단한 것이 있습니다.",
            "숙소에는 단단한 베개만 준비돼 있습니다.",
            "푹신한 베개를 원하시면 프런트에 요청하시면 됩니다.",
            "숙소의 베개는 모두 중간 정도의 단단함으로 통일돼 있습니다.",
        ),
    ),
    (
        (
            "Can I wash my own clothes in the inn's laundry room?",
            "Guests can use the laundry room washers themselves.",
            "Staff handle all washing in the laundry room.",
            "The laundry room has two self-service machines for guests.",
            "The laundry room is reserved for staff use.",
        ),
        (
            "숙소 세탁실에서 직접 옷을 빨 수 있나요?",
            "투숙객이 세탁실의 세탁기를 직접 쓸 수 있습니다.",
            "세탁실에서 하는 빨래는 전부 직원이 맡습니다.",
            "세탁실에는 투숙객용 셀프 세탁기 두 대가 있습니다.",
            "세탁실은 직원 전용 공간입니다.",
        ),
    ),
    (
        (
            "Is the fruit basket replenished each day?",
            "Staff top up the fruit basket every morning.",
            "The fruit basket is a one-time welcome gift.",
            "Daily room service includes a fresh supply of fruit for the basket.",
            "The inn refills fruit baskets once a week.",
        ),
        (
            "과일 바구니를 매일 채워 주나요?",
            "매일 아침 직원이 바구니에 과일을 보충합니다.",
            "과일 바구니는 입실 때 한 번 드리는 환영 선물입니다.",
            "매일 객실을 정비하며 바구니에 신선한 과일도 채워 드립니다.",
            "바구니의 과일은 일주일에 한 번 보충합니다.",
        ),
    ),
    (
        (
            "Does hanging a towel on the rail signal that I want it replaced?",
            "A towel on the rail tells the housekeeper to bring a clean one.",
            "Towels left on the rail are kept for another use.",
            "To request an exchange, hang the used towel on the rail.",
            "The housekeeper replaces only towels placed in the wicker hamper.",
        ),
        (
            "수건을 걸이에 걸어 두면 교체를 원한다는 뜻인가요?",
            "걸이에 수건이 있으면 정비 직원이 새 수건을 가져옵니다.",
            "걸이에 둔 수건은 다시 쓰도록 그대로 둡니다.",
            "교체를 원하시면 사용한 수건을 걸이에 걸어 주세요.",
            "정비 직원은 바구니에 담긴 수건만 교체합니다.",
        ),
    ),
    (
        (
            "Are the sheets changed every morning during my stay?",
            "Housekeeping puts fresh sheets on the bed each morning.",
            "Sheets are changed only between stays.",
            "The morning routine includes a daily change of bed linen.",
            "The regular sheet change takes place every third day.",
        ),
        (
            "머무는 동안 아침마다 침대 시트를 갈아 주나요?",
            "객실 정비팀이 매일 아침 깨끗한 시트를 깔아 드립니다.",
            "시트는 투숙객이 바뀔 때만 교체합니다.",
            "매일 아침 정비 항목에 침대 시트 교체가 포함됩니다.",
            "정기적인 시트 교체는 사흘에 한 번 진행합니다.",
        ),
    ),
    (
        (
            "Can I schedule room cleaning for the afternoon?",
            "Guests may select an afternoon cleaning slot.",
            "All room cleaning must finish by noon.",
            "The inn takes cleaning appointments from two to four in the afternoon.",
            "The only available cleaning times are in the morning.",
        ),
        (
            "오후 시간으로 객실 청소를 예약할 수 있나요?",
            "투숙객은 오후 청소 시간대를 선택할 수 있습니다.",
            "모든 객실 청소는 정오까지 끝내야 합니다.",
            "오후 두 시부터 네 시 사이에도 객실 청소 예약을 받습니다.",
            "청소를 예약할 수 있는 시간은 오전뿐입니다.",
        ),
    ),
    (
        (
            "Can I pick the tea blend for my room?",
            "Guests choose their room tea from three house blends.",
            "The inn provides the same fixed tea blend in every room.",
            "Reception lets you select a blend for the tea tray in your room.",
            "The tea on each room tray is set by the chef and cannot be swapped.",
        ),
        (
            "객실에 비치할 차의 종류를 직접 고를 수 있나요?",
            "투숙객이 숙소에서 만든 차 세 종류 중 객실용 차를 고릅니다.",
            "모든 객실에는 정해진 한 종류의 차만 제공합니다.",
            "프런트에서 방의 다과 쟁반에 놓을 차를 선택할 수 있습니다.",
            "객실 쟁반에 놓이는 차는 주방장이 정하며 변경할 수 없습니다.",
        ),
    ),
    (
        (
            "Does room cleaning include washing the used mugs?",
            "The cleaning team washes the mugs as part of each room visit.",
            "Guests are responsible for washing their own mugs.",
            "Housekeepers wash used mugs while tidying the room.",
            "Used mugs stay untouched until guests wash them at the sink.",
        ),
        (
            "객실 청소에 사용한 머그잔을 씻는 일도 포함되나요?",
            "청소팀은 방을 정비할 때마다 머그잔도 씻습니다.",
            "머그잔 설거지는 투숙객의 몫입니다.",
            "정비 직원이 방을 정돈하면서 사용한 머그잔을 씻어 드립니다.",
            "사용한 머그잔은 투숙객이 싱크대에서 직접 씻을 때까지 그대로 둡니다.",
        ),
    ),
    (
        (
            "May I take a board game from the lounge to my room?",
            "Lounge games can be borrowed for play in guest rooms.",
            "Board games must stay in the lounge.",
            "Guests can check out a game at the lounge desk and play upstairs in their room.",
            "The lounge tables are the only place to use the inn's board games.",
        ),
        (
            "라운지에 있는 보드게임을 방으로 가져가도 되나요?",
            "라운지의 게임은 객실에서 즐기도록 빌려 드립니다.",
            "보드게임은 반드시 라운지에 두어야 합니다.",
            "라운지 데스크에서 게임을 대여해 위층 객실에서 즐길 수 있습니다.",
            "숙소의 보드게임은 라운지 테이블에서만 이용할 수 있습니다.",
        ),
    ),
    (
        (
            "Is a bathrobe included in the room rate?",
            "Each guest receives a complimentary bathrobe during their stay.",
            "Every bathrobe carries a separate rental fee.",
            "The nightly rate covers the use of a bathrobe.",
            "Borrowing a robe adds a daily charge to the room bill.",
        ),
        (
            "목욕 가운 이용료가 객실 요금에 포함되나요?",
            "투숙객마다 추가 요금 없이 가운 한 벌을 제공합니다.",
            "목욕 가운에는 별도의 대여료가 붙습니다.",
            "숙박 요금에 목욕 가운 사용료가 포함돼 있습니다.",
            "가운을 빌리면 하루 단위로 이용료가 숙박비에 더해집니다.",
        ),
    ),
    (
        (
            "Can I borrow a picnic blanket for the orchard?",
            "The inn lends picnic blankets to guests visiting the orchard.",
            "The inn's picnic blankets are for use on the front lawn only.",
            "Guests heading to the orchard can collect a loan blanket at the desk.",
            "Guests picnicking in the orchard must supply their own blankets.",
        ),
        (
            "과수원에서 쓸 피크닉 매트를 빌릴 수 있나요?",
            "숙소에서 과수원에 가는 투숙객에게 피크닉 매트를 대여합니다.",
            "숙소의 피크닉 매트는 앞마당 잔디밭에서만 사용할 수 있습니다.",
            "과수원에 가실 분은 데스크에서 대여용 매트를 받아 가시면 됩니다.",
            "과수원에서 피크닉을 즐기려면 매트를 각자 준비해야 합니다.",
        ),
    ),
    (
        (
            "Does the evening service draw the bedroom curtains?",
            "Staff close the bedroom curtains during the evening visit.",
            "The curtains are left open after evening service.",
            "Drawing the curtains is part of the nightly turndown routine.",
            "Only guests adjust the bedroom curtains.",
        ),
        (
            "저녁 정비 때 침실 커튼을 닫아 주나요?",
            "직원이 저녁에 방을 정비하면서 침실 커튼을 닫습니다.",
            "저녁 정비를 마친 뒤에도 커튼은 열린 채로 둡니다.",
            "매일 밤 잠자리를 준비하며 커튼도 닫아 드립니다.",
            "침실 커튼은 투숙객만 조절합니다.",
        ),
    ),
    (
        (
            "Can I keep the cloth laundry bag when I check out?",
            "The cloth laundry bag is a souvenir for guests to keep.",
            "The fabric laundry bag must be returned at checkout.",
            "Guests are welcome to pack the room's cloth laundry bag in their suitcase.",
            "Housekeeping collects every cloth laundry bag before departure.",
        ),
        (
            "퇴실할 때 천으로 된 세탁 주머니를 가져가도 되나요?",
            "천 세탁 주머니는 투숙객에게 드리는 기념품입니다.",
            "천으로 만든 세탁 주머니는 퇴실할 때 반납해야 합니다.",
            "객실에 비치한 천 세탁 주머니는 여행 가방에 넣어 가셔도 됩니다.",
            "객실 정비팀이 퇴실 전에 천 세탁 주머니를 모두 수거합니다.",
        ),
    ),
)
