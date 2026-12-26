"""Visitor permissions at a fictional botanical garden."""

ROWS = (
    (
        (
            "May I take a fallen leaf home from the maple grove?",
            "Visitors may keep leaves they find on the ground among the maples.",
            "Fallen maple leaves must stay in the grove.",
            "The garden lets guests take home a maple leaf that has fallen naturally.",
            "Even leaves that have dropped from the maples belong on the forest floor.",
        ),
        (
            "단풍나무 숲에 떨어진 잎을 집에 가져가도 되나요?",
            "관람객은 단풍나무 아래 땅에 떨어진 잎을 주워 간직해도 됩니다.",
            "떨어진 단풍잎은 숲에 그대로 두어야 합니다.",
            "식물원에서는 저절로 떨어진 단풍잎을 집으로 가져가도 됩니다.",
            "단풍나무에서 이미 떨어진 잎도 숲 바닥에 남겨 두어야 합니다.",
        ),
    ),
    (
        (
            "Can I rub the mint leaves in the scent garden with my fingers?",
            "Visitors are invited to rub the mint leaves to release their scent.",
            "The mint bed is for smelling without touching the plants.",
            "The scent garden lets guests gently rub a mint leaf between their fingers.",
            "Only garden staff may handle the mint leaves.",
        ),
        (
            "향기 정원에서 손가락으로 민트 잎을 문질러 봐도 되나요?",
            "관람객은 민트 잎을 문질러 향을 맡아 볼 수 있습니다.",
            "민트 화단에서는 식물에 손을 대지 않고 향만 맡아야 합니다.",
            "향기 정원에서는 민트 잎을 손가락 사이에 넣고 살살 문질러도 됩니다.",
            "민트 잎에 손을 댈 수 있는 사람은 식물원 직원뿐입니다.",
        ),
    ),
    (
        (
            "May I take a borrowed magnifier out to the moss beds?",
            "The lending desk allows its magnifiers in the outdoor moss beds.",
            "Borrowed magnifiers must remain inside the discovery room.",
            "Guests can carry a loan magnifier into the moss garden.",
            "Visitors must return all borrowed magnifiers before going outside to see the moss.",
        ),
        (
            "빌린 돋보기를 야외 이끼 화단에 가져가도 되나요?",
            "대여소에서 빌린 돋보기는 야외 이끼 화단에서도 쓸 수 있습니다.",
            "대여용 돋보기는 실내 체험실에 두고 나가야 합니다.",
            "관람객은 대여한 돋보기를 들고 이끼 정원에 들어가도 됩니다.",
            "야외로 이끼를 보러 나가기 전에 빌린 돋보기를 모두 반납해야 합니다.",
        ),
    ),
    (
        (
            "Can I paint with watercolors on the lily pond terrace?",
            "The terrace beside the lily pond welcomes watercolor painters.",
            "Drawing on the lily pond terrace is limited to dry media.",
            "Visitors may set out their watercolors and paint on the pond terrace.",
            "Painters must leave the lily pond terrace to use watercolors in the art room.",
        ),
        (
            "수련 연못 테라스에서 수채화를 그려도 되나요?",
            "수련 연못 옆 테라스에서는 수채화를 그리는 분들을 환영합니다.",
            "수련 연못 테라스에서는 물을 쓰지 않는 재료로만 그림을 그릴 수 있습니다.",
            "관람객은 연못 테라스에서 수채 물감을 펼쳐 놓고 그림을 그려도 됩니다.",
            "수채 물감을 쓰려면 수련 연못 테라스를 떠나 미술실로 가야 합니다.",
        ),
    ),
    (
        (
            "May I open the specimen drawers in the public herbarium?",
            "Guests can pull out the specimen drawers themselves.",
            "Visitors must ask an attendant to open each drawer for them.",
            "The herbarium invites visitors to open the drawers and explore the specimens.",
            "Staff alone may open the drawers holding the plant specimens.",
        ),
        (
            "공개 식물표본실에서 제가 직접 표본 서랍을 열어도 되나요?",
            "관람객은 표본 서랍을 손수 열어 볼 수 있습니다.",
            "관람객은 서랍을 열 때마다 안내 직원에게 부탁해야 합니다.",
            "표본실에서는 관람객이 직접 서랍을 열고 표본을 살펴보도록 권합니다.",
            "식물 표본이 든 서랍은 직원만 열 수 있습니다.",
        ),
    ),
    (
        (
            "Can readers borrow the garden library's field guides overnight?",
            "Readers may keep a field guide until the following morning.",
            "Field guides are due back before the library closes on the day of checkout.",
            "The garden library offers overnight loans of its field guides.",
            "All field guides are for use in the reading room during opening hours only.",
        ),
        (
            "식물원 도서실에서 식물 도감을 하룻밤 빌려도 되나요?",
            "도감을 빌린 독자는 다음 날 아침까지 가지고 있어도 됩니다.",
            "도감은 빌린 날 도서실이 문을 닫기 전에 반납해야 합니다.",
            "식물원 도서실은 식물 도감의 1박 대출을 허용합니다.",
            "모든 식물 도감은 개관 시간에 열람실 안에서만 볼 수 있습니다.",
        ),
    ),
    (
        (
            "May I board the garden shuttle at the bamboo grove?",
            "The shuttle picks up passengers at the bamboo grove.",
            "The bamboo grove stop is for passengers getting off only.",
            "Visitors can start their shuttle ride at the bamboo grove stop.",
            "The main gate is the sole boarding point for shuttle passengers.",
        ),
        (
            "대나무 숲 정류장에서 식물원 순환차에 타도 되나요?",
            "순환차는 대나무 숲에서 승객을 태웁니다.",
            "대나무 숲 정류장은 하차 전용입니다.",
            "관람객은 대나무 숲 정류장에서 순환차에 올라 관람을 시작할 수 있습니다.",
            "순환차 승차는 정문에서만 가능합니다.",
        ),
    ),
    (
        (
            "May I trace leaf veins on paper at the light table?",
            "Visitors may lay paper over the backlit leaves and trace the veins.",
            "The light table is for viewing leaves only.",
            "Guests are welcome to use the light table to trace the veins onto paper.",
            "All tracing must be done at the practice desk away from the light table.",
        ),
        (
            "라이트 테이블에서 종이에 잎맥을 따라 그려도 되나요?",
            "관람객은 아래에서 빛을 비춘 잎에 종이를 얹고 잎맥을 따라 그릴 수 있습니다.",
            "라이트 테이블은 잎을 관찰하는 용도로만 쓸 수 있습니다.",
            "관람객은 라이트 테이블을 이용해 잎맥을 종이에 그대로 옮겨 그려도 됩니다.",
            "따라 그리기 활동은 라이트 테이블과 떨어진 실습 책상에서만 해야 합니다.",
        ),
    ),
    (
        (
            "Can visitors suggest names for the garden's new rose variety?",
            "The garden welcomes name ideas from visitors for its new rose.",
            "Only the breeders may propose names for the new rose variety.",
            "Guests can drop a suggested rose name into the box at the gate.",
            "Nominations for the new rose's name are restricted to staff.",
        ),
        (
            "관람객도 식물원의 새 장미 품종에 붙일 이름을 제안해도 되나요?",
            "식물원은 관람객에게서 새 장미의 이름을 공모합니다.",
            "새 장미 품종의 이름은 육종가만 제안할 수 있습니다.",
            "관람객은 정문에 있는 상자에 장미 이름을 적어 넣을 수 있습니다.",
            "새 장미의 이름을 추천하는 일은 직원에게만 허용됩니다.",
        ),
    ),
    (
        (
            "May I add my own bloom date to the cherry blossom chart?",
            "Visitors can enter the date they saw the first cherry blossom on the chart.",
            "The cherry blossom chart is a read-only display for guests.",
            "The garden invites guests to mark their own flowering dates on the cherry chart.",
            "The garden's botanists make all entries on the cherry blossom chart.",
        ),
        (
            "벚꽃 개화 기록표에 제가 관찰한 개화일을 직접 적어도 되나요?",
            "관람객은 첫 벚꽃을 본 날짜를 기록표에 직접 써넣을 수 있습니다.",
            "관람객에게는 벚꽃 개화 기록표의 열람만 허용됩니다.",
            "식물원은 관람객이 직접 관찰한 개화일을 벚꽃 기록표에 표시하도록 권합니다.",
            "벚꽃 개화 기록표의 모든 기록은 식물원 소속 식물학자들이 작성합니다.",
        ),
    ),
    (
        (
            "May I vote for two trees in the autumn color contest?",
            "Each visitor can pick two trees on the autumn ballot.",
            "The contest accepts a single tree selection per visitor.",
            "The autumn color contest allows up to two votes for different trees.",
            "A ballot listing a second tree is discarded.",
        ),
        (
            "가을 단풍 대회에서 나무 두 그루에 투표해도 되나요?",
            "관람객 한 명이 가을 투표용지에 나무 두 그루를 고를 수 있습니다.",
            "대회에서는 관람객 한 명당 나무 한 그루만 선택할 수 있습니다.",
            "가을 단풍 대회에서는 서로 다른 나무에 최대 두 표를 행사할 수 있습니다.",
            "두 번째 나무까지 적힌 투표용지는 무효로 처리합니다.",
        ),
    ),
    (
        (
            "Can I choose the flowers for my pressed-flower bookmark?",
            "Participants select their own blossoms from the bookmark workshop trays.",
            "The instructor assigns a fixed set of blossoms to each participant.",
            "Bookmark makers are free to pick which pressed flowers to use.",
            "Everyone must follow the bookmark pattern using the exact flowers supplied.",
        ),
        (
            "압화 책갈피에 넣을 꽃을 제가 골라도 되나요?",
            "참가자는 책갈피 공방의 쟁반에서 쓸 꽃을 직접 고릅니다.",
            "강사가 참가자마다 사용할 꽃을 정해서 배정합니다.",
            "책갈피를 만드는 사람은 어떤 압화를 쓸지 자유롭게 선택할 수 있습니다.",
            "모두가 지정된 꽃을 그대로 써서 책갈피 도안을 따라야 합니다.",
        ),
    ),
    (
        (
            "May I tie a ribbon from home to the wishing tree?",
            "Guests may bring their own ribbons to hang on the wishing tree.",
            "Every ribbon tied to the wishing tree must come from the garden kiosk.",
            "The garden welcomes ribbons from home on the wishing tree.",
            "The wishing tree is reserved for ribbons issued by the garden.",
        ),
        (
            "집에서 가져온 리본을 소원 나무에 묶어도 되나요?",
            "관람객은 각자 준비한 리본을 가져와 소원 나무에 달 수 있습니다.",
            "소원 나무에 묶을 리본은 반드시 식물원 매점에서 받아야 합니다.",
            "소원 나무에는 집에서 가져온 리본도 달 수 있습니다.",
            "소원 나무에는 식물원에서 나눠 준 리본만 달 수 있습니다.",
        ),
    ),
    (
        (
            "Can I bring my own fruit to the orchard tasting session?",
            "Guests may bring fruit from home to the orchard tasting.",
            "All fruit at the tasting must come from the garden's orchard.",
            "The orchard welcomes fruit brought along by tasting participants.",
            "Only fruit supplied by the tasting team is allowed at the session.",
        ),
        (
            "과수원 시식회에 제가 준비한 과일을 가져가도 되나요?",
            "참가자는 과수원 시식회에 집에서 과일을 가져올 수 있습니다.",
            "시식회에 쓰는 과일은 전부 식물원 과수원에서 난 것이어야 합니다.",
            "과수원에서는 시식 참가자가 가져온 과일도 환영합니다.",
            "시식회에는 진행팀이 제공하는 과일만 반입할 수 있습니다.",
        ),
    ),
    (
        (
            "May I use a garden gift voucher to buy a bonsai tree?",
            "The bonsai shop accepts garden gift vouchers for its trees.",
            "Garden gift vouchers are valid for admission tickets alone.",
            "Visitors may pay for a bonsai tree with a voucher issued by the garden.",
            "Bonsai trees are excluded from the garden voucher program.",
        ),
        (
            "식물원 상품권으로 분재를 구입해도 되나요?",
            "분재 매장에서는 분재 대금으로 식물원 상품권을 받습니다.",
            "식물원 상품권은 입장권을 살 때만 쓸 수 있습니다.",
            "관람객은 식물원에서 발행한 상품권으로 분재 값을 치를 수 있습니다.",
            "분재는 식물원 상품권 사용 대상에서 제외됩니다.",
        ),
    ),
    (
        (
            "May a visitor join the nursery team in repotting seedlings?",
            "Visitors can help nursery staff move seedlings into larger pots.",
            "Guests may observe the repotting demonstration from the viewing area only.",
            "The nursery invites guests to repot seedlings alongside the team.",
            "Repotting seedlings is reserved for nursery employees.",
        ),
        (
            "관람객도 묘포장 직원과 함께 묘목 분갈이를 해도 되나요?",
            "관람객은 묘포장 직원이 묘목을 더 큰 화분으로 옮기는 일을 도울 수 있습니다.",
            "관람객은 관람 구역에서 분갈이 시범을 지켜보는 것만 허용됩니다.",
            "묘포장에서는 관람객이 직원과 함께 묘목을 분갈이하도록 초대합니다.",
            "묘목 분갈이는 묘포장 직원에게만 맡깁니다.",
        ),
    ),
)
