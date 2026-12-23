"""Class projects and studio privileges at a fictional pottery workshop."""

ROWS = (
    (
        (
            "Can I choose a specific wheel number when I book a class?",
            "The booking form lets students select any available wheel by number.",
            "The instructor assigns wheel numbers on arrival, regardless of booking preferences.",
            "Students can reserve a particular wheel when they sign up.",
            "Wheel numbers are drawn from a bag at the start of class.",
        ),
        (
            "수업을 예약할 때 사용할 물레 번호를 직접 고를 수 있나요?",
            "예약 양식에서 비어 있는 물레의 번호를 선택할 수 있습니다.",
            "예약 때 적은 희망 번호와 관계없이 도착하면 강사가 물레 번호를 배정합니다.",
            "수강 신청과 동시에 원하는 물레를 지정해 예약할 수 있습니다.",
            "수업이 시작되면 주머니에서 물레 번호를 뽑습니다.",
        ),
    ),
    (
        (
            "May I sign up for just one session of the handbuilding course?",
            "Each handbuilding session is open to students booking a single visit.",
            "Students must enroll for the entire handbuilding course.",
            "The studio offers a one-session pass for the handbuilding course.",
            "The handbuilding course is available only as a four-session package.",
        ),
        (
            "손으로 빚는 도예 과정에서 한 회만 수강해도 되나요?",
            "손으로 빚는 도예 수업은 한 회씩 따로 신청할 수 있습니다.",
            "손으로 빚는 도예 과정은 전 회차를 함께 신청해야 합니다.",
            "공방에서 손으로 빚는 도예 과정의 1회 수강권을 판매합니다.",
            "손으로 빚는 도예 수업은 네 차시를 묶은 과정으로만 운영합니다.",
        ),
    ),
    (
        (
            "Can I use my own sketch for the teapot project?",
            "Students may base their teapot on a drawing they made at home.",
            "Every teapot must follow one of the instructor's drawings.",
            "The studio welcomes original student sketches for the teapot project.",
            "The class copies a single teapot design supplied by the studio.",
        ),
        (
            "주전자를 만들 때 제가 그린 밑그림을 써도 되나요?",
            "집에서 직접 그려 온 그림을 바탕으로 주전자를 만들어도 됩니다.",
            "주전자는 반드시 강사가 그린 도안 중 하나를 따라 만들어야 합니다.",
            "공방은 주전자 수업에 수강생이 직접 그린 도안도 환영합니다.",
            "이 수업에서는 모두 공방에서 나눠 준 한 가지 주전자 도안을 그대로 따릅니다.",
        ),
    ),
    (
        (
            "May I divide my portion of clay between two small dishes?",
            "Students can split their clay to make a pair of small dishes.",
            "Each student must use the full portion for a single dish.",
            "The class allows two small dishes in place of one large dish.",
            "The studio limits each student to one dish, whatever its size.",
        ),
        (
            "제 몫의 흙을 나눠서 작은 접시 두 개를 만들어도 되나요?",
            "배정받은 흙을 나눠 작은 접시 한 쌍을 빚을 수 있습니다.",
            "각자 받은 흙을 전부 써서 접시 하나를 만들어야 합니다.",
            "이 수업에서는 큰 접시 하나 대신 작은 접시 두 개를 만들어도 됩니다.",
            "공방에서는 크기에 관계없이 한 사람당 접시 하나만 만들 수 있습니다.",
        ),
    ),
    (
        (
            "Can I combine red and white clay in the same bowl?",
            "The studio encourages marbled bowls made with both red and white clay.",
            "Each bowl must be made entirely of one color of clay.",
            "Students can layer white clay and red clay in a single bowl.",
            "Red and white clay must go into separate bowls.",
        ),
        (
            "그릇 하나에 붉은 흙과 흰 흙을 함께 써도 되나요?",
            "공방은 붉은 흙과 흰 흙을 함께 써서 마블 무늬 그릇을 만드는 것을 권합니다.",
            "그릇 하나에는 처음부터 끝까지 한 가지 색의 흙만 써야 합니다.",
            "그릇 한 점에 흰 흙과 붉은 흙을 겹겹이 쌓아도 됩니다.",
            "붉은 흙과 흰 흙은 각각 다른 그릇을 만드는 데 써야 합니다.",
        ),
    ),
    (
        (
            "May I bring my own pattern stamp to use on the clay?",
            "Participants can decorate the clay with stamps brought from home.",
            "Every stamp used on the clay must come from the studio collection.",
            "Personal pattern stamps are welcome at the decorating table.",
            "The workshop reserves stamping for tools issued by the instructor.",
        ),
        (
            "제가 가져온 무늬 도장으로 흙에 무늬를 찍어도 되나요?",
            "집에서 가져온 도장으로 흙을 장식할 수 있습니다.",
            "흙에 찍는 도장은 반드시 공방에서 보유한 것 중에서 골라야 합니다.",
            "장식 작업대에서는 개인 무늬 도장도 사용할 수 있습니다.",
            "공방에서 무늬를 찍을 때는 강사가 나눠 준 도장만 사용합니다.",
        ),
    ),
    (
        (
            "Can I carve my initials into the underside of my plate?",
            "The underside of the plate is available for students to engrave their initials.",
            "The bottom of each plate must remain completely blank.",
            "Students may cut the first letters of their names into the base of the plate.",
            "The studio code is the only mark allowed under a plate.",
        ),
        (
            "접시 밑면에 제 이름의 이니셜을 새겨도 되나요?",
            "수강생은 접시 밑면에 자신의 이니셜을 새길 수 있습니다.",
            "접시 바닥은 아무 표시도 없는 상태로 남겨 두어야 합니다.",
            "접시 아래쪽에 자기 이름의 첫 글자를 파 넣어도 됩니다.",
            "접시 밑에 허용되는 표시는 공방 코드뿐입니다.",
        ),
    ),
    (
        (
            "Can I use a real leaf to make an impression on my tile?",
            "Students can press a fresh leaf directly into the clay tile.",
            "All leaf patterns on tiles must be drawn by hand.",
            "The studio supplies real leaves for students to imprint on their tiles.",
            "The tile class allows leaf impressions made with rubber molds alone.",
        ),
        (
            "실제 나뭇잎을 눌러 타일에 자국을 내도 되나요?",
            "싱싱한 나뭇잎을 흙 타일에 직접 눌러 찍을 수 있습니다.",
            "타일의 나뭇잎 무늬는 모두 손으로 그려야 합니다.",
            "공방에서 타일에 찍어 볼 수 있도록 진짜 나뭇잎을 나눠 줍니다.",
            "타일 수업에서 나뭇잎 무늬를 찍을 때는 고무 틀만 허용합니다.",
        ),
    ),
    (
        (
            "May I glaze the handle a different color from the mug?",
            "The handle and the body of the mug can have contrasting glazes.",
            "The handle must match the glaze color on the body of the mug.",
            "Students may choose a separate glaze color for the mug handle.",
            "One uniform glaze color must cover the whole mug, including its handle.",
        ),
        (
            "머그잔 손잡이에 몸통과 다른 색의 유약을 발라도 되나요?",
            "손잡이와 잔의 몸통에 서로 대비되는 색의 유약을 쓸 수 있습니다.",
            "손잡이에는 머그잔 몸통에 바른 유약과 같은 색을 써야 합니다.",
            "수강생이 머그잔 손잡이용 유약 색을 몸통과 다르게 골라도 됩니다.",
            "손잡이를 포함해서 머그잔 전체에 한 가지 색의 유약을 고르게 발라야 합니다.",
        ),
    ),
    (
        (
            "Can I try the glaze on a tile myself before applying it to my vase?",
            "Students can prepare a small glaze sample tile before working on the vase.",
            "The instructor makes all test tiles and students use the finished samples.",
            "The vase workshop gives each student a spare tile to try out a glaze first.",
            "Students must apply their chosen glaze directly to the vase without making a sample.",
        ),
        (
            "꽃병에 바르기 전에 제가 직접 타일에 유약을 시험해 봐도 되나요?",
            "꽃병 작업에 앞서 작은 유약 견본 타일을 직접 만들 수 있습니다.",
            "시험용 타일은 전부 강사가 만들고 수강생은 완성된 견본을 씁니다.",
            "꽃병 수업에서는 각자 유약을 먼저 시험해 보도록 여분의 타일을 나눠 줍니다.",
            "수강생은 견본을 만들지 않고 선택한 유약을 꽃병에 바로 발라야 합니다.",
        ),
    ),
    (
        (
            "May I add feet to the serving tray I make in class?",
            "Students can attach small clay feet to the base of their serving trays.",
            "Every serving tray must rest flat on its entire base.",
            "Raised trays with feet are among the approved class designs.",
            "The class makes flat trays and leaves off all feet and supports.",
        ),
        (
            "수업에서 만드는 쟁반에 다리를 붙여도 되나요?",
            "쟁반 바닥에 작은 흙 다리를 붙일 수 있습니다.",
            "모든 쟁반은 밑면 전체가 평평하게 바닥에 닿아야 합니다.",
            "다리를 달아 높인 쟁반도 수업에서 허용하는 디자인에 포함됩니다.",
            "이 수업에서는 다리나 받침을 일절 달지 않은 납작한 쟁반을 만듭니다.",
        ),
    ),
    (
        (
            "Can I paint a plain cup I bought elsewhere in the decorating class?",
            "The decorating class accepts blank cups bought outside the studio.",
            "The painting tables are reserved for cups purchased at the workshop.",
            "You may bring an undecorated cup from another shop to paint in class.",
            "Students must paint a cup from the studio's own stock.",
        ),
        (
            "장식 수업에서 다른 곳에서 산 무늬 없는 컵에 그림을 그려도 되나요?",
            "장식 수업에는 공방 밖에서 구입한 민무늬 컵도 가져와 쓸 수 있습니다.",
            "그림 작업대에서는 이 공방에서 산 컵에만 그림을 그릴 수 있습니다.",
            "다른 가게에서 산 무지 컵을 가져와 수업 중에 그림을 그려도 됩니다.",
            "수강생은 반드시 공방에 비치된 컵을 골라 그림을 그려야 합니다.",
        ),
    ),
    (
        (
            "May I leave an unfinished sculpture here until my next lesson?",
            "The studio stores works in progress between sculpture lessons.",
            "Students must take unfinished sculptures away at the end of each lesson.",
            "A shelf is set aside for sculptures that students will finish at their next class.",
            "Only completed sculptures may stay in the studio after class.",
        ),
        (
            "다음 수업까지 만들다 만 조각 작품을 공방에 두어도 되나요?",
            "공방에서는 조각 수업과 다음 수업 사이에 작업 중인 작품을 보관해 줍니다.",
            "수업이 끝날 때마다 미완성 조각 작품은 각자 가져가야 합니다.",
            "다음 시간에 마무리할 조각 작품을 두는 전용 선반이 있습니다.",
            "수업이 끝나면 완성된 조각 작품만 공방에 남겨 둘 수 있습니다.",
        ),
    ),
    (
        (
            "Can I exhibit my work anonymously at the student show?",
            "Students can display a piece under a number instead of their name.",
            "Every exhibit label must show the maker's full name.",
            "The student show accepts anonymous entries.",
            "The gallery prints the artist's name beside every piece as a condition of display.",
        ),
        (
            "수강생 전시회에 익명으로 작품을 내도 되나요?",
            "이름 대신 번호만 붙여 작품을 전시할 수 있습니다.",
            "모든 전시 작품의 설명표에는 만든 사람의 성명을 반드시 적어야 합니다.",
            "수강생 전시회에서는 익명 출품을 받습니다.",
            "전시실에서는 작품마다 작가 이름을 옆에 표기하는 조건으로만 출품을 받습니다.",
        ),
    ),
    (
        (
            "May I take my unused clay home after class?",
            "The clay left from a student's portion is theirs to take home.",
            "All leftover clay goes back into the studio's reclaim bin.",
            "Students can pack up any clay they have left and bring it home.",
            "The instructor collects all unused clay before students leave.",
        ),
        (
            "수업 후에 쓰고 남은 흙을 집에 가져가도 되나요?",
            "수강생은 자기 몫에서 남은 흙을 집으로 가져갈 수 있습니다.",
            "남은 흙은 전부 공방의 재생용 흙통에 반납합니다.",
            "각자 쓰고 남은 흙을 포장해서 집에 가져가셔도 됩니다.",
            "수강생들이 떠나기 전에 강사가 사용하지 않은 흙을 모두 회수합니다.",
        ),
    ),
    (
        (
            "Can two students make a single planter together?",
            "A pair of students can share the work on one planter.",
            "Each student must make a separate planter independently.",
            "The studio welcomes joint planter projects by two classmates.",
            "Every planter in this class must be the work of one student alone.",
        ),
        (
            "수강생 두 명이 화분 하나를 함께 만들어도 되나요?",
            "두 사람이 화분 한 점을 만드는 일을 나눠 맡을 수 있습니다.",
            "수강생은 저마다 별도의 화분을 혼자 만들어야 합니다.",
            "공방은 같은 반 두 명이 공동으로 화분을 만드는 것도 환영합니다.",
            "이 수업의 화분은 한 점마다 수강생 한 사람만의 작품이어야 합니다.",
        ),
    ),
)
