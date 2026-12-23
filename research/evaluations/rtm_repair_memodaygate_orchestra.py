"""Membership and rehearsal practices at a fictional community orchestra."""

ROWS = (
    (
        (
            "May I choose my own audition solo?",
            "Applicants pick a solo that shows their strengths.",
            "Everyone plays the same solo assigned by the panel.",
            "The choice of audition solo is up to the player.",
            "The conductor specifies the exact solo each candidate must play.",
        ),
        (
            "오디션 독주곡은 제가 직접 골라도 되나요?",
            "지원자는 자기 장점을 보여 줄 독주곡을 직접 고릅니다.",
            "모두 심사위원단이 지정한 같은 독주곡을 연주합니다.",
            "오디션 독주곡 선택은 연주자에게 맡깁니다.",
            "지원자마다 연주할 독주곡을 지휘자가 지정합니다.",
        ),
    ),
    (
        (
            "Does the audition include sight-reading?",
            "The panel hands out an unfamiliar passage to play on the spot.",
            "The audition consists entirely of music prepared at home.",
            "A sight-reading exercise closes the audition.",
            "Candidates rehearse every audition passage in advance.",
        ),
        (
            "오디션에 초견 연주가 포함되나요?",
            "심사위원이 처음 보는 악보를 주면 그 자리에서 연주합니다.",
            "오디션에서는 집에서 준비한 곡만 연주합니다.",
            "오디션의 마지막 순서는 초견 연주입니다.",
            "지원자는 오디션에서 연주할 모든 대목을 미리 연습합니다.",
        ),
    ),
    (
        (
            "Can I list two instruments on one application?",
            "Each form has space for a primary and a secondary instrument.",
            "Players submit a separate application for each instrument.",
            "Applicants may enter both instruments on the same form.",
            "Each application covers a single instrument only.",
        ),
        (
            "지원서 한 장에 악기를 두 개 적어도 되나요?",
            "지원서마다 주 악기와 부 악기를 적는 칸이 있습니다.",
            "연주자는 악기마다 별도의 지원서를 냅니다.",
            "지원자는 두 악기를 같은 지원서에 기재할 수 있습니다.",
            "지원서 한 장에는 한 가지 악기만 기재합니다.",
        ),
    ),
    (
        (
            "Can new members join halfway through a concert season?",
            "The orchestra admits players throughout the season.",
            "New players enter only at the start of a season.",
            "Membership opens again at the midpoint of each season.",
            "Anyone applying midseason must wait until the next season to join.",
        ),
        (
            "공연 시즌 중간에도 새 단원으로 가입할 수 있나요?",
            "오케스트라는 시즌 내내 새 연주자를 받습니다.",
            "새 단원은 시즌이 시작될 때만 들어올 수 있습니다.",
            "시즌이 절반쯤 지나면 단원 모집을 다시 엽니다.",
            "시즌 도중에 지원한 사람은 다음 시즌까지 기다려야 가입할 수 있습니다.",
        ),
    ),
    (
        (
            "Do returning members keep their seats automatically after a season away?",
            "A member's seat stays reserved through a one-season leave.",
            "After a season away, players must compete for a seat again.",
            "Players returning from a season off reclaim their seats by right.",
            "A full season of leave ends the player's claim to the seat.",
        ),
        (
            "한 시즌 쉬고 복귀하면 기존 단원 자리가 자동으로 보장되나요?",
            "한 시즌 동안 휴단해도 본인 자리는 예약된 상태로 남습니다.",
            "한 시즌을 쉬면 다시 경쟁을 거쳐 자리를 얻어야 합니다.",
            "한 시즌 휴단 후 돌아온 단원은 당연히 원래 자리로 복귀합니다.",
            "한 시즌 내내 쉬면 기존 자리에 대한 권리가 사라집니다.",
        ),
    ),
    (
        (
            "Can substitute players vote in the orchestra election?",
            "Substitutes have the same voting rights as regular members.",
            "Voting is reserved for permanent members.",
            "The voting roll includes substitute musicians.",
            "Substitutes may attend the election as observers only.",
        ),
        (
            "대체 연주자도 오케스트라 임원 선거에서 투표할 수 있나요?",
            "대체 연주자도 정단원과 같은 투표권을 가집니다.",
            "투표권은 정단원에게만 주어집니다.",
            "선거인 명부에 대체 연주자도 포함됩니다.",
            "대체 연주자는 선거에 참관인으로만 참석할 수 있습니다.",
        ),
    ),
    (
        (
            "May I pay my annual dues in monthly installments?",
            "Members can spread their dues over twelve monthly payments.",
            "The full year's dues are payable in one lump sum.",
            "The orchestra offers a monthly payment plan for annual dues.",
            "The only installment option is a pair of payments six months apart.",
        ),
        (
            "연회비를 매달 나눠 내도 되나요?",
            "단원은 회비를 열두 달에 걸쳐 매월 나눠 낼 수 있습니다.",
            "일 년 치 회비를 한 번에 전액 납부해야 합니다.",
            "오케스트라에서 연회비 월납 제도를 운영합니다.",
            "분납은 반년 간격으로 두 번 내는 방식만 가능합니다.",
        ),
    ),
    (
        (
            "Does each new player get a personal mentor?",
            "The orchestra pairs every newcomer with an experienced member.",
            "New players receive group guidance only.",
            "Each recruit has a designated mentor for the first season.",
            "Individual mentoring is available to section leaders alone.",
        ),
        (
            "새 단원마다 개인 멘토가 배정되나요?",
            "오케스트라는 신입 단원 모두에게 선배 단원을 한 명씩 연결해 줍니다.",
            "신입 단원은 단체 지도만 받습니다.",
            "새 단원은 첫 시즌 동안 각자 지정된 멘토가 있습니다.",
            "개인 멘토링은 각 파트의 수석 연주자만 받습니다.",
        ),
    ),
    (
        (
            "Do violinists rotate between first and second violin during the season?",
            "Violinists switch between the two sections after each concert.",
            "Violinists stay in their assigned section all season.",
            "The two violin sections exchange players at midseason.",
            "A violinist's section assignment is fixed until the season ends.",
        ),
        (
            "시즌 중에 바이올린 단원들이 제1바이올린과 제2바이올린을 번갈아 맡나요?",
            "바이올린 단원들은 공연이 끝날 때마다 두 파트를 서로 바꿉니다.",
            "바이올린 단원들은 시즌 내내 배정된 파트를 지킵니다.",
            "시즌 중반에 두 바이올린 파트가 연주자를 서로 교환합니다.",
            "바이올린 단원의 소속 파트는 시즌이 끝날 때까지 고정됩니다.",
        ),
    ),
    (
        (
            "Does the oboe give the tuning note at rehearsal?",
            "The orchestra tunes to an A played by the oboist.",
            "The concertmaster alone supplies the tuning pitch on the violin.",
            "The oboe sounds the reference pitch before the first piece.",
            "A digital tone generator is the sole source of the tuning note.",
        ),
        (
            "합주 때 오보에가 조율 기준음을 내나요?",
            "오보에 연주자가 내는 라 음에 맞춰 악기를 조율합니다.",
            "악장만 바이올린으로 조율 기준음을 냅니다.",
            "첫 곡에 앞서 오보에가 기준음을 울립니다.",
            "조율 기준음은 전자 발음기에서만 나옵니다.",
        ),
    ),
    (
        (
            "Do string players share a music stand in pairs?",
            "Two string players read from each stand.",
            "Each string player uses a separate stand.",
            "The string section sets up one music stand per pair of players.",
            "Every string player has a stand to themselves.",
        ),
        (
            "현악 단원들은 두 명씩 보면대를 함께 쓰나요?",
            "현악 단원 두 명이 보면대 하나를 함께 봅니다.",
            "현악 단원들은 각자 별도의 보면대를 사용합니다.",
            "현악 파트는 두 사람당 보면대 하나를 설치합니다.",
            "모든 현악 단원에게 개인용 보면대가 하나씩 배정됩니다.",
        ),
    ),
    (
        (
            "Can I use a tablet to read music during rehearsals?",
            "Players may follow their parts on a tablet.",
            "Players must put tablets away and read printed music during rehearsals.",
            "Tablet scores are welcome alongside paper copies.",
            "The orchestra permits only paper scores at rehearsal.",
        ),
        (
            "연습 중 태블릿으로 악보를 봐도 되나요?",
            "연주자는 태블릿으로 자기 파트 악보를 볼 수 있습니다.",
            "연습 중에는 태블릿을 치우고 인쇄 악보를 봐야 합니다.",
            "종이 악보와 함께 태블릿 악보도 환영합니다.",
            "오케스트라는 연습할 때 종이 악보만 허용합니다.",
        ),
    ),
    (
        (
            "Does the string section agree on bowings before the first full rehearsal?",
            "The strings settle the bow directions before the orchestra first meets.",
            "The strings choose their bowings during the first full rehearsal.",
            "The string players arrive at the first full rehearsal with bowings agreed.",
            "Bow directions remain undecided until after the first full rehearsal.",
        ),
        (
            "첫 전체 합주 전에 현악 파트가 활 방향을 통일하나요?",
            "오케스트라가 처음 모이기 전에 현악 파트가 활 방향을 정합니다.",
            "현악 단원들은 첫 전체 합주 도중에 활 방향을 정합니다.",
            "현악 단원들은 활 방향을 합의한 상태로 첫 전체 합주에 옵니다.",
            "첫 전체 합주가 끝날 때까지 활 방향은 미정입니다.",
        ),
    ),
    (
        (
            "Are percussion assignments drawn by lot for each piece?",
            "Percussionists draw slips to decide who plays each instrument in every piece.",
            "The percussion principal assigns every part by hand.",
            "A separate lottery distributes the percussion parts for each work.",
            "Percussionists choose their parts in order of seniority.",
        ),
        (
            "곡마다 타악기 배정을 추첨으로 정하나요?",
            "타악기 단원들은 곡마다 제비를 뽑아 담당 악기를 정합니다.",
            "타악기 수석이 모든 파트를 직접 지정합니다.",
            "작품마다 별도로 추첨해서 타악기 파트를 나눕니다.",
            "타악기 단원들은 입단 순서에 따라 맡을 파트를 고릅니다.",
        ),
    ),
    (
        (
            "Do woodwinds have a separate rehearsal every week?",
            "The woodwinds meet on their own each Tuesday.",
            "The woodwind section rehearses separately once a month only.",
            "Each week's schedule includes a woodwind sectional.",
            "The woodwinds rehearse exclusively with the full orchestra.",
        ),
        (
            "목관 파트는 매주 따로 연습하나요?",
            "목관 단원들은 매주 화요일에 따로 모입니다.",
            "목관 파트의 별도 연습은 한 달에 한 번뿐입니다.",
            "매주 일정에 목관 파트 연습이 포함됩니다.",
            "목관 단원들은 전체 합주에서만 연습합니다.",
        ),
    ),
    (
        (
            "Is attendance at the dress rehearsal compulsory for every performer?",
            "Every player on the concert roster must attend the dress rehearsal.",
            "Players may choose whether to attend the dress rehearsal.",
            "The final dress rehearsal is a requirement for all performers.",
            "Soloists are excused from the dress rehearsal.",
        ),
        (
            "공연에 참여하는 모든 연주자가 총연습에 반드시 참석해야 하나요?",
            "공연 명단에 오른 연주자는 모두 총연습에 참석해야 합니다.",
            "총연습 참석 여부는 연주자가 자유롭게 정합니다.",
            "마지막 총연습은 공연자 전원의 필수 일정입니다.",
            "독주자는 총연습 참석 의무가 면제됩니다.",
        ),
    ),
)
