"""Table bookings, game loans and house rules at a fictional board game cafe."""

ROWS = (
    (
        (
            "Are two tables on the same booking guaranteed to be next to each other?",
            "Staff always place tables booked together side by side.",
            "Tables on a single booking can be in different rooms.",
            "Booking two tables together secures a pair of adjoining tables.",
            "The cafe treats adjacent tables as a preference subject to availability.",
        ),
        (
            "테이블 두 개를 함께 예약하면 반드시 서로 붙은 자리로 배정되나요?",
            "같이 예약한 테이블은 직원이 항상 나란히 배치합니다.",
            "한 건으로 예약한 테이블도 서로 다른 방에 배정될 수 있습니다.",
            "테이블 두 개를 한 번에 예약하면 서로 붙은 두 테이블이 확보됩니다.",
            "카페는 자리가 날 때만 테이블을 붙여 달라는 요청을 반영합니다.",
        ),
    ),
    (
        (
            "Can I reserve a single place at a shared table?",
            "Seats at shared tables can be booked individually.",
            "The smallest reservation at a shared table is for a pair of players.",
            "A solo player can book one seat at a communal table.",
            "Seats at communal tables go to players in order of arrival and cannot be reserved.",
        ),
        (
            "합석 테이블에서 한 자리만 예약할 수 있나요?",
            "합석 테이블은 좌석 하나씩 예약할 수 있습니다.",
            "합석 테이블 예약은 최소 두 명부터 받습니다.",
            "혼자 오는 손님도 공용 테이블 한 자리를 예약할 수 있습니다.",
            "공용 테이블은 도착 순서대로 앉으며 예약은 받지 않습니다.",
        ),
    ),
    (
        (
            "Can we reserve a particular game along with our table?",
            "Adding a title to the table booking sets a copy aside for your group.",
            "A table booking covers seating alone and games are picked on arrival.",
            "The cafe can hold a game of your choice for your reserved table.",
            "All games stay in circulation until the players arrive to collect them.",
        ),
        (
            "테이블을 예약하면서 특정 게임도 함께 예약할 수 있나요?",
            "테이블 예약에 게임 이름을 추가하면 해당 게임 한 세트를 따로 빼 둡니다.",
            "예약 대상은 테이블뿐이고 게임은 도착한 뒤에 고릅니다.",
            "예약한 테이블에서 쓸 게임을 미리 골라 맡겨 둘 수 있습니다.",
            "모든 게임은 손님이 도착해 가져가는 순간까지 다른 팀도 빌릴 수 있습니다.",
        ),
    ),
    (
        (
            "Will our table still be held if we arrive ten minutes late?",
            "Reserved tables are held for the first fifteen minutes of the slot.",
            "The cafe releases a table five minutes after the booked start time.",
            "A group arriving ten minutes late keeps its table reservation.",
            "An empty table goes to the waiting list as soon as its booking time arrives.",
        ),
        (
            "예약 시간보다 10분 늦게 도착해도 테이블이 확보돼 있나요?",
            "예약 시각부터 처음 15분 동안은 테이블을 비워 둡니다.",
            "예약 시작 시각에서 5분이 지나면 카페가 테이블 예약을 해제합니다.",
            "일행이 10분 늦게 와도 테이블 예약은 유지됩니다.",
            "예약 시각에 테이블이 비어 있으면 곧바로 대기 손님에게 배정합니다.",
        ),
    ),
    (
        (
            "Can I borrow an expansion on its own?",
            "The cafe lends expansion packs separately from the base game.",
            "Each expansion must be checked out together with its base game.",
            "A player who already has the base set can borrow just the expansion.",
            "The lending desk issues expansions as part of a complete bundle only.",
        ),
        (
            "확장판만 따로 빌릴 수 있나요?",
            "카페에서는 확장판을 기본판과 별도로 대여합니다.",
            "확장판은 반드시 해당 게임의 기본판과 함께 대여해야 합니다.",
            "기본판이 이미 있다면 확장판만 빌릴 수 있습니다.",
            "대여 데스크는 확장판을 기본판과 묶은 세트로만 내줍니다.",
        ),
    ),
    (
        (
            "May two groups swap borrowed games directly at their tables?",
            "Groups can exchange their borrowed boxes without visiting the desk.",
            "Both groups must return their games to the desk before swapping.",
            "Players are welcome to trade games from one table to another themselves.",
            "A staff member at the counter must handle every exchange between groups.",
        ),
        (
            "두 팀이 빌린 게임을 테이블에서 직접 맞바꿔도 되나요?",
            "데스크를 거치지 않고 두 팀끼리 대여한 게임 상자를 교환할 수 있습니다.",
            "교환하기 전에 두 팀 모두 게임을 데스크에 반납해야 합니다.",
            "서로 다른 테이블의 손님끼리 직접 게임을 바꾸셔도 됩니다.",
            "팀 간 게임 교환은 매번 카운터 직원이 처리해야 합니다.",
        ),
    ),
    (
        (
            "Can we extend our game loan while another group is waiting for it?",
            "You can extend your loan once while another group waits.",
            "Renewal is available only for games with an empty waiting list.",
            "Players may renew a game once even when the next group has joined the queue.",
            "If anyone is waiting, the box goes to the next group when the loan ends.",
        ),
        (
            "다른 팀이 그 게임을 기다리고 있어도 대여를 연장할 수 있나요?",
            "대기 중인 팀이 있어도 한 차례 연장할 수 있습니다.",
            "대기 명단이 비어 있는 게임에 한해서 대여 연장이 가능합니다.",
            "다음 팀이 대기를 신청한 뒤에도 게임 대여를 한 번 연장해도 됩니다.",
            "대기자가 있으면 대여가 끝나는 즉시 다음 팀에 게임을 넘깁니다.",
        ),
    ),
    (
        (
            "Must players tick off the pieces on a checklist before returning a game?",
            "Players must mark every component on the list before handing back the box.",
            "The return checklist is optional for players.",
            "Each group has to complete the component checklist before returning its game.",
            "Staff take the box back first and fill in the entire checklist themselves.",
        ),
        (
            "게임을 반납하기 전에 손님이 구성품 목록에 확인 표시를 해야 하나요?",
            "상자를 돌려주기 전에 손님이 구성품 목록의 각 항목에 표시해야 합니다.",
            "반납할 때 손님이 점검표를 작성할지는 자유입니다.",
            "각 팀은 게임을 반납하기 전에 구성품 점검표를 완성해야 합니다.",
            "직원이 먼저 상자를 돌려받은 뒤 점검표 전체를 직접 작성합니다.",
        ),
    ),
    (
        (
            "Does each player earn individual points in the team league?",
            "The league credits points to each player as well as the team.",
            "Teams receive a single score with no individual points.",
            "Every member of a league team has a personal points tally.",
            "League points belong exclusively to the team as a whole.",
        ),
        (
            "팀 리그에서 각 선수에게도 개인 점수가 주어지나요?",
            "리그에서는 팀과 선수 개개인에게 모두 점수를 부여합니다.",
            "팀에 점수 하나만 주어지며 개인 점수는 없습니다.",
            "리그 참가 팀의 모든 선수에게 개인별 누적 점수가 있습니다.",
            "리그 점수는 팀 전체에만 부여합니다.",
        ),
    ),
    (
        (
            "Does a tied final lead to a rematch?",
            "The finalists play again if their scores are level.",
            "A tie in the final results in a shared title.",
            "Cafe rules call for a replay whenever the final ends in a draw.",
            "A tied final is settled immediately by comparing unused tokens.",
        ),
        (
            "결승전에서 동점이 나오면 재경기를 하나요?",
            "결승 진출자들의 점수가 같으면 한 판 더 진행합니다.",
            "결승에서 동점이면 공동 우승으로 마칩니다.",
            "카페 규정에 따라 결승이 무승부로 끝날 때마다 재경기를 합니다.",
            "결승에서 동점이 나오면 남은 토큰 수를 비교해 그 자리에서 승자를 정합니다.",
        ),
    ),
    (
        (
            "May teammates discuss strategy during a tournament round?",
            "Partners can talk through their next move while the round is underway.",
            "Team strategy discussions are restricted to breaks between rounds.",
            "Tournament rules allow teammates to plan moves together during play.",
            "From the opening move to the end of a round, teammates must play in silence.",
        ),
        (
            "대회 라운드가 진행되는 동안 팀원끼리 전략을 의논해도 되나요?",
            "라운드 도중에도 짝과 다음 수를 상의할 수 있습니다.",
            "팀의 작전 회의는 라운드 사이의 휴식 시간에만 가능합니다.",
            "대회 규정상 경기 중에 팀원들이 함께 다음 수를 계획해도 됩니다.",
            "첫 수를 둔 순간부터 라운드가 끝날 때까지 팀원들은 말없이 경기해야 합니다.",
        ),
    ),
    (
        (
            "Can a staff member guide us through the first turn of a new game?",
            "A game host can sit with your group and coach the opening turn.",
            "Staff explanations finish before the first turn begins.",
            "A cafe employee will walk you through your first turn on request.",
            "Players are expected to work through the opening turn on their own.",
        ),
        (
            "처음 해 보는 게임의 첫 차례를 직원과 함께 진행할 수 있나요?",
            "게임 진행 직원이 팀과 함께 앉아 첫 차례를 지도해 드릴 수 있습니다.",
            "직원 설명은 첫 차례가 시작되기 전에 끝납니다.",
            "요청하시면 카페 직원이 첫 차례를 진행하는 동안 곁에서 안내합니다.",
            "첫 차례는 손님들이 스스로 진행하도록 되어 있습니다.",
        ),
    ),
    (
        (
            "Is there a dice tower at every table?",
            "The cafe equips each table with a dice tower.",
            "Dice towers are fitted to the corner tables alone.",
            "Every playing table has its own tower for rolling dice.",
            "One communal dice tower at the counter serves the entire cafe.",
        ),
        (
            "테이블마다 주사위 타워가 있나요?",
            "카페에서 각 테이블에 주사위 타워를 비치합니다.",
            "주사위 타워는 구석 테이블에만 설치돼 있습니다.",
            "모든 게임 테이블에 주사위를 굴리는 전용 타워가 있습니다.",
            "카페 전체가 카운터에 있는 공용 주사위 타워 하나를 함께 씁니다.",
        ),
    ),
    (
        (
            "Can we use erasable boards to keep score at the cafe?",
            "Players can record their scores on the cafe's wipe-clean boards.",
            "The cafe requires all scores to be written on paper slips.",
            "Reusable scoreboards and dry-erase pens are available for play.",
            "Scores must be entered directly into the cafe app instead of being written down.",
        ),
        (
            "카페에서 지우고 다시 쓸 수 있는 보드에 점수를 기록해도 되나요?",
            "손님은 카페에서 마련한 화이트보드에 점수를 적고 지울 수 있습니다.",
            "카페에서는 모든 점수를 종이 점수표에 적도록 규정합니다.",
            "게임용으로 재사용 가능한 점수판과 보드마카를 제공합니다.",
            "점수는 손으로 쓰는 대신 반드시 카페 앱에 바로 입력해야 합니다.",
        ),
    ),
    (
        (
            "Do the tables have built-in slots to hold playing cards upright?",
            "A groove along each table edge holds cards up for players.",
            "The cafe uses loose card holders on smooth tables without slots.",
            "Card slots are built into the playing surface at every seat.",
            "The tabletops are flat and players hold their cards in their hands.",
        ),
        (
            "게임 테이블에 카드를 세워 둘 수 있는 홈이 파여 있나요?",
            "테이블마다 가장자리를 따라 카드를 세울 수 있는 홈이 있습니다.",
            "카페는 홈이 없는 매끈한 테이블 위에 이동식 카드 거치대를 놓습니다.",
            "모든 좌석 앞의 테이블 상판에 카드를 꽂는 홈이 나 있습니다.",
            "상판은 평평하며 손님들이 각자 카드를 손에 들고 게임합니다.",
        ),
    ),
    (
        (
            "Can we call a game host with a button at our table?",
            "Pressing the table button sends a request to a game host.",
            "The table button is for drink orders and hosts must be called in person.",
            "A call button at each table summons a member of the game team.",
            "Players request a host by raising a flag at the table in place of a button.",
        ),
        (
            "테이블의 버튼으로 게임 진행 직원을 부를 수 있나요?",
            "테이블 버튼을 누르면 게임 진행 직원에게 호출 요청이 전달됩니다.",
            "테이블 버튼은 음료 주문용이며 진행 직원은 직접 찾아가서 불러야 합니다.",
            "각 테이블에 있는 호출 버튼으로 게임 담당 직원을 부를 수 있습니다.",
            "진행 직원이 필요할 때는 버튼 대신 테이블에 깃발을 올립니다.",
        ),
    ),
)
