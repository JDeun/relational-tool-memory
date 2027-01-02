"""Editorial and distribution practices of a fictional neighborhood newspaper."""

ROWS = (
    (
        (
            "Do printed letters appear in the order they arrive?",
            "The letters desk runs the earliest arrivals first.",
            "Editors arrange letters from shortest to longest regardless of arrival time.",
            "The sequence on the letters page follows the inbox timestamps.",
            "Letters run in reverse order, with the newest first.",
        ),
        (
            "독자 편지는 도착한 순서대로 지면에 실리나요?",
            "독자란 담당자는 먼저 도착한 편지부터 싣습니다.",
            "편집자는 도착 시간과 관계없이 짧은 편지부터 긴 편지 순으로 배치합니다.",
            "독자란 게재 순서는 수신함에 찍힌 시각을 따릅니다.",
            "편지는 가장 최근에 온 것부터 역순으로 실립니다.",
        ),
    ),
    (
        (
            "Can readers submit cartoons for the opinion page?",
            "The opinion desk accepts cartoon submissions from readers.",
            "The staff cartoonist supplies every drawing on the opinion page.",
            "Readers may send their own cartoons to the opinion editor.",
            "The opinion desk accepts written contributions alone.",
        ),
        (
            "독자도 의견면에 만평을 투고할 수 있나요?",
            "의견면 담당 부서는 독자가 그린 만평을 접수합니다.",
            "의견면의 그림은 모두 전속 만화가가 맡습니다.",
            "독자는 직접 그린 만평을 의견면 편집자에게 보낼 수 있습니다.",
            "의견면에는 글로 쓴 원고만 투고할 수 있습니다.",
        ),
    ),
    (
        (
            "Does the reporter have the final say on the headline?",
            "The writer of each story makes the final headline choice.",
            "The copy editor has sole authority to settle the headline.",
            "The reporter chooses which headline goes to print.",
            "Reporters suggest titles, and the news editor makes the final decision.",
        ),
        (
            "기사를 쓴 기자가 제목을 최종 결정하나요?",
            "각 기사의 제목은 기사를 작성한 기자가 최종 선택합니다.",
            "기사 제목을 확정하는 권한은 편집 기자에게만 있습니다.",
            "취재 기자가 지면에 나갈 자기 기사 제목을 고릅니다.",
            "기자가 제목을 제안하면 보도국장이 최종 결정합니다.",
        ),
    ),
    (
        (
            "Are interviews printed in question-and-answer form?",
            "Each printed interview alternates the reporter's questions with the guest's replies.",
            "Reporters turn every interview into a continuous narrative.",
            "The newspaper uses a Q&A layout for interviews.",
            "The interview column consists entirely of first-person essays by the guests.",
        ),
        (
            "인터뷰 기사는 문답 형식으로 실리나요?",
            "인터뷰 지면에는 기자의 질문과 인터뷰 대상의 답변이 번갈아 나옵니다.",
            "기자는 모든 인터뷰를 하나의 이야기로 풀어 씁니다.",
            "신문은 인터뷰 기사에 문답식 구성을 사용합니다.",
            "인터뷰란에는 인터뷰 대상이 일인칭으로 쓴 수필만 실립니다.",
        ),
    ),
    (
        (
            "Does each editorial carry the author's name?",
            "Every editorial ends with the name of the person who wrote it.",
            "Editorials appear under the collective signature of the board alone.",
            "The paper prints an individual byline on every editorial.",
            "All editorials run unsigned.",
        ),
        (
            "사설마다 필자의 이름이 실리나요?",
            "모든 사설 끝에 해당 글을 쓴 사람의 이름이 나옵니다.",
            "사설은 편집위원회 공동 명의로만 게재됩니다.",
            "신문은 사설마다 개인 필자명을 표기합니다.",
            "모든 사설은 무기명으로 나갑니다.",
        ),
    ),
    (
        (
            "Is the events calendar divided into neighborhood sections?",
            "Each neighborhood gets its own heading in the calendar.",
            "The paper mixes all neighborhoods into a single list by date.",
            "The calendar groups events by neighborhood before sorting them by time.",
            "Calendar entries are grouped by the type of event alone.",
        ),
        (
            "행사 일정란은 동네별로 나뉘어 있나요?",
            "일정란에는 동네마다 별도의 소제목이 붙습니다.",
            "신문은 모든 동네의 행사를 한 목록에 섞어 날짜순으로 나열합니다.",
            "일정란은 동네별로 행사를 묶은 뒤 시간순으로 정렬합니다.",
            "일정란의 항목은 행사 종류별로만 구분합니다.",
        ),
    ),
    (
        (
            "Does the paper give the crossword solution in the same issue?",
            "Readers can check that issue's crossword answers on the back page.",
            "The paper waits until the next issue to reveal the solution.",
            "The answer key appears below the puzzle in each edition.",
            "Each crossword solution makes its debut two issues after the puzzle.",
        ),
        (
            "십자말풀이 정답이 문제가 실린 호에 함께 나오나요?",
            "독자는 해당 호의 십자말풀이 정답을 같은 호 뒷면에서 확인할 수 있습니다.",
            "신문은 다음 호가 나올 때까지 정답 공개를 미룹니다.",
            "매호 문제 바로 아래에 정답표가 실립니다.",
            "십자말풀이 정답은 문제가 실린 뒤 두 호가 지나야 처음 공개됩니다.",
        ),
    ),
    (
        (
            "Does the market column compare this week's prices with last week's?",
            "The market table lists the current and previous week's prices side by side.",
            "The column shows current prices alone.",
            "The paper reports how much each price has changed since last week.",
            "The market column compares prices exclusively with the same week last year.",
        ),
        (
            "시장 소식란에서는 이번 주와 지난주 시세를 비교하나요?",
            "시세표에는 이번 주와 지난주 가격이 나란히 실립니다.",
            "시장 소식란에는 현재 가격만 나옵니다.",
            "신문은 각 품목의 가격이 지난주보다 얼마나 달라졌는지 보도합니다.",
            "시장 소식란의 시세 비교 기준은 작년 같은 주뿐입니다.",
        ),
    ),
    (
        (
            "Do the printed poll results include the total number of votes?",
            "A line beneath the poll chart gives the full vote count.",
            "The printed results consist solely of percentages.",
            "The newspaper lists the total votes alongside the winning option.",
            "The paper names the winner and keeps all vote counts off the page.",
        ),
        (
            "지면에 실리는 설문 결과에 총투표수가 포함되나요?",
            "설문 도표 아래 한 줄에 전체 투표수가 표시됩니다.",
            "지면에 공개되는 설문 결과는 백분율뿐입니다.",
            "신문은 가장 많은 표를 얻은 항목 옆에 총투표수를 적습니다.",
            "신문은 최다 득표 항목만 밝히고 표수는 지면에서 뺍니다.",
        ),
    ),
    (
        (
            "Does the paper label archive photos with the year they were taken?",
            "Each archive photo caption includes the year of the original shot.",
            "Captions for archive pictures give the location alone.",
            "The year of capture appears beside every photo from the archives.",
            "The paper marks old photos with the word 'Archive' in place of a date.",
        ),
        (
            "신문은 자료 사진에 촬영 연도를 표시하나요?",
            "자료 사진마다 설명에 원본 촬영 연도가 들어갑니다.",
            "자료 사진 설명에는 촬영 장소만 나옵니다.",
            "자료실에서 가져온 사진 옆에는 모두 촬영 연도가 적힙니다.",
            "신문은 옛 사진에 날짜 대신 ‘자료’라는 글자만 붙입니다.",
        ),
    ),
    (
        (
            "Does every district receive the same front page?",
            "A single front page goes to all districts.",
            "Each district gets a different local lead story on page one.",
            "The front page is identical across the paper's delivery area.",
            "The front-page photo varies from district to district.",
        ),
        (
            "모든 구역에 같은 1면의 신문이 배달되나요?",
            "모든 구역에 한 종류의 1면을 보냅니다.",
            "구역마다 1면 머리기사로 서로 다른 지역 소식이 나갑니다.",
            "신문 배달 지역 전체에 걸쳐 1면은 동일합니다.",
            "1면 사진은 구역마다 다릅니다.",
        ),
    ),
    (
        (
            "Is the weekend supplement tucked inside the main paper?",
            "Carriers insert the weekend section between the pages of the newspaper.",
            "The weekend supplement arrives in a separate envelope.",
            "Readers find the weekend pullout in the middle of the main issue.",
            "The weekend section is distributed as a separate booklet at the newsstand.",
        ),
        (
            "주말 별지가 본지 안에 끼워져 있나요?",
            "배달원은 신문 지면 사이에 주말 별지를 끼웁니다.",
            "주말 별지는 별도의 봉투에 담겨 옵니다.",
            "독자는 본지 한가운데에서 주말 별지를 꺼내 볼 수 있습니다.",
            "주말 별지는 신문 가판대에서 별도 책자로 배포됩니다.",
        ),
    ),
    (
        (
            "Can I buy a single issue at the newspaper office?",
            "The front desk sells individual copies to walk-in readers.",
            "Single copies are sold exclusively at street kiosks.",
            "Visitors may purchase one issue at a time at the paper's office.",
            "The office handles subscriptions and sends single-copy buyers to shops.",
        ),
        (
            "신문사 사무실에서 신문을 한 부만 살 수 있나요?",
            "안내 데스크에서는 방문한 독자에게 신문을 낱부로 판매합니다.",
            "낱부 판매는 거리 가판대에서만 합니다.",
            "방문객은 신문사 사무실에서 한 부씩 구매할 수 있습니다.",
            "사무실은 정기 구독을 담당하고 한 부만 사려는 독자는 매장으로 안내합니다.",
        ),
    ),
    (
        (
            "Can subscribers choose Friday delivery instead of Thursday?",
            "Subscribers may switch their delivery day from Thursday to Friday.",
            "Thursday is the sole delivery day for subscribers.",
            "The delivery form offers a choice of Thursday or Friday.",
            "The paper delivers on Thursdays and Saturdays only.",
        ),
        (
            "구독자는 목요일 대신 금요일 배달을 선택할 수 있나요?",
            "구독자는 배달일을 목요일에서 금요일로 바꿀 수 있습니다.",
            "구독자에게 신문을 배달하는 날은 목요일뿐입니다.",
            "배달 신청서에서 목요일과 금요일 중 하나를 고를 수 있습니다.",
            "신문 배달은 목요일과 토요일에만 합니다.",
        ),
    ),
    (
        (
            "Do apartment subscribers get the paper at their own door?",
            "Carriers leave a copy outside each subscriber's apartment.",
            "All apartment copies go into a shared rack in the lobby.",
            "Delivery staff take the paper right to each subscriber's unit.",
            "Apartment residents collect their copies from the building manager's office.",
        ),
        (
            "아파트 구독자는 자기 집 현관 앞에서 신문을 받나요?",
            "배달원은 구독하는 집마다 현관 밖에 한 부씩 놓습니다.",
            "아파트 배달분은 모두 로비의 공용 거치대에 꽂습니다.",
            "배달 직원이 구독자의 세대 현관까지 신문을 가져다줍니다.",
            "아파트 주민은 관리사무소에서 각자 신문을 찾아갑니다.",
        ),
    ),
    (
        (
            "Will the paper replace a missed delivery that same day?",
            "A second delivery round covers missed addresses before nightfall.",
            "Replacement copies go out the following morning.",
            "Readers who report a missing paper receive another copy that day.",
            "The office adds an issue to the subscription instead of sending a replacement.",
        ),
        (
            "배달이 누락되면 신문을 당일에 다시 보내 주나요?",
            "해가 지기 전에 두 번째 배달을 돌아 빠진 주소에 신문을 전합니다.",
            "대체 신문은 이튿날 아침에 발송합니다.",
            "배달 누락을 신고한 독자는 그날 다른 한 부를 받습니다.",
            "신문사는 대체 신문을 보내는 대신 구독 기간을 한 호 연장합니다.",
        ),
    ),
)
