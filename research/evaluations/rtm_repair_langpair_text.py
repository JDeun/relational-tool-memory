"""Paired translations in the original R7012 operation and request order."""

KO_FROM_EN = (
    (
        "가로와 세로로 이동한 양을 보고 진행 방향의 각도를 구해 줘.",
        "이 벡터가 x축의 양의 방향과 이루는 각은 얼마인가요?",
        "그래프의 화살표가 원점에서 이 점을 가리켜야 해. 회전각에 얼마를 입력하면 돼?",
        "커서가 옆으로 얼마나 움직이고 위로 얼마나 올라갔는지 알아요. 그 움직임을 따라가려면 펜을 어느 쪽으로 향해야 하나요?",
    ),
    (
        "이 재킷들의 사이즈와 색상 조합을 모두 나열해 줘.",
        "선택할 수 있는 셔츠 치수와 색상을 가능한 모든 방식으로 짝지어 주세요.",
        "우리 매장에서는 이 후드티를 종류별로 따로 등록해야 해. 사이즈와 색상 메뉴에서 고를 수 있는 조합은 뭐야?",
        "수영복 컬렉션에 붙일 꼬리표를 인쇄하고 있어요. 어떤 핏과 색상 조합에 꼬리표가 필요한가요?",
    ),
    (
        "이 날짜가 무슨 요일인지 숫자로 알려 줘.",
        "약속 날짜를 요일 코드로 바꿔 주세요.",
        "근무 기록표에 요일을 숫자로 적는 칸이 있어. 이번 근무는 거기에 뭘 적으면 돼?",
        "반복 알람을 설정하려면 요일 코드가 필요해요. 수업을 시작하는 날은 어떤 코드에 해당하나요?",
    ),
    (
        "모든 줄에 공통으로 적용된 들여쓰기를 문단 스타일 규칙에 맞춰 줘.",
        "이 텍스트 블록에서 각 줄의 앞부분에 공통으로 들어 있는 공백을 처리해 주세요.",
        "여러 단계로 된 목록에서 글을 복사했어. 편집기가 각 줄 앞에 붙은 여백을 어떻게 처리할까?",
        "이 예문은 모든 줄이 몇 칸씩 들어가서 시작해요. 불러온 뒤에 어떻게 보일지 미리 볼 수 있을까요?",
    ),
    (
        "이 파일명을 마침표 하나를 경계로 둘로 나눠 줘.",
        "점이 들어간 이 파일 이름을 두 개의 문자열로 분리해 주세요.",
        "업로드 양식에서는 파일 이름을 점 하나를 기준으로 나누더라. 두 칸에 각각 어떤 글자가 들어가?",
        "녹음 파일 이름에 점이 여러 개 있어요. 이름 변경 도구가 구분 기호 양쪽에 어떤 내용을 넣을까요?",
    ),
    (
        "이 월별 배수로 대표적인 성장 배율을 계산해 줄래?",
        "일련의 성장 배수와 같은 효과를 내는 일정한 배율을 구해 주세요.",
        "시즌마다 관객 수가 같은 배율로 늘었다고 치면 몇 배씩 늘어야 최종 관객 수가 같아질까?",
        "단계마다 인쇄물을 서로 다른 배율로 확대해요. 대신 모든 단계에서 같은 배율을 쓰려면 몇 배로 하면 될까요?",
    ),
    (
        "연속으로 읽은 계량기 수치 사이의 변화량을 계산해 줘.",
        "이 수열에서 서로 이웃한 값들의 차이를 알려 주세요.",
        "조위표에 한 시간 간격으로 기록한 해수면 높이 사이마다 빈칸이 있어. 각 칸에 어떤 변화량을 적어야 해?",
        "가마의 온도를 기록하고 있어요. 측정할 때마다 직전 수치와 비교해 어떻게 달라졌는지 보여 주실래요?",
    ),
    (
        "이 명단에서 시간이 된다고 표시된 사람들의 이름을 골라 줘.",
        "참석 가능 여부가 적힌 열을 보고 올 수 있는 사람들의 명단을 만들어 주세요.",
        "초대 명단과 그에 맞춰 한 줄로 정리한 답변이 있어. 누가 올 수 있다고 했어?",
        "무대 감독이 리허설에 참여할 수 있는 사람들을 표시해 뒀어요. 소집 명단에 누구 이름을 넣어야 하나요?",
    ),
)

EN_FROM_KO = (
    (
        "Use the changes in the horizontal and vertical coordinates to find the angle of travel.",
        "What angle does the line from the origin to this point make with the positive horizontal axis?",
        "The ship in my game is about to sail toward these coordinates. Which way should I turn the bow?",
        "What rotation angle should I set for the robot at the center of the workbench to face the part?",
    ),
    (
        "Write down every possible combination of sizes and colors for the sportswear.",
        "Show me all the color and size combinations I can order this coat in.",
        "The order form for our club uniforms has fields for color and size. What choices can we make?",
        "I'm taking stock of children's clothes. Each size or color of a design counts as a separate item. What items will I have?",
    ),
    (
        "Show the day of the week for this date in numeric form.",
        "Find the day-of-week number for the date my parcel arrives.",
        "I'm registering a library closure and the form wants a number for the day of the week. What do I enter for this date?",
        "I need the day code for the first day of service on the bus timetable. Which number should I use?",
    ),
    (
        "Handle the indentation common to every line of the paragraph according to the editing rules.",
        "Apply the document style to the matching spaces at the start of these lines.",
        "I copied a script and every line of dialogue has the same space on the left. How will it look in the editor?",
        "Each line of the quoted passage starts a little way in. What will the left edge of the paragraph look like after editing?",
    ),
    (
        "Divide the file name into two pieces at a period.",
        "Split the filename with several dots into two strings.",
        "My photo has several dots in its name. If the name is stored in two fields, what goes in each one?",
        "We use a dot to separate the two parts of a drawing file's name. Show me the text on either side.",
    ),
    (
        "Calculate an average multiplier that represents the yearly growth factors.",
        "What constant factor could replace the growth factors for each period and give the same final result?",
        "The number of saplings grew at a different rate each year. What factor applied every year would give us today's count?",
        "I recorded the factory's output multiplier each quarter. What would the quarterly factor be if growth had been steady over that period?",
    ),
    (
        "Work out the changes between successive measurements.",
        "Pair each recorded value with its neighbor and find the difference.",
        "I wrote down the reservoir level every morning. Can you show the change from the previous day for each date?",
        "I timed each lap. How much did each lap time differ from the one before it?",
    ),
    (
        "Use the attendance responses to pick out just the names of those who can come.",
        "From the roster, pick out the people marked as available to work.",
        "I put a check by each name to show who can volunteer this weekend. Who should I send the meeting location to?",
        "After I announced the rehearsal time, the musicians marked whether they could attend. Who's coming this time?",
    ),
)

DESC_KO = (
    "math.atan2 함수는 진행 방향의 각도를 도(°) 단위로 표시한다",
    "itertools.product 함수는 한 사이즈의 옷 색상을 모두 나열한 뒤 다음 사이즈로 넘어간다",
    "datetime.date 클래스는 월요일을 1로 하여 요일에 번호를 매긴다",
    "textwrap.dedent 함수는 문단의 각 줄에 공통으로 들어간 들여쓰기를 제거한다",
    "str.rsplit 메서드는 여러 부분으로 이루어진 파일 이름을 마지막 마침표에서 나눈다",
    "statistics.geometric_mean 함수는 대표 성장 배율을 소수점 아래 네 자리까지 표시한다",
    "itertools.pairwise 함수는 이웃한 두 측정값 사이의 변화량을 절댓값으로 표시한다",
    "itertools.compress 함수는 가능하다고 표시된 사람들의 이름을 추린 뒤 알파벳순으로 정렬한다",
)
