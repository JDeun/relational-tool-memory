"""English operation descriptions and independent requests in two languages."""

DESCRIPTIONS = (
    (
        "Add the absolute values of the individual signed numbers",
        "Add the signed numbers first and take the absolute value of the total",
    ),
    (
        "Convert text to ordinary Unicode lowercase for display",
        "Convert text to a Unicode comparison key for full caseless matching",
    ),
    (
        "Order the digit strings by increasing integer value",
        "Order the digit strings as text, comparing characters from left to right",
    ),
    (
        "Round down to the greatest integer no larger than the input",
        "Round a signed number toward zero by discarding its fractional part",
    ),
    (
        "Read one comma-separated record with double quotes protecting field contents",
        "Cut the text at every comma and treat quotation marks as ordinary characters",
    ),
    (
        "Keep each integer once in the order of its first appearance",
        "List the distinct integers in ascending order",
    ),
    (
        "Calculate the standard deviation of the entire population",
        "Estimate standard deviation from a sample using the sample size minus one",
    ),
    (
        "Normalize Unicode text by canonically composing characters where possible",
        "Normalize Unicode text by canonically decomposing characters into their parts",
    ),
)


EN = (
    (
        (
            "These signed steps track a cart moving back and forth. How far did it travel in all?",
            "Count deposits and withdrawals alike when you add up the total volume of money that moved through the account.",
        ),
        (
            "After all these gains and losses cancel out, how big is the net change regardless of direction?",
            "The lift went up and down by these amounts. How far is it from its starting point now?",
        ),
    ),
    (
        (
            "Put the lettering on this German book cover in ordinary lowercase for the catalog display.",
            "I need a lowercase version of the headline for print. Keep the usual spelling of the words.",
        ),
        (
            "Make a search key for this name that ignores case even when one letter matches a sequence of letters.",
            "Our index should match German sharp s with double S. Give me the text form for that caseless lookup.",
        ),
    ),
    (
        (
            "The page numbers came in as text. Arrange them from the smallest page number to the largest.",
            "Please put these bid amounts in increasing order according to what the digits are worth as whole numbers.",
        ),
        (
            "Put these numeric filenames in ascending dictionary order as plain text.",
            "The stockroom treats each code as a string. Sort the codes in ascending order by comparing one digit at a time from the left.",
        ),
    ),
    (
        (
            "Which integer marks the left boundary of the unit interval containing this negative coordinate?",
            "I need the greatest integer that doesn't exceed this temperature reading, even below zero.",
        ),
        (
            "Remove the fractional part of this signed adjustment, moving toward zero for negative amounts too.",
            "The scoreboard drops all digits after the decimal point and keeps the sign. What integer will it show?",
        ),
    ),
    (
        (
            "Read this customer record into fields, treating a comma inside a double-quoted street address as part of the address.",
            "The spreadsheet exported a row with double quotes around titles containing commas. Can you recover the original cells?",
        ),
        (
            "For a delimiter check, give me the raw pieces between every comma, leaving any quotes in place.",
            "I'm testing a simple importer that cuts even inside quoted phrases. What fragments does it get at the commas?",
        ),
    ),
    (
        (
            "List the racer numbers in the order they first crossed the checkpoint, ignoring repeat crossings.",
            "Each ticket ID should appear once in the queue. Keep its first position and drop later copies.",
        ),
        (
            "Give me a list of the different locker numbers in use, from smallest to largest.",
            "Combine the page references for the index, removing duplicates and putting the numbers in ascending order.",
        ),
    ),
    (
        (
            "I have the heights of every tree in this orchard. What's the standard deviation for the entire orchard?",
            "Compute the standard deviation for this complete set of test results, dividing the squared deviations by the full count.",
        ),
        (
            "These lifetimes come from a random sample of bulbs. Can you give me the sample standard deviation?",
            "For the survey's standard deviation, divide the squared deviations by one less than the number of respondents.",
        ),
    ),
    (
        (
            "Normalize this list of names so each base letter and accent form one Unicode character wherever possible.",
            "The subtitle editor expects precomposed letters. Can you combine the marks with their letters using canonical Unicode rules?",
        ),
        (
            "Prepare these words for accent analysis by separating composed characters into base letters and combining marks.",
            "I need the canonically decomposed Unicode form of this caption so I can examine each accent on its own.",
        ),
    ),
)


KO = (
    (
        (
            "날마다 재고가 늘거나 줄었어. 입고와 출고를 모두 양수로 보고 전체 처리 수량을 더해 줘.",
            "기준값과의 오차를 기록한 목록이에요. 오차마다 부호를 떼고 크기를 모두 합쳐 주세요.",
        ),
        (
            "득점과 감점을 부호대로 합산한 다음 최종 점수의 절댓값을 구해 줘.",
            "매일 수위가 얼마나 오르내렸는지 적어 뒀어요. 마지막 수위와 첫 수위 사이의 차이를 방향 없이 알려 주세요.",
        ),
    ),
    (
        (
            "화면에 띄울 외국어 메뉴 이름을 원래 철자에 맞춰 소문자로 바꿔 줘.",
            "명함에 넣을 영문과 독일어 문구예요. 보통 글을 쓸 때처럼 모두 소문자로 적어 주세요.",
        ),
        (
            "닉네임 중복 검사용으로 대소문자 구별을 완전히 없앤 문자열이 필요해. 한 글자가 여러 글자에 대응하는 경우도 처리해 줘.",
            "그리스어 단어를 대소문자 구분 없이 대조하려고 해요. 단어 끝의 시그마와 일반 시그마를 같은 글자로 취급하는 비교용 표기를 만들어 주세요.",
        ),
    ),
    (
        (
            "대기 번호가 문자열로 저장돼 있어. 정수로 읽었을 때 작은 번호부터 줄을 세워 줘.",
            "문자로 받은 건물 층수를 실제로 낮은 층부터 높은 층까지 정렬해 주세요.",
        ),
        (
            "회원 코드는 숫자로만 돼 있지만 글자로 취급해. 사전에서 찾는 순서대로 늘어놓아 줘.",
            "품번을 맨 왼쪽 글자부터 하나씩 비교해서 문자열 오름차순으로 정리해 주세요.",
        ),
    ),
    (
        (
            "잔액이 음수여도 항상 더 작은 정수 쪽으로 내려 줘. 이 금액은 얼마가 돼?",
            "시간축에 정수마다 눈금이 있어요. 원점 왼쪽에서도 주어진 시각을 넘지 않는 가장 가까운 정수 눈금을 찾아 주세요.",
        ),
        (
            "이동량에서 소수점 아래만 잘라 내 줘. 음수도 0에 가까워지는 방향이야.",
            "경도에 붙은 부호는 살리고 소수 부분을 떼어 내면 정수로 얼마인가요?",
        ),
    ),
    (
        (
            "주문 내역 한 줄을 항목별로 나눠 줘. 큰따옴표로 감싼 상품명 안의 쉼표는 이름의 일부야.",
            "주소록을 불러오려고 해요. 쉼표로 열을 나누되 큰따옴표 안의 내용은 한 칸에 담아 주세요.",
        ),
        (
            "태그 입력문에서 쉼표가 나올 때마다 무조건 끊어 줘. 따옴표도 그냥 글자로 남겨 둬.",
            "문자열 처리 과제예요. 큰따옴표 안팎을 구분하지 않고 모든 쉼표를 경계로 나눈 조각들을 보여 주세요.",
        ),
    ),
    (
        (
            "방문한 버스 정류장 번호를 처음 들른 순서로 적어 줘. 다시 간 곳은 빼고.",
            "신청자 번호가 여러 번 들어왔어요. 각 번호의 첫 신청만 남겨 접수 순서대로 보여 주세요.",
        ),
        (
            "출석한 학생의 번호를 중복 없이 작은 번호부터 정리해 줘.",
            "여러 지점에서 취급하는 상품 번호를 한데 모았어요. 같은 번호는 하나만 두고 오름차순으로 나열해 주세요.",
        ),
    ),
    (
        (
            "이 반 전원의 시험 점수야. 이 반 자체를 모집단으로 해서 표준편차를 계산해 줘.",
            "창고에 있는 상자를 빠짐없이 다 쟀어요. 상자 전체의 무게에 대한 모표준편차가 얼마인가요?",
        ),
        (
            "생산품 중 일부를 무작위로 골라 두께를 쟀어. 표본 표준편차를 구해 줘.",
            "통근 시간 자료로 표준편차를 계산해 주세요. 편차 제곱의 합을 나눌 때는 표본 수에서 하나를 뺀 값을 써 주세요.",
        ),
    ),
    (
        (
            "한글 자모를 가능한 한 완성된 음절로 합치는 방식으로 유니코드 정규화를 해 줘.",
            "외국 지명에 붙은 발음 기호를 기본 글자와 합칠 수 있으면 하나의 코드 포인트로 묶어 주세요. 유니코드의 정준 결합 규칙을 써 주세요.",
        ),
        (
            "한글 음절이 초성, 중성, 종성으로 풀어지도록 유니코드 정준 분해를 적용해 줘.",
            "프랑스어 단어에서 악센트 기호를 따로 세려고 해요. 한 글자로 합쳐진 문자를 기본 글자와 결합 기호로 나눠 주세요.",
        ),
    ),
)
