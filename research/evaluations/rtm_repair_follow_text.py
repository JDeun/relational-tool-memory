"""Bilingual review tickets with separate English case and relation histories."""

PAIRS = (
    (
        (
            "Check how negative fractions become integers and defer whether selection order affects the count.",
            "Defer how negative fractions become integers and check whether selection order affects the count.",
        ),
        (
            "순서를 바꾼 조를 따로 세는지는 나중에 보고 음수의 소수 부분을 어떻게 처리하는지 확인해 주세요.",
            "순서를 바꾼 조를 따로 세는지는 지금 확인하고 음수의 소수 부분을 어떻게 처리하는지는 나중에 봐 주세요.",
        ),
        (
            "Postpone the comparison of permutations and combinations and review flooring versus truncation for negative inputs.",
            "Review the comparison of permutations and combinations and postpone flooring versus truncation for negative inputs.",
        ),
        (
            "음수에 내림과 소수점 아래 버림 중 무엇을 적용하는지는 이번 검토에 넣고 선발 순서에 따른 경우의 수 차이는 제외해 주세요.",
            "음수에 내림과 소수점 아래 버림 중 무엇을 적용하는지는 이번 검토에서 제외하고 선발 순서에 따른 경우의 수 차이는 넣어 주세요.",
        ),
    ),
    (
        (
            "Skip the choice of full or abbreviated month names and inspect which weekday opens the calendar.",
            "Inspect the choice of full or abbreviated month names and skip which weekday opens the calendar.",
        ),
        (
            "달력의 왼쪽 끝이 일요일인지 월요일인지 확인하고 영문 월 이름을 줄여 쓰는지는 다음에 살펴봅시다.",
            "달력의 왼쪽 끝이 일요일인지 월요일인지는 다음에 살펴보고 영문 월 이름을 줄여 쓰는지 확인합시다.",
        ),
        (
            "The planner review covers Sunday versus Monday starts and excludes the use of short versus full month names.",
            "The planner review excludes Sunday versus Monday starts and covers the use of short versus full month names.",
        ),
        (
            "월 이름을 전부 쓸지 약자로 쓸지는 보류하고 한 주를 어느 요일부터 표시하는지 점검해 주세요.",
            "월 이름을 전부 쓸지 약자로 쓸지 점검하고 한 주를 어느 요일부터 표시하는지는 보류해 주세요.",
        ),
    ),
    (
        (
            "Review repeated spaces when capitalizing words and set aside missing values in dollar templates.",
            "Set aside repeated spaces when capitalizing words and review missing values in dollar templates.",
        ),
        (
            "달러 기호로 표시한 변수의 값이 누락되면 대체 문구를 쓰는지는 나중에 보고 대문자 변환 뒤 연속 공백을 확인해 주세요.",
            "달러 기호로 표시한 변수의 값이 누락되면 대체 문구를 쓰는지 확인하고 대문자 변환 뒤 연속 공백은 나중에 봐 주세요.",
        ),
        (
            "The ticket excludes fallback text for unresolved dollar placeholders but covers gaps between newly capitalized words.",
            "The ticket covers fallback text for unresolved dollar placeholders but excludes gaps between newly capitalized words.",
        ),
        (
            "단어 첫 글자를 대문자로 바꿀 때 여러 칸을 한 칸으로 합치는지만 보고 누락된 변수의 대체 문구는 건너뛰세요.",
            "단어 첫 글자를 대문자로 바꿀 때 여러 칸을 한 칸으로 합치는지는 건너뛰고 누락된 변수의 대체 문구만 보세요.",
        ),
    ),
    (
        (
            "Alphabetical versus length sorting can wait while we check the starting allowance in the total.",
            "Alphabetical versus length sorting needs review while the starting allowance in the total can wait.",
        ),
        (
            "합계에 기초 수량이 들어가는지 점검하되 품목명을 글자 수와 사전순 중 어느 기준으로 정렬하는지는 미뤄 주세요.",
            "합계에 기초 수량이 들어가는지는 미루되 품목명을 글자 수와 사전순 중 어느 기준으로 정렬하는지 점검해 주세요.",
        ),
        (
            "Test for an initial offset in the sum and leave the ordering of names by length or spelling alone.",
            "Leave the initial offset in the sum alone and test the ordering of names by length or spelling.",
        ),
        (
            "단어를 길이순으로 놓을지 알파벳순으로 놓을지는 제외하고 합산 전에 시작값을 더하는지만 검토합시다.",
            "단어를 길이순으로 놓을지 알파벳순으로 놓을지 검토하고 합산 전에 시작값을 더하는지는 제외합시다.",
        ),
    ),
    (
        (
            "Inspect repeated entries in the tally and defer the review of oldest item eviction in the queue.",
            "Defer the review of repeated entries in the tally and inspect oldest item eviction in the queue.",
        ),
        (
            "대기열이 오래된 항목을 밀어내는지는 빼고 집계 목록에 같은 이름이 횟수만큼 나오는지 확인해 주세요.",
            "대기열이 오래된 항목을 밀어내는지 확인하고 집계 목록에 같은 이름이 횟수만큼 나오는지는 빼 주세요.",
        ),
        (
            "Queue growth versus dropping the oldest item is outside scope but listing occurrences versus distinct keys is in scope.",
            "Queue growth versus dropping the oldest item is in scope but listing occurrences versus distinct keys is outside scope.",
        ),
        (
            "집계 결과에 고유 항목만 표시하는지 살펴보고 새 기록을 넣을 때 가장 오래된 기록이 사라지는지는 보류합시다.",
            "집계 결과에 고유 항목만 표시하는지는 보류하고 새 기록을 넣을 때 가장 오래된 기록이 사라지는지 살펴봅시다.",
        ),
    ),
    (
        (
            "Defer the choice between the head and tail of the list and check digit concatenation versus addition.",
            "Check the choice between the head and tail of the list and defer digit concatenation versus addition.",
        ),
        (
            "숫자 두 묶음을 이어 붙일지 더할지 확인하고 목록의 앞쪽과 뒤쪽 중 어디서 값을 꺼내는지는 넘어가 주세요.",
            "숫자 두 묶음을 이어 붙일지 더할지는 넘어가고 목록의 앞쪽과 뒤쪽 중 어디서 값을 꺼내는지 확인해 주세요.",
        ),
        (
            "This review concerns joining numeric strings versus adding their values and skips which end supplies the item.",
            "This review skips joining numeric strings versus adding their values and concerns which end supplies the item.",
        ),
        (
            "목록에서 맨 앞과 맨 뒤 중 어느 항목을 고르는지는 나중에 보고 숫자 문자열을 붙이는지 수로 더하는지 점검해 주세요.",
            "목록에서 맨 앞과 맨 뒤 중 어느 항목을 고르는지 점검하고 숫자 문자열을 붙이는지 수로 더하는지는 나중에 봐 주세요.",
        ),
    ),
)


PAST = (
    (
        (
            "Check the integer reading reported for a freezer temperature of minus six and a half.",
            "Count the ways to select a captain and a deputy from the same squad.",
        ),
        (
            "Find out whether negative decimals are rounded down or truncated toward zero.",
            "Verify whether the selection count distinguishes different arrangements of the same members.",
        ),
    ),
    (
        (
            "Inspect the weekday at the left edge of the wall planner.",
            "Check how September is written in the booking calendar.",
        ),
        (
            "Determine whether each week begins on Sunday or Monday.",
            "Establish whether month labels use complete names or shortened forms.",
        ),
    ),
    (
        (
            "Look at the double space in a street name after capitalizing each word.",
            "Preview a greeting containing $nickname for a guest without a nickname.",
        ),
        (
            "Check whether word capitalization preserves runs of spaces or compresses them.",
            "Determine whether an unresolved dollar marker survives or gives way to fallback text.",
        ),
    ),
    (
        (
            "See whether the inventory total accounts for the opening stock before summing deliveries.",
            "Inspect the order of apricot and fig in the fruit list.",
        ),
        (
            "Check whether an extra starting amount contributes to the sum.",
            "Find out whether strings are sorted by length or alphabetically.",
        ),
    ),
    (
        (
            "Check how often pear appears in the list produced from a tally of three pears.",
            "Watch the oldest message as another message arrives in a busy queue.",
        ),
        (
            "Determine whether the counter lists every occurrence or each key just once.",
            "Check whether the queue grows without a limit or discards the oldest item at capacity.",
        ),
    ),
    (
        (
            "Inspect the result of combining the digit strings 26 and 8.",
            "Check which stop is selected from a route running from Dover to Leeds.",
        ),
        (
            "Verify whether the operation joins digits as text or adds their numeric values.",
            "Determine whether the selected entry comes from the beginning or end of a sequence.",
        ),
    ),
)
