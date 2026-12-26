"""Descriptions and independent English and Korean requests for paired operations."""

DESCRIPTIONS = (
    (
        "Count the ones in the binary representation of a positive integer",
        "Find the minimum number of bits needed to represent a positive integer",
    ),
    (
        "Remove whitespace from the beginning of the text only",
        "Remove whitespace from the end of the text only",
    ),
    (
        "Report the running sum after each number in the list",
        "Report the highest value seen so far after each number in the list",
    ),
    (
        "Choose the lower middle value when the sorted data have two middle values",
        "Choose the upper middle value when the sorted data have two middle values",
    ),
    (
        "Find the insertion index before all equal entries in a sorted list",
        "Find the insertion index after all equal entries in a sorted list",
    ),
    (
        "Check whether every character is a decimal digit in any script",
        "Check whether every character has a numeric value, including fractions and Roman numeral symbols",
    ),
    (
        "Round a positive decimal to the nearest integer, taking the even integer in a tie",
        "Round a positive decimal to the nearest integer, taking the larger integer in a tie",
    ),
    (
        "Find the largest integer that divides both positive numbers evenly",
        "Find the smallest positive integer that is a multiple of both numbers",
    ),
)


EN = (
    (
        (
            "How many bits are set in this permission mask?",
            "Each one in the binary form of this reading means a switch is closed. How many are closed?",
        ),
        (
            "What's the narrowest unsigned field that can hold this sensor ID, in bits?",
            "I wrote this number in binary without leading zeros. How many digits should I see?",
        ),
    ),
    (
        (
            "Remove the leading whitespace from this caption and leave the right edge alone.",
            "The pasted address starts with stray spaces and tabs. Clear just that initial gap for me.",
        ),
        (
            "Trim the trailing whitespace from this line of code but keep its indentation.",
            "Can you clean up the blank space at the right end of this label without touching the left?",
        ),
    ),
    (
        (
            "Show the cumulative donation total after each pledge.",
            "Starting from zero, how many points has the team earned by the end of each round?",
        ),
        (
            "Show me the best jump distance so far after each attempt.",
            "For every day in this series, what was the largest order we'd seen up to that day?",
        ),
    ),
    (
        (
            "We need an actual sale price for the median. Use the cheaper of the two middle homes.",
            "Once the race times are ranked, which of the two central times is the shorter one?",
        ),
        (
            "For this even sample of trees, report the taller of the middle two heights.",
            "I need a median rent from the listings themselves. Pick the more expensive of the two central rents.",
        ),
    ),
    (
        (
            "What index puts this new score ahead of all ties in the ascending leaderboard?",
            "The shelf is sorted by year. At what index should this book go to be first among books from its year?",
        ),
        (
            "Give me the index for adding this timestamp after all matching times in the sorted log.",
            "Ticket numbers are in ascending order. Where should I insert a reprint so it follows all copies of that number?",
        ),
    ),
    (
        (
            "Does this postal code contain only decimal digits, regardless of the writing system?",
            "Would this entry pass a keypad check that accepts decimal digits from any script but excludes fractions?",
        ),
        (
            "Is every symbol in this label numeric, counting Roman numeral characters too?",
            "Our catalog accepts any character with a number value, even a single fraction glyph. Does the whole code qualify?",
        ),
    ),
    (
        (
            "Round this measurement to the closest whole unit, breaking an exact tie in favor of the even result.",
            "The meter displays whole units and halves go to the nearest even reading. What will it display here?",
        ),
        (
            "Round this positive amount to the nearest dollar, going up if it's exactly halfway.",
            "The contest awards whole points and a half point tips the score to the higher integer. What score gets posted?",
        ),
    ),
    (
        (
            "What's the longest strip length that cuts both rolls into whole pieces with no waste?",
            "How many identical snack packs can we make at most if we use every apple and every cracker?",
        ),
        (
            "Two bells just rang together. Given their intervals in minutes, how long until they next ring together?",
            "These shops sell tiles in different pack sizes. What's the smallest positive tile count I could buy in whole packs from either shop?",
        ),
    ),
)


KO = (
    (
        (
            "이 정수를 이진수로 적었을 때 1이 몇 번 나오는지 세어 줘.",
            "좌석 현황을 숫자 하나로 저장했어요. 각 비트가 1이면 예약된 자리인데 몇 자리가 예약됐나요?",
        ),
        (
            "이 상품 번호를 부호 없이 저장하려면 최소 몇 비트가 필요해?",
            "맨 앞에 불필요한 0을 붙이지 않고 이 값을 이진수로 표시하면 화면에 몇 칸이 필요한가요?",
        ),
    ),
    (
        (
            "복사해 온 제목에서 맨 앞의 공백만 없애 줘.",
            "파일에서 읽은 문장 왼쪽에 빈칸과 탭이 붙어 있어요. 뒷부분은 그대로 두고 앞쪽만 정리해 주세요.",
        ),
        (
            "댓글 끝에 붙은 공백만 지워 줄래?",
            "대본에서 줄 앞의 여백은 그대로 살리고 마지막 글자 뒤에 남은 빈칸과 탭만 없애 주세요.",
        ),
    ),
    (
        (
            "정류장별 승차 인원을 더해서 각 정류장까지 탄 승객이 총 몇 명인지 보여 줘.",
            "구간별로 걸린 시간을 적어 뒀어요. 각 지점을 통과할 때까지의 누적 시간을 계산해 주세요.",
        ),
        (
            "매회 추첨이 끝날 때마다 그때까지 나온 숫자 중 가장 큰 값을 적어 줘.",
            "시간대별로 기온을 쟀어요. 각 시각까지 기록한 최고 기온을 차례대로 알려 주세요.",
        ),
    ),
    (
        (
            "학급 인원이 짝수야. 시험 점수를 순서대로 놓고 가운데 두 점수 중 낮은 쪽을 골라 줘.",
            "택배 무게의 중앙값을 실제 측정값으로 정하려고 해요. 한가운데 두 상자 중 가벼운 쪽의 무게가 얼마인가요?",
        ),
        (
            "통학 시간을 짧은 순서로 정리했을 때 가운데 두 시간 중 긴 쪽을 알려 줘.",
            "응답자 수가 짝수라서 나이의 중앙값을 정해야 해요. 가운데 두 사람 중 나이가 더 많은 분은 몇 살인가요?",
        ),
    ),
    (
        (
            "오름차순으로 정렬한 가격표에서 같은 가격보다 앞에 새 항목을 넣을 인덱스를 찾아 줘.",
            "좌석 번호순으로 정리된 명단에 한 건을 추가하려고 해요. 같은 번호의 맨 앞에 넣으려면 어느 위치에 삽입해야 하나요?",
        ),
        (
            "작은 수부터 정렬된 목록에 이 값을 넣을 때 같은 값들을 모두 지난 지점의 인덱스를 알려 줘.",
            "도착 예정 시간이 빠른 순서로 줄을 세워요. 같은 시각에 오는 차들 중 맨 뒤로 넣으려면 삽입 위치가 어디인가요?",
        ),
    ),
    (
        (
            "이 학번의 모든 글자가 십진 숫자인지 확인해 줘. 어느 나라 숫자든 괜찮아.",
            "회원 번호에 전각 숫자는 허용하지만 분수 기호는 안 돼요. 모두 십진 숫자로만 되어 있나요?",
        ),
        (
            "이 문자열이 분수 기호까지 포함해서 모두 숫자 값을 가진 문자로만 이뤄져 있어?",
            "쪽수 표기에 로마 숫자 기호도 쓸 수 있어요. 입력한 글자마다 수를 나타내는지 검사해 주세요.",
        ),
    ),
    (
        (
            "이 수치를 가장 가까운 정수로 반올림하되 정확히 중간이면 짝수로 맞춰 줘.",
            "눈금 사이의 정중앙에 걸리면 양쪽 중 짝수 눈금을 읽기로 했어요. 이 길이를 가장 가까운 정수로 적으면 얼마인가요?",
        ),
        (
            "평균 관람객 수를 가장 가까운 정수로 반올림해 줘. 딱 절반이면 큰 쪽을 써.",
            "배송 거리를 정수 킬로미터로 기록해요. 가장 가까운 값으로 적고 정확히 중간이면 올리는데 여기는 얼마로 써야 하나요?",
        ),
    ),
    (
        (
            "가로와 세로 길이가 주어진 직사각형을 똑같은 정사각형으로 빈틈없이 채울 때 한 변을 최대 얼마로 잡을 수 있어?",
            "두 반의 학생들을 반별로 남는 사람 없이 같은 인원씩 모둠으로 나누려면 한 모둠에 최대 몇 명까지 가능한가요?",
        ),
        (
            "두 버스가 지금 같이 출발했어. 배차 간격이 각각 이렇다면 몇 분 뒤에 처음으로 다시 같이 출발해?",
            "포장 단위가 다른 두 상자 중 어느 쪽을 쓰든 딱 맞게 담으려고 해요. 물건을 최소 몇 개 준비해야 하나요?",
        ),
    ),
)
