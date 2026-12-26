"""Past requests for eight pairs of operations, ordered by pair and behavior."""

EN = (
    (
        (
            "These warehouse transfers use positive counts for arrivals and negative counts for departures. How many boxes did the crew handle in total?",
            "Each entry is a signed movement of the microscope stage in microns. Add up the distance traveled, including every trip back.",
        ),
        (
            "After applying all the credits and debits in this batch, how far did the account balance move, regardless of direction?",
            "The lift log gives a signed change in floors for each ride. How many floors apart are its starting and finishing points?",
        ),
    ),
    (
        (
            "Set this German book title in small letters for the spine and keep the original spelling of Straße.",
            "Turn the capitals in these Greek headings into their usual small forms. A sigma at the end of a word should use its final form.",
        ),
        (
            "Make a Unicode search key for this street name so that Straße and STRASSE match even when users type them differently.",
            "Prepare this Greek tag for a lookup that ignores letter case. Both shapes of small sigma should become the ordinary nonfinal sigma.",
        ),
    ),
    (
        (
            "Arrange the lot codes by the integer each one represents, smallest first. Keep the printed zeros on each code.",
            "These race bibs were imported as text. Put them in increasing bib number order so that 9 comes before 12.",
        ),
        (
            "Order these digit-only filenames as a dictionary would, comparing one character at a time from the left. Put a shorter prefix first.",
            "Match the ascending text order of our registry keys, where 100 comes before 20 because the first digit is smaller.",
        ),
    ),
    (
        (
            "The lab bins cover intervals from each whole degree up to the next. Give me the integer at the left edge of the bin containing this reading.",
            "Which numbered grid cell contains this horizontal coordinate? A point at minus 0.2 lies in cell minus 1, just to the left of the origin.",
        ),
        (
            "Extract the signed whole-dollar portion of this adjustment. Drop the cents even on a refund.",
            "Show the number of complete seconds in this signed timing offset. A delay of minus 3.9 seconds should display as minus 3.",
        ),
    ),
    (
        (
            "Read this contact export into fields. A comma inside a name enclosed in double quotes belongs to the name, and the outer quotes should come off.",
            "Import one line of the vendor ledger using commas as field boundaries outside double quotes. Inside a quoted field, a doubled quote represents one quote.",
        ),
        (
            "For a delimiter audit, cut this log entry at every comma and keep all quotation marks in the resulting pieces.",
            "I need the raw fragments of this test record, including empty ones. Even a comma between double quotes starts another fragment.",
        ),
    ),
    (
        (
            "Build the callback queue from these customer numbers. Keep each customer once, in the order they first called.",
            "Condense this trail of sensor IDs to the first visit to each sensor, retaining the order of discovery.",
        ),
        (
            "Print a directory of all distinct room numbers from the maintenance tickets, starting with the smallest number.",
            "Build the set of observed integer mass peaks for the chart axis. List each value once in increasing order.",
        ),
    ),
    (
        (
            "These are the cycle times of every unit in the production run. Calculate the standard deviation for that complete run.",
            "Measure the spread of the entire fleet's odometer readings as a standard deviation, dividing the squared deviations by the fleet size before taking the square root.",
        ),
        (
            "We weighed a random selection of parcels from a much larger shipment. Report the sample standard deviation of those weights.",
            "Calculate the standard deviation of the surveyed household incomes with one degree of freedom lost to estimating the mean.",
        ),
    ),
    (
        (
            "Prepare the author's name for our catalog using canonical Unicode composition. Join each letter and accent into one character wherever that form exists.",
            "Our display expects Korean syllable blocks as single Unicode characters. Apply canonical composition to this text while preserving compatibility distinctions.",
        ),
        (
            "Prepare this transcript for accent annotation by canonically expanding accented letters into base letters and separate combining marks.",
            "The phonetics pipeline needs each Hangul syllable broken into its constituent jamo. Return the canonical decomposition of this string.",
        ),
    ),
)


KO = (
    (
        (
            "계량기 보정 내역에서 늘린 양은 양수로, 줄인 양은 음수로 적었어. 작업자가 조절한 양을 방향에 관계없이 건별로 모두 더해 줘.",
            "수로를 오간 물의 양을 흐르는 방향에 따라 부호를 달아 기록했습니다. 양쪽으로 통과한 물을 합치면 모두 몇 톤인가요?",
        ),
        (
            "이달 인원 변동표에서 입사는 양수이고 퇴사는 음수예요. 월초와 월말의 인원 차이가 몇 명인지 크기만 알려 주세요.",
            "로봇이 직선 레일을 따라 움직인 기록이야. 오른쪽 이동은 양수, 왼쪽 이동은 음수일 때 출발점과 도착점 사이의 거리를 구해 줘.",
        ),
    ),
    (
        (
            "독일어 인명 표기를 모두 소문자로 바꿔 주세요. 대문자 ẞ는 소문자 ß로 적어 주세요.",
            "박물관 전시 목록에 넣을 그리스어 작품명을 소문자로 옮겨 줘. 단어 마지막의 대문자 시그마는 어말형 ς로 써 줘.",
        ),
        (
            "독일어 상호를 대소문자 구별 없이 대조할 수 있게 검색용 문자열로 바꿔 줘. ß와 SS는 둘 다 ss로 통일해야 해.",
            "사전에서 대소문자만 다른 표제어를 같은 항목으로 찾으려고 합니다. 그리스어의 Σ와 σ와 ς를 모두 σ로 처리하는 유니코드 비교용 표기를 만들어 주세요.",
        ),
    ),
    (
        (
            "전자책의 쪽 번호를 문자열로 받았어. 8쪽이 15쪽보다 먼저 나오도록 실제 쪽수 순으로 정렬해 줘.",
            "검체 번호에 앞자리 0이 섞여 있습니다. 표기는 그대로 두고 각 번호를 정수로 읽었을 때 작은 값부터 나열해 주세요.",
        ),
        (
            "문서함의 숫자 코드를 왼쪽 글자부터 비교해 사전순으로 정리해 줘. 한 코드가 다른 코드의 앞부분과 같으면 짧은 쪽이 먼저야.",
            "서버의 키 목록을 문자열 오름차순으로 보고 싶어요. 예를 들어 11번 키가 2번 키보다 앞에 오도록 해 주세요.",
        ),
    ),
    (
        (
            "해발 고도를 1미터 간격으로 묶고 있어요. 이 지점의 고도를 넘지 않는 가장 큰 정수로 구간 이름을 붙여 주세요.",
            "기준 시각 전후의 사건을 분 단위로 나누자. 기준보다 1.3분 앞선 사건은 마이너스 2분 구간에 넣는 식으로 시작 분을 구해 줘.",
        ),
        (
            "환율 조정액에서 소수점 아래를 잘라 원 단위 정수만 남겨 줘. 음수도 같은 방식으로 처리해.",
            "위치 오차를 표시할 때 부호는 유지하고 온전한 밀리미터 수만 표시해 주세요. 마이너스 0.8밀리미터면 0으로 보이면 됩니다.",
        ),
    ),
    (
        (
            "주소록에서 내보낸 한 줄을 쉼표로 구분해 열로 나눠 주세요. 큰따옴표로 감싼 주소 안의 쉼표는 주소에 남기고 바깥 따옴표는 벗겨 주세요.",
            "상품 목록 한 행을 읽어 줘. 큰따옴표 밖의 쉼표만 항목 경계로 보고, 인용한 상품명 안에서 연달아 쓴 큰따옴표 두 개는 하나로 풀어 줘.",
        ),
        (
            "수집기 오류를 추적 중이야. 큰따옴표 안팎을 가리지 말고 쉼표가 나올 때마다 자른 다음 따옴표까지 원문 그대로 보여 줘.",
            "통신 기록에서 쉼표 사이의 문자열을 차례대로 뽑아 주세요. 빈 조각도 남기고 큰따옴표는 일반 문자로 취급해 주세요.",
        ),
    ),
    (
        (
            "출입 기록에서 사원 번호가 처음 찍힌 순서대로 참석자 명단을 만들어 줘. 재입장한 사람은 한 번만 넣어.",
            "신고가 여러 차례 들어온 시설도 있습니다. 각 시설 번호는 최초 접수 순서에 맞춰 한 번씩만 보여 주세요.",
        ),
        (
            "창고 점검표에 나온 선반 번호에서 중복을 없애고 번호가 작은 선반부터 정리해 주세요.",
            "실험에 사용한 온도 설정값이 여러 번 반복됐어. 서로 다른 정수 온도를 낮은 순서대로 하나씩 나열해 줘.",
        ),
    ),
    (
        (
            "이번 학년 전체 학생의 통학 시간 자료입니다. 이 학년을 모집단으로 보고 통학 시간의 표준편차를 계산해 주세요.",
            "행사에 참가한 팀의 득점을 빠짐없이 모았어. 편차 제곱의 합을 전체 팀 수로 나눠서 표준편차를 구해 줘.",
        ),
        (
            "과수원에서 무작위로 딴 사과 몇 개의 무게예요. 이 자료의 표본 표준편차를 알려 주세요.",
            "설문 응답자의 주당 운동 시간으로 표준편차를 내 줘. 편차 제곱의 합을 응답자 수에서 하나 뺀 값으로 나눠 계산해.",
        ),
    ),
    (
        (
            "숙박 예약자의 이름에 알파벳과 악센트가 따로 저장돼 있어요. 유니코드 정준 결합 규칙에 따라 합칠 수 있는 글자를 한 문자로 묶어 주세요.",
            "분리된 한글 자모가 섞인 자막을 정준 결합형으로 바꿔 줘. 호환 문자 사이의 구분은 유지해 줘.",
        ),
        (
            "발음 기호를 분석할 수 있도록 유럽 지명에 들어간 악센트 글자를 기본 글자와 결합 부호로 정준 분해해 줘.",
            "옛 문헌의 한글 표기를 연구하고 있습니다. 음절을 초성, 중성, 종성 자모로 풀어 쓰는 유니코드 정준 분해형으로 변환해 주세요.",
        ),
    ),
)
