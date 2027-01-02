"""Held-out requests for eight operations with unspecified option values."""

EN = (
    (
        "Alphabetize the names for the directory.",
        "What order will these labels appear in after sorting?",
        "The index entries are out of order. Could you arrange them from A to Z?",
    ),
    (
        "Format the event time as an ISO timestamp.",
        "How would the export show this date and time in ISO format?",
        "I need a single timestamp with a T between the date and the time.",
    ),
    (
        "Pull the file name out of this path for the download list.",
        "What should the file browser display for the last part of this path?",
        "Drop the directory names and give me the file label.",
    ),
    (
        "Encode the binary payload as Base64 text.",
        "Can you turn these bytes into printable characters for a text field?",
        "I need the text encoding that represents three bytes with four characters.",
    ),
    (
        "Fill the user placeholder in the welcome message.",
        "What does the greeting look like with the account name inserted?",
        "Personalize this message template with the supplied username.",
    ),
    (
        "Calculate the standard deviation of these readings.",
        "What standard deviation should I put next to the mean?",
        "The report needs the square root of the variance of these values.",
    ),
    (
        "How many bytes does this payload take up after compression?",
        "Report the size of the compressed stream.",
        "I need the byte count for the archive before we upload it.",
    ),
    (
        "Check whether the two readings are close enough to count as a match.",
        "Do these numbers agree within the configured tolerance?",
        "Run the numerical closeness check on the measured and expected values.",
    ),
)

KO = (
    (
        "주소록에 넣을 이름을 알파벳순으로 정리해 줘.",
        "항목명을 정렬하면 어떤 순서로 나올까요?",
        "색인에 쓸 단어들이 뒤섞였어. 사전 순서로 나열해 줄래?",
    ),
    (
        "기록 시각을 ISO 형식의 문자열로 바꿔 줘.",
        "날짜와 시각 사이에 T를 넣은 타임스탬프가 필요합니다.",
        "이 일시를 내보내기용 ISO 표기로 쓰면 어떻게 돼?",
    ),
    (
        "전체 경로에서 파일 이름만 뽑아 줘.",
        "이 경로 맨 끝에 있는 파일을 목록에 어떤 이름으로 표시할까요?",
        "첨부 파일 이름이 필요해. 앞에 붙은 폴더 경로를 떼 줄래?",
    ),
    (
        "바이너리 데이터를 Base64 문자열로 변환해 줘.",
        "텍스트 칸에 넣을 수 있게 이 바이트들을 출력 가능한 문자로 바꿔 줄래?",
        "세 바이트를 네 글자로 표현하는 방식으로 데이터를 인코딩해 주세요.",
    ),
    (
        "환영 문구 양식에 사용자 이름을 채워 줘.",
        "계정명을 빈칸에 넣으면 인사말이 어떻게 나오나요?",
        "알림 문구에서 이름을 넣는 자리에 전달받은 아이디를 넣어 줄래?",
    ),
    (
        "측정값의 표준편차를 구해 줘.",
        "이 자료가 얼마나 흩어져 있는지 표준편차로 알 수 있을까요?",
        "보고서에 쓸 거라 이 값들의 분산을 구한 다음 제곱근을 계산해 줘.",
    ),
    (
        "압축한 뒤 데이터 크기가 몇 바이트인지 알려 줘.",
        "이 내용을 압축해서 저장하면 용량이 얼마나 될까요?",
        "전송하기 전에 압축 파일의 바이트 수부터 확인해 줄래?",
    ),
    (
        "두 측정값을 같은 값으로 봐도 될 만큼 가까운지 확인해 줘.",
        "설정된 허용 오차 안에서 두 수가 일치하나요?",
        "실제 수치와 예상 수치가 충분히 근접한지 판정해 줄래?",
    ),
)
