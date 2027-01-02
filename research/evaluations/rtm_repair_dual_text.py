"""Matched English and Korean tickets with earlier single-topic examples."""

PAIRS = (
    (
        (
            "Check whether a new key goes ahead of equal entries and defer the review of search bounds.",
            "Defer checking whether a new key goes ahead of equal entries and review the search bounds now.",
        ),
        (
            "지정한 구간 안에서만 찾는지는 나중에 보고 같은 값이 여럿일 때 어디에 끼워 넣는지 지금 확인해 주세요.",
            "지정한 구간 안에서만 찾는지 지금 확인하고 같은 값이 여럿일 때 어디에 끼워 넣는지는 나중에 봐 주세요.",
        ),
        (
            "Restricting the search to a slice can wait while we inspect insertion at the start of a tie.",
            "Inspect the restriction of the search to a slice now and leave insertion at the start of a tie for later.",
        ),
        (
            "동점자보다 앞에 새 참가자를 넣는지 이번에 점검하고 순위표 일부만 검색하는 기능은 다음 차례로 미뤄 주세요.",
            "동점자보다 앞에 새 참가자를 넣는지는 다음 차례로 미루고 순위표 일부만 검색하는 기능을 이번에 점검해 주세요.",
        ),
    ),
    (
        (
            "Leave the descending merge of two lists for later and check whether the largest values come out first.",
            "Check the descending merge of two lists now and leave the question of returning the largest values first for later.",
        ),
        (
            "최댓값부터 차례로 꺼내는지 먼저 살펴보고 두 목록을 내림차순으로 합치는 작업은 보류합시다.",
            "최댓값부터 차례로 꺼내는지는 보류하고 두 목록을 내림차순으로 합치는 작업을 먼저 살펴봅시다.",
        ),
        (
            "Today's review covers listing the highest scores first and postpones the descending merge of the scoreboards.",
            "Today's review postpones listing the highest scores first and covers the descending merge of the scoreboards.",
        ),
        (
            "두 순위표를 높은 점수부터 합치는 문제는 다음 회의로 넘기고 상위 점수를 큰 순서대로 반환하는지 확인해 주세요.",
            "두 순위표를 높은 점수부터 합치는 문제를 확인하고 상위 점수를 큰 순서대로 반환하는지는 다음 회의로 넘겨 주세요.",
        ),
    ),
    (
        (
            "Test little-endian integer storage today and put off checking the padding byte between fields.",
            "Put off testing little-endian integer storage and check the padding byte between fields today.",
        ),
        (
            "정수를 저장할 때 하위 바이트가 앞에 오는지 지금 검토하고 필드 사이에 패딩 바이트를 넣는지는 추후에 다룹시다.",
            "정수를 저장할 때 하위 바이트가 앞에 오는지는 추후에 다루고 필드 사이에 패딩 바이트를 넣는지 지금 검토합시다.",
        ),
        (
            "The spacer byte between fields belongs in a later review and the integer byte order needs attention now.",
            "The spacer byte between fields needs attention now and the integer byte order belongs in a later review.",
        ),
        (
            "레코드 항목 사이에 한 바이트를 비워 두는지는 잠시 미루고 정수의 바이트 순서부터 확인해 주세요.",
            "레코드 항목 사이에 한 바이트를 비워 두는지부터 확인하고 정수의 바이트 순서는 잠시 미뤄 주세요.",
        ),
    ),
    (
        (
            "Defer the maximum compression level check and inspect the archive for a gzip header.",
            "Check for the maximum compression level now and defer inspecting the archive for a gzip header.",
        ),
        (
            "압축 강도를 최대로 설정하는지는 다음 배포 때 보고 이번에는 압축 결과에 gzip 헤더가 붙는지 살펴봅시다.",
            "압축 강도를 최대로 설정하는지 이번에 살펴보고 압축 결과에 gzip 헤더가 붙는지는 다음 배포 때 봅시다.",
        ),
        (
            "Our immediate concern is the gzip wrapper on the compressed stream and the strongest compression setting can wait.",
            "The gzip wrapper on the compressed stream can wait and our immediate concern is the strongest compression setting.",
        ),
        (
            "오늘은 gzip 형식의 헤더를 쓰는지 점검하고 최고 압축 단계를 쓰는지는 나중에 확인해 주세요.",
            "gzip 형식의 헤더를 쓰는지는 나중에 확인하고 오늘은 최고 압축 단계를 쓰는지 점검해 주세요.",
        ),
    ),
    (
        (
            "Review self-closing tags for empty elements now and save the XML declaration check for tomorrow.",
            "Defer the review of self-closing tags for empty elements until tomorrow and check the XML declaration now.",
        ),
        (
            "문서 맨 앞에 XML 선언이 들어가는지는 보류하고 빈 요소의 태그를 그 자리에서 닫는지 확인해 주세요.",
            "문서 맨 앞에 XML 선언이 들어가는지 확인하고 빈 요소의 태그를 그 자리에서 닫는지는 보류해 주세요.",
        ),
        (
            "Postpone the XML declaration review and examine whether empty nodes get separate closing tags.",
            "Examine the XML declaration now and postpone checking whether empty nodes get separate closing tags.",
        ),
        (
            "빈 요소를 태그 하나로 표기하는지 이번에 살펴보고 XML 선언문 포함 여부는 다음 검토로 넘깁시다.",
            "빈 요소를 태그 하나로 표기하는지는 다음 검토로 넘기고 XML 선언문 포함 여부를 이번에 살펴봅시다.",
        ),
    ),
    (
        (
            "Removing the earliest matching value can wait while we check whether the array order is reversed.",
            "Check removal of the earliest matching value now and leave reversal of the array order for later.",
        ),
        (
            "배열의 원소 순서를 뒤집는지 지금 확인하고 중복된 값 중 맨 앞의 항목을 지우는지는 나중에 봐 주세요.",
            "배열의 원소 순서를 뒤집는지는 나중에 보고 중복된 값 중 맨 앞의 항목을 지우는지 지금 확인해 주세요.",
        ),
        (
            "Inspect the reversal of the readings now and defer checking which copy of a repeated value gets removed.",
            "Defer inspecting the reversal of the readings and check which copy of a repeated value gets removed now.",
        ),
        (
            "같은 값이 여러 번 나오면 가장 앞에 있는 값을 빼는지는 미루고 배열이 원래 순서의 역순이 되는지 점검합시다.",
            "같은 값이 여러 번 나오면 가장 앞에 있는 값을 빼는지 점검하고 배열이 원래 순서의 역순이 되는지는 미룹시다.",
        ),
    ),
)


PAST = (
    (
        (
            "We checked where a new booking went among bookings with the same date.",
            "We searched for a surname within a selected section of the directory.",
        ),
        (
            "The earlier test asked whether a matching key was inserted before its peers.",
            "The audit examined whether lookup stayed inside the requested list slice.",
        ),
    ),
    (
        (
            "We reviewed the order in which the leaderboard returned its highest scores.",
            "We checked the descending merge of the home and away rankings.",
        ),
        (
            "The earlier ticket asked whether selection returned the largest values first.",
            "The test examined whether merging sorted lists produced a descending sequence.",
        ),
    ),
    (
        (
            "We traced the byte order of an integer in a packed sensor record.",
            "We inspected the gap between the length field and the status field.",
        ),
        (
            "The audit asked whether the least significant byte of an integer came first.",
            "The earlier check concerned the presence of a padding byte between fields.",
        ),
    ),
    (
        (
            "We looked for a gzip header in an exported log archive.",
            "We checked whether the nightly compressor used its highest setting.",
        ),
        (
            "The format review examined whether the compressor added a gzip wrapper.",
            "The earlier test asked whether compression ran at maximum strength.",
        ),
    ),
    (
        (
            "We inspected how the catalog writer closed an empty subtitle element.",
            "We looked for an XML declaration at the start of a saved playlist.",
        ),
        (
            "The earlier ticket concerned self-closing syntax for elements without content.",
            "The export review checked whether the writer included an XML declaration.",
        ),
    ),
    (
        (
            "We inspected the order of stored readings after a reversal request.",
            "We checked which occurrence of a repeated temperature reading was removed.",
        ),
        (
            "The earlier audit tested whether the array values changed places from end to end.",
            "The deletion check asked whether the earliest occurrence of a matching value was removed.",
        ),
    ),
)
