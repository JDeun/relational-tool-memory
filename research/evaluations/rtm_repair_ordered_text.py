PAIRS = (
    (
        (
            "On the ferry map, check weighted shortest distances first and port in-degree later.",
            "On the ferry map, check weighted shortest distances later and port in-degree first.",
        ),
        (
            "웹 문서별로 들어오는 링크만 세는지는 나중에 보고 최단 경로에 링크 가중치를 쓰는지 먼저 확인하세요.",
            "웹 문서별로 들어오는 링크만 세는지 먼저 보고 최단 경로에 링크 가중치를 쓰는지는 나중에 확인하세요.",
        ),
        (
            "Postpone the check on incoming transfers per team and review weighted shortest paths between teams now.",
            "Check incoming transfers per team now and postpone the review of weighted shortest paths between teams.",
        ),
        (
            "전시실 사이의 최단 거리에 통로별 가중치를 반영하는지부터 점검하고 진입 차수 계산은 뒤로 미루죠.",
            "전시실 사이의 최단 거리에 통로별 가중치를 반영하는지는 뒤로 미루고 진입 차수 계산부터 점검하죠.",
        ),
    ),
    (
        (
            "For the author bio, test hard breaks from single newlines tomorrow and raw HTML support today.",
            "For the author bio, test hard breaks from single newlines today and raw HTML support tomorrow.",
        ),
        (
            "공연 대본에 HTML 태그를 직접 넣을 수 있는지 먼저 보고 일반 개행이 줄바꿈으로 표시되는지는 나중에 보세요.",
            "공연 대본에 HTML 태그를 직접 넣을 수 있는지는 나중에 보고 일반 개행이 줄바꿈으로 표시되는지 먼저 보세요.",
        ),
        (
            "Test raw HTML in the changelog now and defer the check on rendering ordinary newlines as hard breaks.",
            "Defer the raw HTML test in the changelog and check now whether ordinary newlines become hard breaks.",
        ),
        (
            "주소록에서 엔터 한 번으로 줄이 바뀌는지는 다음에 확인하고 HTML 허용 여부는 지금 살펴봅시다.",
            "주소록에서 엔터 한 번으로 줄이 바뀌는지는 지금 확인하고 HTML 허용 여부는 다음에 살펴봅시다.",
        ),
    ),
    (
        (
            "Test case sensitivity in brush names first and clamping of brush widths to the allowed range later.",
            "Test case sensitivity in brush names later and clamping of brush widths to the allowed range first.",
        ),
        (
            "자막 언어 선택에서 대소문자를 무시하는지 지금 보고 너무 작은 글자 크기를 최솟값으로 맞추는지는 나중에 확인해 주세요.",
            "자막 언어 선택에서 대소문자를 무시하는지는 나중에 보고 너무 작은 글자 크기를 최솟값으로 맞추는지 지금 확인해 주세요.",
        ),
        (
            "Leave the cap on player counts for later and check now whether arena choices ignore capitalization.",
            "Check the cap on player counts now and leave the capitalization check for arena choices until later.",
        ),
        (
            "회전 속도가 한도를 넘으면 상한값을 쓰는지는 내일 확인하고 팬 모드 이름의 대소문자 구분은 오늘 확인하죠.",
            "회전 속도가 한도를 넘으면 상한값을 쓰는지는 오늘 확인하고 팬 모드 이름의 대소문자 구분은 내일 확인하죠.",
        ),
    ),
    (
        (
            "Defer the check on album titles in track equality tests and verify now whether the title appears in repr.",
            "Check album titles in track equality tests now and defer verifying whether the title appears in repr.",
        ),
        (
            "식물 기록을 비교할 때 품종명까지 같아야 하는지는 보류하고 repr에 품종명이 나오는지부터 살펴보세요.",
            "식물 기록을 비교할 때 품종명까지 같아야 하는지부터 살펴보고 repr에 품종명이 나오는지는 보류하세요.",
        ),
        (
            "Inspect the aisle code in the shelf object's repr now and defer checking its role in equality tests.",
            "Defer inspecting the aisle code in the shelf object's repr and check its role in equality tests now.",
        ),
        (
            "사진 객체의 출력 표현에 촬영지가 보이는지 오늘 확인하고 동등성 비교에 촬영지를 쓰는지는 내일 봅시다.",
            "사진 객체의 출력 표현에 촬영지가 보이는지는 내일 확인하고 동등성 비교에 촬영지를 쓰는지 오늘 봅시다.",
        ),
    ),
    (
        (
            "In the code review panel, inspect line numbers now and inline styles in place of CSS classes later.",
            "In the code review panel, inspect line numbers later and inline styles in place of CSS classes now.",
        ),
        (
            "뉴스레터 코드에 스타일을 직접 넣는지는 뒤로 미루고 줄 번호가 보이는지 먼저 확인해 주세요.",
            "뉴스레터 코드에 스타일을 직접 넣는지 먼저 확인하고 줄 번호가 보이는지는 뒤로 미뤄 주세요.",
        ),
        (
            "For the contest archive, put the inline styling check on hold and test line numbering today.",
            "For the contest archive, test inline styling today and put the line numbering check on hold.",
        ),
        (
            "오류 보고서의 코드 옆에 행 번호를 붙이는지 먼저 보고 CSS 클래스 대신 인라인 스타일을 쓰는지는 다음에 점검하죠.",
            "오류 보고서의 코드 옆에 행 번호를 붙이는지는 다음에 보고 CSS 클래스 대신 인라인 스타일을 쓰는지 먼저 점검하죠.",
        ),
    ),
    (
        (
            "Review derivative evaluation in the animation editor tomorrow and expansion of products into polynomial terms today.",
            "Review derivative evaluation in the animation editor today and expansion of products into polynomial terms tomorrow.",
        ),
        (
            "면적 공식을 다항식으로 전개하는지부터 확인하고 미분식을 계산해 반환하는지는 잠시 미뤄 주세요.",
            "면적 공식을 다항식으로 전개하는지는 잠시 미루고 미분식을 계산해 반환하는지부터 확인해 주세요.",
        ),
        (
            "Test how the puzzle generator multiplies out factors now and save the derivative evaluation check for later.",
            "Save the check on multiplying out factors for later and test how the puzzle generator evaluates derivatives now.",
        ),
        (
            "곡선 분석 도구가 미분 결과를 바로 계산하는지는 나중에 보고 두 다항식의 곱을 전개하는지 지금 검토합시다.",
            "곡선 분석 도구가 미분 결과를 바로 계산하는지 지금 보고 두 다항식의 곱을 전개하는지는 나중에 검토합시다.",
        ),
    ),
)
