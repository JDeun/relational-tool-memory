PAIRS = (
    (
        (
            "Check whether shortest route lengths use edge weights today and leave incoming degree counts for tomorrow.",
            "Leave the use of edge weights in shortest route lengths for tomorrow and check incoming degree counts today.",
        ),
        (
            "인용망에서 진입 차수만 세는지는 나중에 보고 최단 거리 산정에 가중치를 쓰는지 확인해 주세요.",
            "인용망에서 진입 차수만 세는지 확인하고 최단 거리 산정에 가중치를 쓰는지는 나중에 봐 주세요.",
        ),
        (
            "Postpone the in-degree check and verify how weights affect the shortest distance between hubs.",
            "Verify the in-degree calculation and postpone checking how weights affect the shortest distance between hubs.",
        ),
        (
            "배송망의 최단 거리에 가중치가 반영되는지 점검하고 차수를 셀 때 유입 간선만 포함하는지는 다음에 다루죠.",
            "배송망의 최단 거리에 가중치가 반영되는지는 다음에 다루고 차수를 셀 때 유입 간선만 포함하는지 점검하죠.",
        ),
    ),
    (
        (
            "Put hard breaks for single newlines on hold and review whether the editor allows raw HTML.",
            "Review hard breaks for single newlines now and put the editor's raw HTML policy on hold.",
        ),
        (
            "게시글에 HTML을 그대로 써도 되는지 오늘 확인하고 일반 개행의 강제 줄바꿈 처리는 내일 봅시다.",
            "게시글에 HTML을 그대로 써도 되는지는 내일 보고 일반 개행의 강제 줄바꿈 처리를 오늘 확인합시다.",
        ),
        (
            "For the wiki preview, inspect raw HTML support and postpone checking whether a newline forces a break.",
            "For the wiki preview, postpone the raw HTML check and inspect whether a newline forces a break.",
        ),
        (
            "댓글에서 엔터를 한 번 쳐도 줄이 바뀌는지는 미루고 HTML 태그를 허용하는지부터 살펴보세요.",
            "댓글에서 엔터를 한 번 쳐도 줄이 바뀌는지부터 살펴보고 HTML 태그 허용 여부는 미뤄 주세요.",
        ),
    ),
    (
        (
            "Test case sensitivity in format choices now and defer the integer clamping check.",
            "Defer the case sensitivity check for format choices and test integer clamping now.",
        ),
        (
            "모드 선택 시 대소문자를 무시하는지 확인하고 범위 밖 정수를 경계값으로 맞추는지는 보류합시다.",
            "모드 선택 시 대소문자를 무시하는지는 보류하고 범위 밖 정수를 경계값으로 맞추는지 확인합시다.",
        ),
        (
            "Clipping retry counts to the allowed limits can wait while we check case sensitivity in preset names.",
            "Check that retry counts are clipped to the allowed limits and leave case sensitivity in preset names for later.",
        ),
        (
            "초과 인원수를 상한값으로 고정하는지는 나중에 보고 등급 선택에서 대소문자를 구분하는지 검토해 주세요.",
            "초과 인원수를 상한값으로 고정하는지 검토하고 등급 선택에서 대소문자를 구분하는지는 나중에 봐 주세요.",
        ),
    ),
    (
        (
            "Defer checking whether the nickname affects equality and see if it appears in the profile's repr.",
            "Check whether the nickname affects equality now and review its appearance in the profile's repr later.",
        ),
        (
            "두 상품의 동등성 비교에 색상을 쓰는지는 뒤로 미루고 객체 표현에 색상이 보이는지 점검하세요.",
            "두 상품의 동등성 비교에 색상을 쓰는지 점검하고 객체 표현에 색상이 보이는지는 뒤로 미뤄 주세요.",
        ),
        (
            "Today's review covers the label in the object's repr and leaves its role in equality tests for next week.",
            "Leave the label in the object's repr for next week and review its role in equality tests today.",
        ),
        (
            "좌석 객체의 repr에 구역명이 나오는지 먼저 보고 같은 좌석인지 판단할 때 구역명을 쓰는지는 다음에 논의하죠.",
            "좌석 객체의 repr에 구역명이 나오는지는 다음에 논의하고 같은 좌석인지 판단할 때 구역명을 쓰는지 먼저 보죠.",
        ),
    ),
    (
        (
            "Check line numbering in the sample code now and postpone the review of inline styles versus CSS classes.",
            "Postpone checking line numbering in the sample code and review inline styles versus CSS classes now.",
        ),
        (
            "강의 자료에서 클래스 대신 태그에 스타일을 직접 쓰는지는 나중에 보고 코드 줄 번호가 표시되는지 확인해 주세요.",
            "강의 자료에서 클래스 대신 태그에 스타일을 직접 쓰는지 확인하고 코드 줄 번호가 표시되는지는 나중에 봐 주세요.",
        ),
        (
            "Set aside inline styling for the next export and check for line numbers in the tutorial today.",
            "Check inline styling in the tutorial today and set aside line numbers for the next export.",
        ),
        (
            "문서 예제에 행 번호를 붙이는지 이번에 검토하고 CSS 클래스와 인라인 스타일 중 무엇을 쓰는지는 미뤄 둡시다.",
            "문서 예제에 행 번호를 붙이는지는 미뤄 두고 CSS 클래스와 인라인 스타일 중 무엇을 쓰는지 이번에 검토합시다.",
        ),
    ),
    (
        (
            "Leave derivative evaluation for the next lesson and check whether the worksheet expands products into polynomials.",
            "Check derivative evaluation in the worksheet now and leave product expansion into polynomials for the next lesson.",
        ),
        (
            "수식 편집기가 곱을 다항식으로 전개하는지 살펴보고 미분 결과를 바로 계산해 주는지는 다음에 봅시다.",
            "수식 편집기가 곱을 다항식으로 전개하는지는 다음에 보고 미분 결과를 바로 계산해 주는지 살펴봅시다.",
        ),
        (
            "Review polynomial expansion of products before lunch and defer checking whether differentiation returns an evaluated expression.",
            "Defer reviewing polynomial expansion of products and check whether differentiation returns an evaluated expression before lunch.",
        ),
        (
            "풀이 화면에서 미분식을 계산해 보여 주는지는 보류하고 괄호끼리의 곱을 전개하는지 확인해 주세요.",
            "풀이 화면에서 미분식을 계산해 보여 주는지 확인하고 괄호끼리의 곱을 전개하는지는 보류해 주세요.",
        ),
    ),
)

PAST = (
    (
        (
            "We checked whether the shortest trip length accounted for travel times on the links.",
            "The analyst checked whether the station degree counted arrivals alone.",
        ),
        (
            "The routing audit covered the use of edge weights in shortest path lengths.",
            "We tested whether node degree was restricted to incoming edges.",
        ),
    ),
    (
        (
            "We reviewed whether authors could insert raw HTML into a notice.",
            "The editor checked whether a single newline forced a break in the poem.",
        ),
        (
            "An earlier ticket asked if the renderer accepted embedded HTML markup.",
            "The preview test covered conversion of ordinary newlines to hard breaks.",
        ),
    ),
    (
        (
            "We tried different capitalizations when selecting an export format.",
            "The team checked whether excess retry counts were capped at the upper limit.",
        ),
        (
            "The command review examined case insensitivity when matching a choice.",
            "We tested whether integers outside the range were clamped to the nearest boundary.",
        ),
    ),
    (
        (
            "We looked for the room label in the booking object's repr.",
            "The team checked whether the room label mattered when comparing bookings for equality.",
        ),
        (
            "The review covered inclusion of a field in the generated object representation.",
            "We examined whether the generated equality test compared that field.",
        ),
    ),
    (
        (
            "The editor checked for numbered lines beside the highlighted example.",
            "We inspected whether the exported snippet carried styles directly on its tags.",
        ),
        (
            "The formatter review covered line number display in HTML.",
            "We tested whether the formatter used inline styles in place of CSS classes.",
        ),
    ),
    (
        (
            "The tutor checked whether the worksheet multiplied out the factors.",
            "We looked for an evaluated derivative in the answer panel.",
        ),
        (
            "The algebra review examined expansion of a product into a polynomial.",
            "An earlier check asked whether differentiation was performed immediately.",
        ),
    ),
)
