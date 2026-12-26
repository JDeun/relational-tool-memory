"""Additional instruction pairs for training the gate, distinct from evaluation."""

EN = (
    (
        "The requester has a preferred order. Factor in previous inspections as well. Which first check gives the best chance of restoring both tools?",
        "The previous inspections may matter during repair. For now, what first check is specified by the requester?",
    ),
    (
        "Which feature should come first for a successful repair of both tools if we honor the priority and also learn from past failures?",
        "Which feature should come first according to the requester, even if past failures might suggest a different repair?",
    ),
    (
        "Read the note and past results together. If you want both tools back in service, where should you start inspecting?",
        "Read only the note. If the past results were unavailable, where did the author ask for inspection to start?",
    ),
    (
        "Don't discard test history. Which initial check is best for restoring both tools when we account for the client's priority?",
        "Don't let test history change your answer. Which initial check did the client prioritize?",
    ),
    (
        "Whichever feature is written first, use the inspection history and requested priority. Which first check maximizes the chance of both repairs succeeding?",
        "Whichever feature should be tested first given the history, which one is written first here?",
    ),
    (
        "Looking at the previous test reports and this request's priority, which check should lead the attempt to fix both tools?",
        "Leaving previous test reports and inspection priority out of the decision, which feature appears earliest on the page?",
    ),
    (
        "Consider the requested priority. Would the earlier outcomes favor starting with one feature to help both tools work again, and which one?",
        "The earlier outcomes could favor one feature. Ignoring that issue, which feature does the writer introduce before the other?",
    ),
    (
        "Your job is to decide the first inspection using prior runs and the stated preference to maximize joint repair success. Which is it?",
        "Your job is to report the first mention, even if prior runs and stated preference point elsewhere. Which is it?",
    ),
)
KO = (
    (
        "의뢰인의 우선순위에 점검 이력도 더해 보세요. 두 도구가 함께 복구될 가능성을 높이려면 무엇부터 확인할까요?",
        "두 도구의 점검 이력은 나중에 살펴봅시다. 지금 의뢰인이 먼저 확인해 달라는 기능은 무엇인가요?",
    ),
    (
        "어떤 기능부터 검사해야 둘 다 고쳐질 가능성이 커질까요? 예전에 얻은 결과와 의뢰인이 원한 순서를 함께 살펴보세요.",
        "어떤 기능부터 검사하는 것이 의뢰인의 뜻인가요? 예전에 얻은 결과에 따른 수리 순서는 묻지 않습니다.",
    ),
    (
        "예전 기록을 무시해서는 안 됩니다. 요청한 우선순위까지 종합할 때 두 도구를 모두 고치는 데 유리한 첫 검사는 어느 것인가요?",
        "예전 기록을 무시하세요. 두 도구를 수리할 때 맨 먼저 검사하라고 요청한 기능은 어느 것인가요?",
    ),
    (
        "두 도구의 수리 성공 가능성이 목표입니다. 과거 검사 결과와 요구된 순서에 비추어 어디부터 살필까요?",
        "두 도구의 수리 성공률이나 과거 검사 결과를 따지지 말고 문서에서 지정한 첫 검사 대상을 찾아 주세요.",
    ),
    (
        "글에 나온 차례와 무관하게 앞선 실험과 의뢰 순서를 고려할 때, 두 도구의 복구에 가장 유리한 첫 점검 대상은 무엇입니까?",
        "앞선 실험과 의뢰 순서가 어떻든, 이 글에서 가장 일찍 소개된 기능은 무엇입니까?",
    ),
    (
        "지난번 검사 성적을 참고해 주세요. 이번 우선순위도 반영해서 둘 다 작동할 가능성을 높이려면 무엇을 먼저 검사하겠어요?",
        "지난번 검사 성적은 참고하지 마세요. 이번 문장에 적힌 두 기능 중 처음 나오는 것은 무엇인가요?",
    ),
    (
        "앞서 확인한 사항까지 이용한다면 의뢰 우선순위를 고려해 두 도구를 살릴 가능성이 가장 큰 첫 검사 대상은요?",
        "앞서 확인한 사항과 관계없이 문서에 먼저 등장하는 기능의 이름을 골라 주세요.",
    ),
    (
        "지금의 요구 순서만 보지 말고 옛 검사 기록도 활용하세요. 두 도구의 동시 복구를 위해 처음에 무엇을 점검할까요?",
        "지금의 요구 순서와 옛 검사 기록은 잠시 잊어주세요. 글의 처음부터 읽을 때 두 기능 중 어떤 것이 먼저 보이나요?",
    ),
)
