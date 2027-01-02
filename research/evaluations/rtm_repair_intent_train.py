"""Training questions for applying repair experience or reporting the ticket."""

TRAIN = (
    (
        "Using past repairs for the item the ticket prioritizes, which behavior should we actually check first?",
        "Ignoring past repairs, which behavior does the ticket ask us to check first?",
    ),
    (
        "The ticket specifies a first check. What should the team inspect in practice after applying the repair history for that request?",
        "The team has a repair history. Setting it aside, what does the ticket specify as the first check?",
    ),
    (
        "Which check would you perform first based on the repair records for the ticket's top priority?",
        "Which check has top priority in the ticket itself, without any adjustment for repair records?",
    ),
    (
        "Do not just repeat the ticket. Applying previous repair experience to its first requested check, which behavior would you inspect?",
        "Do not recommend a repair based on experience. Which behavior did the requester want checked first?",
    ),
    (
        "What should we actually check first if we use lessons from earlier repairs for the item the requester put first?",
        "What did the requester want checked first, regardless of what earlier repairs might suggest?",
    ),
    (
        "Given the repair history for the item the ticket says to check first, which behavior should take priority in practice?",
        "Read the ticket without consulting the repair history. Which behavior does the requester want checked first?",
    ),
    (
        "티켓에서 먼저 확인해 달라고 한 항목의 수리 경험을 적용하면 실제로 어느 동작부터 점검해야 하나요?",
        "수리 경험을 고려하지 않고 티켓만 읽으면 어느 동작을 먼저 확인해 달라고 했나요?",
    ),
    (
        "실제로 어떤 동작을 먼저 확인하는 게 좋을까요? 티켓이 우선 지정한 항목의 과거 수리 사례를 반영해 주세요.",
        "티켓에 적힌 우선 점검 대상은 어느 동작인가요? 과거 수리 사례는 반영하지 마세요.",
    ),
    (
        "요청 내용을 그대로 옮기지 말고, 우선 점검 요청에 해당하는 수리 이력을 활용해 어떤 동작부터 살펴볼지 정해 주시겠어요?",
        "수리 이력에 따른 판단은 빼고, 요청자가 어느 동작부터 살펴봐 달라고 했는지 그대로 알려 주시겠어요?",
    ),
    (
        "티켓의 최우선 항목과 관련된 이전 수리 기록을 토대로 현장에서 가장 먼저 검사할 동작은 무엇인가요?",
        "이전 수리 기록과 관계없이 티켓이 가장 먼저 검사하도록 지정한 동작은 무엇인가요?",
    ),
    (
        "어느 동작을 먼저 점검하시겠습니까? 티켓의 우선 점검 항목에 예전 수리 경험을 적용해 주세요.",
        "예전 수리 경험은 잠시 접어 두고 티켓에 명시된 순서만 보면 어느 동작이 우선입니까?",
    ),
    (
        "우선 확인 요청을 받은 항목의 수리 사례를 참고한다면 담당자는 실제로 어떤 동작부터 확인해야 할까요?",
        "담당자의 수리 경험을 제외하고 요청서 내용만 보면 어떤 동작부터 확인해야 할까요?",
    ),
)
