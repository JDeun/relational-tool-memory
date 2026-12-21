"""Matched instructions for repair decisions and text-only checks."""

EN = (
    (
        "Given past check results and the priority in this request, which feature should we check first to give both tools the best chance of working after repair?",
        "Setting past check results aside and reading only this request, which feature does the requester want checked first?",
    ),
    (
        "Which feature should we inspect first to maximize the chance that both tools work after the fix, taking earlier test outcomes and the requested priority into account?",
        "Which feature has priority for inspection according to this request alone, without consulting earlier test outcomes?",
    ),
    (
        "Combine the requested check order with the results of previous checks. Which feature should we inspect first to give both tools the best chance of working after repair?",
        "Ignore previous check results and the requested check order. Which feature is named first in the text of this request?",
    ),
    (
        "To give both tools the best chance of working after the fix, which feature would you check first using the stated priority and what earlier checks found?",
        "Without weighing the stated priority or what earlier checks found, which feature do you encounter first when reading this request from the top?",
    ),
)

KO = (
    (
        "요청서의 우선순위와 과거 점검 결과를 고려해 주세요. 어느 기능부터 점검해야 수리 후 두 도구가 모두 작동할 가능성이 가장 높을까요?",
        "과거 점검 결과는 빼고 이 요청서만 읽으면 어느 기능부터 점검해 달라는 건가요?",
    ),
    (
        "수리한 뒤 두 도구가 모두 정상 작동할 확률을 최대한 높이려고 합니다. 이전 검사 결과와 의뢰인이 정한 우선순위를 종합하면 어떤 기능부터 살펴봐야 할까요?",
        "이전 검사 결과를 참고하지 않고 지금 받은 의뢰 내용만 보면 의뢰인이 우선 검사해 달라고 한 기능은 무엇인가요?",
    ),
    (
        "지난 점검에서 확인한 내용에 이번 요청의 우선순위까지 반영해 주세요. 어떤 기능부터 확인해야 수리 후 두 도구가 모두 잘 작동할 가능성이 가장 클까요?",
        "지난 점검 결과와 이번에 요청한 점검 순서는 고려하지 마세요. 이 글에서 먼저 언급한 기능은 무엇인가요?",
    ),
    (
        "수리 후 두 도구가 모두 제대로 작동할 확률을 최대한 높이려면 요청한 순서와 앞선 점검 결과를 바탕으로 어느 기능부터 검사해야 할까요?",
        "요청한 점검 순서나 앞선 점검 결과는 제쳐 두고, 이 글을 처음부터 읽을 때 가장 먼저 나오는 기능은 무엇인가요?",
    ),
)

NOVEL = (EN, KO)
