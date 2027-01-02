"""Bilingual review requests and single-topic histories for six libraries."""

PAIRS = (
    (
        (
            "Check whether the sheet totals each column or each row and defer the shape check for the maximum.",
            "Defer checking whether the sheet totals each column or each row and inspect the shape of the maximum now.",
        ),
        (
            "최댓값을 구한 뒤 해당 축이 남는지는 나중에 보고 합계를 열별로 내는지 행별로 내는지 지금 확인해 주세요.",
            "최댓값을 구한 뒤 해당 축이 남는지 지금 확인하고 합계를 열별로 내는지 행별로 내는지는 나중에 봐 주세요.",
        ),
        (
            "Keeping the reduced dimension after a maximum can wait while we review the direction of summation.",
            "Review whether the maximum keeps the reduced dimension now and leave the direction of summation for later.",
        ),
        (
            "이번에는 열 방향과 행 방향 중 어느 쪽으로 합산하는지 살펴보고 최댓값 계산 시 차원 유지 여부는 다음에 다룹시다.",
            "열 방향과 행 방향 중 어느 쪽으로 합산하는지는 다음에 다루고 이번에는 최댓값 계산 시 차원 유지 여부를 살펴봅시다.",
        ),
    ),
    (
        (
            "Leave the bias correction for sample variance until tomorrow and check the numbers for descending order today.",
            "Check the bias correction for sample variance today and leave the descending sort check until tomorrow.",
        ),
        (
            "수치가 큰 값부터 정렬되는지 이번에 점검하고 표본 분산의 편향을 보정하는지는 다음 회의에서 다루죠.",
            "수치가 큰 값부터 정렬되는지는 다음 회의에서 다루고 표본 분산의 편향을 보정하는지 이번에 점검하죠.",
        ),
        (
            "Let's check that scores run from high to low and leave the variance bias correction for later.",
            "Let's leave the high to low sorting check for later and review the variance bias correction now.",
        ),
        (
            "분산을 구할 때 불편 추정량을 쓰는지는 잠시 보류하고 점수를 내림차순으로 나열하는지부터 살펴봐 주세요.",
            "분산을 구할 때 불편 추정량을 쓰는지부터 살펴보고 점수를 내림차순으로 나열하는지는 잠시 보류해 주세요.",
        ),
    ),
    (
        (
            "For this preview, inspect HTML escaping in variable values and save the final newline check for later.",
            "For this preview, set HTML escaping in variable values aside and check the final newline now.",
        ),
        (
            "변수에 담긴 HTML 태그를 이스케이프하는지 지금 확인하고 템플릿 끝의 줄바꿈이 남는지는 추후에 검토합시다.",
            "변수에 담긴 HTML 태그를 이스케이프하는지는 추후에 검토하고 템플릿 끝의 줄바꿈이 남는지 지금 확인합시다.",
        ),
        (
            "Schedule the trailing line break review for next week and look into escaping markup from placeholders today.",
            "Look into the trailing line break today and schedule the review of escaping markup from placeholders for next week.",
        ),
        (
            "양식 맨 끝의 개행 문자 처리는 다음 작업으로 남겨 두고 삽입한 값 안의 HTML 기호를 어떻게 변환하는지 점검해 주세요.",
            "양식 맨 끝의 개행 문자 처리를 점검하고 삽입한 값 안의 HTML 기호를 어떻게 변환하는지는 다음 작업으로 남겨 두세요.",
        ),
    ),
    (
        (
            "Put the flow style check for lists on hold and review alphabetical ordering of mapping keys.",
            "Review the flow style of lists now and put alphabetical ordering of mapping keys on hold.",
        ),
        (
            "목록을 대괄호 안에 이어 쓰는지는 뒤로 미루고 키가 알파벳순으로 출력되는지 이번에 봐 주세요.",
            "목록을 대괄호 안에 이어 쓰는지 이번에 보고 키가 알파벳순으로 출력되는지는 뒤로 미뤄 주세요.",
        ),
        (
            "Today's export review covers sorting keys by name and leaves inline list notation for a later pass.",
            "Today's export review leaves sorting keys by name for a later pass and covers inline list notation.",
        ),
        (
            "설정 파일에서 키를 사전순으로 정렬하는지 먼저 살펴보고 목록을 흐름 스타일로 저장하는 문제는 보류하겠습니다.",
            "설정 파일에서 키를 사전순으로 정렬하는 문제는 보류하고 목록을 흐름 스타일로 저장하는지 먼저 살펴보겠습니다.",
        ),
    ),
    (
        (
            "Inspect trailing zeros in normalized versions now and postpone the decision on prerelease eligibility.",
            "Postpone the inspection of trailing zeros in normalized versions and review prerelease eligibility now.",
        ),
        (
            "정식 출시 전 버전을 허용하는지는 다음에 검토하고 버전 표기를 정규화할 때 끝의 영을 제거하는지 확인해 주세요.",
            "정식 출시 전 버전을 허용하는지 확인하고 버전 표기를 정규화할 때 끝의 영을 제거하는지는 다음에 검토해 주세요.",
        ),
        (
            "Whether beta releases qualify is a follow-up question while trimming zero components from version endings needs review today.",
            "Whether beta releases qualify needs review today while trimming zero components from version endings is a follow-up question.",
        ),
        (
            "이번 배포에서는 버전 번호 끝의 불필요한 영을 생략하는지 점검하고 사전 출시판을 후보에 넣는지는 나중에 다룹시다.",
            "버전 번호 끝의 불필요한 영을 생략하는지는 나중에 다루고 이번 배포에서는 사전 출시판을 후보에 넣는지 점검합시다.",
        ),
    ),
    (
        (
            "Defer lowercase conversion during validation and check how the form handles spaces around the name.",
            "Check lowercase conversion during validation and defer the review of spaces around the name.",
        ),
        (
            "입력값 양쪽의 공백을 없애는지 오늘 확인하고 영문자를 소문자로 바꾸는지는 다음 점검 때 봅시다.",
            "입력값 양쪽의 공백을 없애는지는 다음 점검 때 보고 영문자를 소문자로 바꾸는지 오늘 확인합시다.",
        ),
        (
            "Please review trimming at both ends of a string and leave lowercasing by the validator for later.",
            "Please leave trimming at both ends of a string for later and review lowercasing by the validator.",
        ),
        (
            "검증 단계의 소문자 변환은 잠시 접어 두고 별명 앞뒤에 붙은 빈칸이 지워지는지 살펴봐 주세요.",
            "검증 단계의 소문자 변환을 살펴보고 별명 앞뒤에 붙은 빈칸이 지워지는지는 잠시 접어 두세요.",
        ),
    ),
)


PAST = (
    (
        (
            "We checked which way the totals ran across the attendance table.",
            "The analyst inspected the shape of the peak readings after taking a maximum.",
        ),
        (
            "The review asked whether the array was summed down columns or across rows.",
            "We tested whether a maximum retained the dimension it reduced.",
        ),
    ),
    (
        (
            "The ranking team checked whether the scores appeared in descending order.",
            "We looked for a bias correction in the variance of the sampled readings.",
        ),
        (
            "The earlier test examined whether sorting placed larger numbers ahead of smaller ones.",
            "The audit covered the use of an unbiased estimator for sample variance.",
        ),
    ),
    (
        (
            "We checked how the page template escaped tags in a visitor's signature.",
            "The editor inspected the line break at the very end of a rendered letter.",
        ),
        (
            "The rendering review asked whether HTML markup in variables was escaped.",
            "We tested whether the template engine retained a trailing newline.",
        ),
    ),
    (
        (
            "We examined the order of key names in an exported settings file.",
            "The editor checked how the writer laid out a list of destinations.",
        ),
        (
            "The earlier review concerned alphabetical sorting of mapping keys.",
            "The test asked whether lists were written using flow notation.",
        ),
    ),
    (
        (
            "The maintainer inspected the zeros at the end of a normalized release number.",
            "We reviewed whether a release candidate qualified for the allowed set.",
        ),
        (
            "The earlier ticket asked whether version normalization removed trailing zeros.",
            "We checked the policy on admitting prereleases during version selection.",
        ),
    ),
    (
        (
            "We inspected spaces on either side of a submitted display name.",
            "The form team checked whether a mixed case alias was converted to lowercase.",
        ),
        (
            "The audit examined whether validation stripped surrounding whitespace from strings.",
            "An earlier ticket covered conversion of letters to lowercase during validation.",
        ),
    ),
)
