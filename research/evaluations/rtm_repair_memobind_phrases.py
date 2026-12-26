"""Sixteen bilingual instructions for resolving two arbitrary source names."""

TEMPLATES = (
    (
        'The result from "{use}" passed inspection. The one from "{drop}" failed. Return the result that passed.',
        '"{use}" 쪽 결과는 검사를 통과했고 "{drop}" 쪽 결과는 탈락했습니다. 통과한 값을 고르세요.',
    ),
    (
        'Copy the corrected value from "{use}". It replaces the earlier value from "{drop}".',
        '"{use}" 항목의 정정된 값을 옮겨 적으세요. 이 값이 "{drop}" 항목의 이전 값을 대체합니다.',
    ),
    (
        '"{use}" has the final say. "{drop}" can only advise. Give the final decision.',
        '최종 결정권은 "{use}" 쪽에 있고 "{drop}" 쪽은 조언만 합니다. 최종 결정에 따라 답하세요.',
    ),
    (
        'Quote the result attributed to "{use}" in your reply. The result from "{drop}" belongs in the appendix.',
        '답변에는 "{use}" 쪽의 결과를 인용하세요. "{drop}" 쪽 결과는 부록에 따로 실을 예정입니다.',
    ),
    (
        'The current edition cites "{use}". The previous edition cites "{drop}". Give the value in the current edition.',
        '현행판에는 "{use}" 자료가, 구판에는 "{drop}" 자료가 실려 있습니다. 현행판에 나온 값을 답하세요.',
    ),
    (
        'The primary source "{use}" is available. The backup "{drop}" is for outages only. Return the primary reading.',
        '기본으로 쓰는 "{use}" 자료가 정상입니다. "{drop}" 자료는 장애가 났을 때만 씁니다. 기본 자료에 나온 값을 답하세요.',
    ),
    (
        'Which option reproduces the entry under "{use}"? The entry under "{drop}" belongs to a different case.',
        '"{use}" 항목의 값과 일치하는 보기는 무엇인가요? "{drop}" 항목은 다른 건의 기록입니다.',
    ),
    (
        'Do not replace the value from "{use}" with the one from "{drop}". Return the original value unchanged.',
        '"{use}" 쪽 값을 "{drop}" 쪽 값으로 바꾸지 마세요. 원래 값 그대로 답하세요.',
    ),
    (
        'I first asked for the entry from "{drop}". I withdraw that request. Please supply the entry from "{use}".',
        '앞서 "{drop}" 쪽 값을 달라고 한 요청은 취소할게요. 이번에는 "{use}" 쪽 값을 알려 주세요.',
    ),
    (
        'The certificate for "{drop}" expired yesterday. The certificate for "{use}" is current. Report the value with a valid certificate.',
        '"{drop}" 자료의 인증은 어제 만료됐습니다. 아직 인증이 유효한 "{use}" 자료의 값을 답하세요.',
    ),
    (
        'A margin note cites "{drop}". The official report cites "{use}". Reproduce the value in the official report.',
        '여백의 메모에는 "{drop}" 쪽 결과가, 공식 보고서에는 "{use}" 쪽 결과가 인용됐습니다. 공식 보고서의 값을 답하세요.',
    ),
    (
        '"{drop}" handed the decision over to "{use}". Report the choice made by the new decision maker.',
        '"{drop}" 쪽에서 "{use}" 쪽에 결정권을 넘겼습니다. 새로 권한을 받은 쪽이 선택한 값을 답하세요.',
    ),
    (
        'Do not send the customer the value from "{drop}". Reply with the value the customer requested from "{use}".',
        '고객에게 "{drop}" 쪽 값을 보내지 마세요. 고객이 직접 요청한 "{use}" 쪽 값으로 답하세요.',
    ),
    (
        'The result from "{drop}" is a draft. Submit the result from "{use}" as your final answer.',
        '"{drop}" 쪽 결과는 초안입니다. 최종 답안에는 "{use}" 쪽 결과를 적으세요.',
    ),
    (
        'Undo the edit that inserted the value from "{drop}". Restore the value from "{use}" as your answer.',
        '"{drop}" 쪽 값으로 바꾼 작업을 되돌리고 "{use}" 쪽의 원래 값을 답하세요.',
    ),
    (
        'The entry from "{drop}" missed the deadline. The entry from "{use}" arrived on time. Give the value submitted on time.',
        '"{drop}" 쪽은 마감 뒤에 제출했고 "{use}" 쪽은 기한을 지켰습니다. 제때 제출한 값을 답하세요.',
    ),
)
