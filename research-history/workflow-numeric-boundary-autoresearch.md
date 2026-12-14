# 업무 도구 인자의 유니코드 숫자 경계

## 실행 429 사전 등록

업무 대화에서 승인된 ASCII 정수를 확인할 때, 유니코드 부호나 소수점, 자릿수 구분자가 붙은 숫자의 일부가 독립 정수로 오인될 수 있다. 네 언어의 정상 정수 8건과 혼합 표기 16건을 고정한다. 정상 정수는 그대로 반환하고 혼합 표기는 전체를 보류해야 한다. 같은 문자열 집합으로 기존 코드와 수정 코드를 대조한다. 실제 고객 대화의 오류 빈도는 이 시험으로 추정하지 않는다.

### 실행 429 결과

기존 추출기는 혼합 표기 16건 중 10건에서 숫자의 일부를 값으로 반환했다. 예를 들어 유니코드 마이너스가 붙은 음수의 숫자만 뽑았고, 좁은 공백으로 자릿수를 구분한 수의 첫 부분과 혼합 소수의 뒷부분을 각각 정수로 처리했다. 수정 후 혼합 표기 16건이 모두 보류됐고 정상 정수 8건의 값은 그대로 확인됐다. [기존 결과](../research/results/rtm-autoresearch-429-before.json) · [수정 결과](../research/results/rtm-autoresearch-429.json)

기존 검증 코드는 `4afde51d1980eaaadc4c35a7a17b42517a7eb8c3`, 수정 검증 코드는 `bdaf05c64a4007a5acec49da44c546f97714828c`다. 두 결과의 SHA-256은 각각 `733dce5b425b00fe37befa05eacb39ad3c4db9a360a41761e02020bd74fb3de8`와 `c4d0ab85a8d0712893d9dc186646b42243f96d5f82a118cebc3f26d9e22c7713`이다.

```sh
PYTHONPATH="$PWD:$PWD/research/runtime" python research/evaluations/rtm_workflow_number_boundaries.py
```
