# 공개 도구 선택 과제의 분할 점검

## 왜 분할부터 확인했나

[BFCL의 공개 과제 설명](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/README.md)에서 Multiple은 도구 후보 여러 개 중 하나를 호출하는 문제다. 이번에 조사한 것은 [BFCL v4의 비실시간 Multiple 파일](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multiple.json)의 **문항 사이 중복**이다. 정답 파일은 사용하지 않는다. 공식 BFCL 점수도, 모델 평가도 아니다.

### 먼저 확인한 내용과 후속 점검의 구분

GitHub에서 위 버전의 함수 이름만 공백 제거와 소문자 변환 후 비교했다. 200문항 중 109문항은 다른 문항과 이름을 공유한다. 같은 이름의 도구가 등장하는 문항을 이어 보니 97개 묶음이 남으며 가장 큰 묶음에 95문항이 몰렸다. 이름이 같아도 다른 도구일 수 있으니 보수적인 분할 규칙이다. 이 수치는 가설을 세우기 전에 본 탐색 결과다.

이제 정답을 보지 않고 다음 사항을 검산한다.

1. 이 버전의 파일을 Git 객체 ID로 확인한다. 후보 수와 이름만 쓴 묶음 통계를 독립 코드로 재현한다.
2. 이름이 달라도 설명과 인수 스키마가 같거나 질문이 같으면 관련 문항을 하나로 묶는다. 공백과 대소문자를 정리하고 JSON 객체 키 순서를 무시한다. 인수 이름만 같거나 여러 도구의 인수가 모두 비어 있는 경우를 기능 중복으로 단정하지 않는다.
3. 문항을 개별로 균등 무작위 분할하여 100개를 학습용, 100개를 평가용으로 가정할 때 평가 쪽 몇 문항에서 학습 쪽에도 같은 이름이 있는지 기댓값을 계산한다. 문항 하나가 총 n개 중 평가 쪽에 속하고 이웃이 k개일 때, 모두 평가에 남을 확률은 C(n−1−k, 99−k) / C(n−1, 99)이다. k가 99보다 크면 이 확률은 0이다. 문항별로 1에서 이 확률을 뺀 뒤 1/2를 곱해 합한다. 이웃은 직접 공유한 문항만 센다.
4. 강화한 묶음을 자르지 않고 가장 큰 묶음과 나머지를 분리해 두 쪽의 크기와 중복 수를 보고한다. 공개 평가 자료에 학습할 권고가 아니다. 이후 평가한다면 공개 정답으로 조정하지 않고 별도 데이터로 학습한다. 가장 큰 묶음 하나를 여러 독립 반복으로 세지 않는다.

## 결과

[검산 원본](../research/results/rtm-preserve-504/bfcl-split.json)에는 문항 내용이나 정답을 넣지 않았다. 순서가 고정된 파일의 행 번호와 집계만으로 같은 두 묶음을 만들 수 있다.

| 확인한 항목 | 결과 |
|---|---|
| 후보 2개, 3개, 4개를 가진 문항 | 각각 79개, 85개, 36개 |
| 후보 등장 횟수와 서로 다른 이름 수 | 557회, 442개 |
| 서로 다른 설명·인수 구조와 서로 다른 질문 수 | 478개, 196개 |
| 다른 문항과 함수 이름을 공유하는 문항 | 109/200 |
| 무작위로 반씩 나눴을 때 학습 쪽과 후보 이름을 공유하는 평가 문항 기댓값 | 44.018/100 |
| 이름 기준 연결 성분과 세 기준 결합 후 연결 성분 | 각각 97개 |
| 결합 후 크기 | 95, 5, 3, 2, 2, 2, 나머지 91개는 하나씩 |
| 가장 큰 성분 95개와 나머지 105개 사이의 이름, 설명·인수 구조, 질문 중복 | 각 0개 |

**약 44개가 정답 유출이라는 뜻은 아니다.** 같은 이름이 오답 후보에만 있을 수도 있고, 같은 이름으로 서로 다른 기능을 구현할 수도 있다. 반대로, 유사한 설명을 다르게 표현하면 위 규칙으로는 중복을 찾지 못한다. 이번 결과는 문항 단위 무작위 분할에서 새로운 도구로 일반화했다고 주장하기 어렵다는 근거다. 공개된 자료이므로 사전학습 노출 여부도 확정할 수 없다.

평가는 200문항을 모두 보류하고 가장 큰 성분과 나머지에서 따로 보고한다. 같은 질문에서 여러 후보 순서와 표기를 만들더라도 한 표본으로 묶는다. [BFCL의 형식 민감도 연구](https://gorilla.cs.berkeley.edu/blogs/17_bfcl_v4_prompt_variation.html)를 참고한다. 후보 선택만 보면 [공식 호출·인수 채점](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html)과 구별한다. 원본 과제 자체에는 과거 도구 경험을 정정하는 상호작용이 없다.

## 재현

[공식 데이터 설명과 라이선스](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/README.md)를 확인할 수 있다. [분할 검산기](../research/evaluations/rtm_public_split.py)는 표준 라이브러리만 사용한다. 정답과 무관한 한 파일을 읽고 Git 파일 식별자를 검사한다. 서로 다른 두 git archive에서 재현했다.

```sh
export PYTHONPATH=research/evaluations:tests
python -S -m unittest test_rtm_public_split
curl -fsS 'https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multiple.json' |
  python -S research/evaluations/rtm_public_split.py |
  cmp - research/results/rtm-preserve-504/bfcl-split.json
```
