# 과거 경험을 한 번 더 확인하면 언제 이득일까

**두 기록이 같은 답을 지지할 때 추가 확인을 생략하는 규칙은 새 문제에서도 비용 기준을 충족했다.** 다만 단순한 위치 코사인 계산도 기준을 충족했다. 모델 내부 반응을 반영하는 새 방식은 비중을 훈련 평균에 고정한 경우보다 점수가 낮았다.

[앞선 실험](episodic-feedback.md) · [구조 변경 사전 등록](https://github.com/JDeun/relational-tool-memory/commit/807fbf459165328ca5780c2bf477009f6408adb3) · [실행 자료](https://github.com/JDeun/relational-tool-memory/commit/18123b672ce393f2d2a08f0ef7ca64cc77dd3635) · [채점 전 고정한 선택](https://github.com/JDeun/relational-tool-memory/commit/eada3ed7fe8f93c0a47e43937c785b89d81de29f) · [실험 기록과 원본](../research-history/experience-trust-followup.md#r7555-중심화는-배율-포화를-해소했으나-고정-평균보다-낮았다)

## 두 번의 경험을 언제 다시 확인할까

도구를 서로 다른 입력으로 두 번 실행한 기록이 있다. 각 기록을 따로 볼 때 다음 실행의 후보 두 개 중 같은 답을 지지하면 추가 확인을 건너뛴다. 답이 다르거나 동점이 있으면 선호 차이가 더 큰 쪽의 입력을 다시 실행한다. 그 결과로 해당 기록을 바꾸고 두 기록을 함께 사용한다. 동률은 두 가능한 실행에 확률을 절반씩 준다.

이전 시험에서 훈련한 가중치와 생략 규칙을 고정했다. 이전 일곱 자료에 없던 [위치와 순서 연산](../research/evaluations/rtm_repair_memocenter_order.py) 16쌍과 [숫자와 텍스트 연산](../research/evaluations/rtm_repair_memocenter_other.py) 16쌍으로 새 문제를 만들었다. 실제 실행한 192개 응답을 수기 예상과 대조했다. 재실행할 수 있는 두 과거 입력의 128개 응답을 별도로 확인했다.

| 이전 가중치에서 생략 규칙의 효과 | Qwen3.5 0.8B Base | Gemma 4 E2B |
|---|---:|---:|
| 추가 확인 호출 절감 | 63.67% | 61.64% |
| 처음 두 번을 포함한 전체 호출 절감 | 21.22% | 20.55% |
| 항상 재확인 대비 정답률 변화, 재확인 무오류 | −0.28%p | −0.12%p |
| 항상 재확인 대비 정답률 변화, 독립 오류 10% | +0.79%p | +1.25%p |
| 항상 재확인 대비 정답률 변화, 절반은 이전 답 재사용 | +0.40%p | +0.62%p |
| 호출 수를 맞춘 무작위 생략 대비 변화, 독립 오류 10% | +1.34%p | +1.52%p |

두 모델에서 다시 확인할 필요가 적다는 결과가 [앞선 시험](episodic-feedback.md)과 일치했다. 사전에 허용한 무오류 반복 손실은 0.5%p다. 세 조건 모두 언어와 오류율에 따라 같은 평균 횟수만 무작위로 생략할 때보다 높았다. 위치 코사인도 전체 호출을 20.18% 줄이고 기준을 통과했다. 아래의 새 중심화 방식은 무오류 재실행에서 두 모델 모두 0.66%p를 잃어 기준에 미달했다.

**호출을 줄이기 전 기준은 항상 한 번 더 확인하는 같은 방법이다.** Gemma의 이전 방식에서는 최근 확인 한 건만 써도 60.17%였다. 독립 오류 10%에서 위 생략 규칙은 58.59%였다. 더 단순한 대조가 유리할 수 있다. 실제 지연이나 금전 비용은 측정하지 않았다.

[전이 기준](https://github.com/JDeun/relational-tool-memory/commit/5a6a024dc77b5d3efbbacc8f1ff3d261e7707d0b) · [정책](../research/evaluations/rtm_repair_memoskiptest_policy.py) · [채점](../research/evaluations/rtm_repair_memoskiptest_score.py) · [검산](../research/evaluations/rtm_repair_memoskiptest_verify.py)

## 질문마다 관계 기억의 비중을 바꾸면 더 잘 맞힐까

[이전 구조](episodic-feedback.md)는 개별 경험을 읽은 뒤 모델이 얼마나 변하는지 보고 공통 관계를 적용할 비중을 정한다. 정상 기록에서는 이 비중이 양끝에 고정되는 문제가 있었다. [이번 구조](../research/evaluations/rtm_repair_memocenter_layer.py)는 첫 반응의 절댓값에서 해당 행의 평균을 뺀다. 이 차이를 첫 반응의 제곱평균제곱근과 은닉 너비의 제곱근으로 나눈 뒤 선형층과 1 + tanh를 적용한다. 훈련은 이전 768행과 같은 초기 시드, AdamW 80회 갱신을 유지했다.

관계 신호가 있는 항 1,600개 중 배율이 0.01 이하 또는 1.99 이상인 항은 두 모델 모두 0개였다. 두 배율의 표준편차는 Qwen에서 0.459와 0.385, Gemma에서 0.386과 0.393이었다. 배율을 바꿀 수 있게 된 뒤 실제로 선택이 좋아졌는지 따로 비교했다.

| 정확한 두 기록을 준 함수 요청 512조건 | Qwen | Gemma |
|---|---:|---:|
| 새 중심화 방식 | **320** | **316** |
| 같은 어댑터에서 배율만 훈련 평균으로 고정 | 336 | 320 |
| 배율을 1로 고정 | 316 | 319 |
| 개별 경험 편집 벡터로 조절 | 316 | 348 |
| 출력 직전 외부에 더하기 | 328 | 320 |
| 학습형 직접 계산 | 332 | 312 |
| 이전 피드백 가중치 | 308 | 313 |
| 위치 코사인 | 288 | 288 |
| 기억 차단 | 256 | 256 |
| 새 방식의 최종 로짓으로 바로 선택 | 320 | 319 |

주 점수는 두 보기 순서를 모두 제시하고 편집이 선호를 움직인 방향으로 선택한 결과다. 동점은 0.5점이다. 기억 차단은 편집 전후 차이가 없으므로 모든 항목이 동점이다. 이 행은 일반 질의에서 베이스 모델의 정답률을 나타내지 않는다. 직접 계산은 관측과 최대 예산을 맞췄고 실제 연산은 더 적다.

훈련 평균에 고정한 경우와 비교해 Qwen은 선택이 달라진 16건을 모두 틀렸다. Gemma는 12건 중 4점을 더 얻고 8점을 잃었다. 과거 기록만 틀리면 주 점수는 각각 217, 223.5로 떨어졌다. 올바른 기록을 다시 제공하면 원래 로짓과 선택이 복원됐다. 정정할 값은 실험에서 제공했다.

출처를 고르는 과제까지 포함한 1,024조건에서는 Qwen이 762점, Gemma가 768점이었다. 전표를 항상 복사하면 768점이다. Gemma는 256번의 출처 판단에서 함수를 한 번도 선택하지 않았다.

[예측 고정](../research/evaluations/rtm_repair_memocenter_policy.py) · [채점](../research/evaluations/rtm_repair_memocenter_score.py) · [원본 검산](../research/evaluations/rtm_repair_memocenter_verify.py)

## 재확인한 값이 그대로일 때 더 믿어도 될까

두 기록 중 하나를 모든 방식에서 똑같이 한 번 더 실행했다. 어느 기록을 고를지는 위치 코사인으로 구한 단독 선호 차이의 절댓값으로 정했다. 재실행 전후의 응답이 같을 때만 해당 입력을 4 대 1로 우대했다. 우대는 개별 경험의 거리 가중치와 공통 관계의 평균에 함께 적용했다. 재실행 대상은 항상 새 응답으로 갱신했다.

| 재실행이 독립적으로 10% 틀릴 때 | Qwen | Gemma |
|---|---:|---:|
| 중심화한 내부 방식, 일치할 때만 우대 | 58.63% | 58.99% |
| 항상 동등한 비중 | 59.18% | 58.41% |
| 항상 재실행한 입력 우대 | 58.20% | 58.62% |
| 달라질 때만 우대 | 58.76% | 58.04% |
| 재실행하지 않은 다른 기록만 사용 | 59.20% | 59.69% |
| 재실행 없이 두 기록 사용 | 57.75% | 57.27% |
| 재실행 응답만 사용 | 57.26% | 58.05% |
| 학습형 직접 계산, 일치할 때만 우대 | 60.24% | 62.56% |

우대하는 입력을 바꾸면 네 관측 조합에 걸쳐 Qwen 28.91%, Gemma 25.39%의 선택이 바뀌었다. 일치할 때만 우대하는 효과는 두 모델에서 방향이 달랐다. 일치가 신뢰할 만한 독립 증거인지는 현재 관측만으로 결정할 수 없다.

[우대 기준](https://github.com/JDeun/relational-tool-memory/commit/bbee5e2073b33e89ead51965a5db69117ed9a2b3) · [관측별 선택](../research/evaluations/rtm_repair_memopriority_policy.py) · [채점](../research/evaluations/rtm_repair_memopriority_score.py) · [검산](../research/evaluations/rtm_repair_memopriority_verify.py)

## 범위와 재현 방법

- 세 분석은 같은 새 연산 32쌍과 [한영 질문 16쌍](../research/evaluations/rtm_repair_memocenter_phrases.py)을 공유한다. 512조건은 서로 독립인 512개의 문제가 아니다. 양측 부호 반전 검정의 단위는 16개 상황이다. 내부 조절, 재실행 우대, 생략 전이의 비교를 각각 16개, 22개, 12개씩 Holm 보정한 결과 보정 p값은 모두 1이었다. 호출 절약은 별도로 정한 비용과 성능 손실 기준으로 판단했다.
- 오류율은 두 과거 입력에 대해 (5%, 35%), (10%, 25%), (20%, 20%), (25%, 10%), (35%, 5%)를 같은 비중으로 평균했다. 반대 규칙의 실행값으로 오류를 모의했다. 재사용 조건은 절반이 기존 응답을 돌려주고 나머지 절반에서 10%가 틀린다. 실제 고객 요청에서 측정한 수치가 아니다.
- 모델별 64개 표시에서 전체 순전파와 마지막 블록 재계산의 로짓 차이가 최대 0.000041 이하였다. 60개 표시에서 편집 벡터가 0이 아니었다. 기억을 끈 일반 문장 24개에서 실험 전후 전체 어휘 로짓이 일치했다. 이 검사는 기억을 켠 자유 대화의 능력 보존을 검증하지 않는다.

[저장한 실험 재현](repair-trust.md) · [GB10 실행 코드](../research/evaluations/rtm_repair_memocenter_run.py)

저장소의 연구용 환경에서 아래 명령으로 테스트를 실행한다. 마지막 두 명령은 각 모델 경로와 별도의 빈 출력 폴더를 지정해 원본을 새로 생성할 때 사용한다.

```bash
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python -m unittest discover -s tests -p 'test_repair_memo*.py'
python research/evaluations/rtm_repair_memocenter_run.py qwen "$QWEN_DIR" research/results "$NEW_QWEN"
python research/evaluations/rtm_repair_memocenter_run.py gemma "$GEMMA_DIR" research/results "$NEW_GEMMA"
```
