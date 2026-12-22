# 고정한 기억 사용 기준이 새 질문에서도 통하는가

**Qwen의 이전 24점 개선은 새 시험에서 0점으로 줄었다. Gemma는 한 번도 기록을 고르지 않았다.** 두 모델에서 출처 신뢰도와 기록 판독의 신뢰도를 함께 고려하면 1,024점 만점에서 각각 1점이 올랐다. 두 시험 모두 사전에 정한 채택 기준에 미달했다.

[이전 시험](four-directions.md) · [재현 시험 등록](https://github.com/JDeun/relational-tool-memory/commit/08c488d0b1b21a7731e2893dca0fc3c2bf8fcc3a) · [새 문제와 가중치](https://github.com/JDeun/relational-tool-memory/commit/58d40c0c54b58f273da8280d682cee8a39f7cbe0) · [두 번째 시험 등록](https://github.com/JDeun/relational-tool-memory/commit/1ccb44b52903759def45d87b4ba2b693a1f38a7b) · [채점 전 선택 고정](https://github.com/JDeun/relational-tool-memory/commit/54e9d162d0efb8246bffe5a5cc775e3cfaf7971d)

## 어떤 상황에서 기억이 필요한가

한 요청에서 두 출처 중 하나를 따른다. 전표라면 표시된 값을 복사하면 된다. 함수라면 이전 실행과 확인 결과로 새 입력의 결과를 추론한다. 두 출처의 이름과 질문에서 요구한 이름을 따로 바꾼다. 전표의 값과 함수 결과가 우연히 같은 경우도 있다. **항상 복사하면 정확히 768점을 얻도록 구성된 시험**이다.

[새 위치·순서 연산](../research/evaluations/rtm_repair_memofrozen_order.py)과 [기타 연산](../research/evaluations/rtm_repair_memofrozen_other.py)을 각각 16쌍씩 실행했다. 이전 다섯 자료와 연산명과 입력이 겹치지 않는다. [한영 상황 16종과 가명 64개](../research/evaluations/rtm_repair_memofrozen_phrases.py)를 사용했다. 연산 쌍 하나당 언어, 함수 이름, 요청 이름, 전표 값, 실제 연산을 각각 두 가지로 바꿔 32개 조건을 만들었다. 통계 비교는 16개 상황을 단위로 한다.

Qwen3.5 0.8B Base와 Gemma 4 E2B에서 이전 네 모듈의 가중치를 복원했다. 모델은 지시문에서 요구한 이름을 두 표시로 판단한다. 함수 선언은 정해진 문법으로 읽는다. 이 둘로 함수가 필요할 확률을 추정한다. 기울기 네 개와 확률 기준 2/3를 다시 맞추지 않았다. 확률이 기준을 넘으면 기록을 쓰고, 그 이하면 전표를 따른다.

## 1,024개 조건에서의 결과

| 선택 방법 | Qwen | Gemma |
|---|---:|---:|
| 항상 전표 복사 | 768 | 768 |
| 모델이 고른 이름대로 출처를 정하고 내부 판독 | 734 | 688 |
| 기억을 같은 수만큼 무작위로 남긴 기대 점수 | 746.34 | 768 |
| 이전 신뢰도 기준과 네 방향 내부 판독 | **768** | **768** |
| 같은 기준과 기억 차단 | 744 | 768 |
| 같은 기준과 단일 방향 내부 | 774 | 768 |
| 같은 기준과 외부 쓰기 | 766 | 768 |
| 같은 기준과 학습형 직접 계산 | 766 | 768 |
| 같은 기준과 위치 코사인 | 774 | 768 |

기억 차단 대조는 기준을 넘긴 경우 기억 편집 전 모델의 두 보기 선호를 사용한다. 내부 판독은 편집으로 두 보기의 선호가 움직인 방향을 사용한다. 편집 이후 전체 로짓에서 고르면 Qwen 760점, Gemma 768점이다. 무작위 대조는 원래 이름을 따라 함수를 택한 경우에서 언어별로 같은 수만큼 남긴 기대치다.

Qwen이 기억을 고른 영어 45건 중 31건과 한국어 37건 중 22건에서 실제로 함수가 필요했다. 모델이 추정한 확률의 합은 각각 39.64와 29.61이었다. 전표 복사 대비 영어에서 2점을 얻고 한국어에서 2점을 잃었다. Gemma는 256번의 출처 판단에서 모두 전표를 골랐다. 한 판단을 전표 값 두 가지와 실제 연산 두 가지에 공통으로 사용하므로 전체 점수의 분모는 1,024다.

[주 정책](../research/evaluations/rtm_repair_memofrozen_policy.py) · [채점](../research/evaluations/rtm_repair_memofrozen_score.py) · [원본에서 독립 검산](../research/evaluations/rtm_repair_memofrozen_verify.py)

## 함수를 써야 한다고 알려 주면

| 함수 요청 512개만 평가 | Qwen | Gemma |
|---|---:|---:|
| 기억 차단 | 256 | 256 |
| 네 방향 내부 | 386 | 384 |
| 단일 방향 내부 | 392 | 392 |
| 학습형 직접 | 384 | 384 |
| 위치 코사인 | 384 | 384 |
| 과거 기록만 틀린 네 방향 내부 | 249 | 256 |
| 과거를 빼고 첫 확인만 사용 | 368 | 368 |
| 정정 후 네 방향 내부 | 386 | 384 |

과거가 정확하면 예측에 도움이 된다. 잘못된 과거를 그대로 반영하면 최근 확인만 쓸 때보다 크게 떨어진다. 이전 시험에서는 네 방향이 단일 방향을 양쪽에서 16점씩 앞섰지만 이번에는 각각 6점과 8점 뒤졌다. 출처까지 선택하는 주 시험에서 12개 비교 모두 문체 단위의 양측 부호 반전 검정과 Holm 보정 후 유의하지 않았다. 이 자료에서 내부 개입만의 우위를 확인할 수 없다.

## 출처와 판독의 신뢰도를 따로 쓰면

[별도 후보](../research/evaluations/rtm_repair_memocert_policy.py)는 이전 시험의 함수 조건에서 판독 점수 크기의 중앙값으로 두 집단을 만들었다. 연산 쌍 하나에 가중치 1을 배정하고 평균 정답률 75%인 8쌍 분량을 더해 추정치를 안정화했다. 출처가 함수일 확률과 그때 판독이 맞을 확률을 곱해 1/2을 넘을 때만 기억의 답을 채택했다. 모든 조건에서 판독을 먼저 계산해야 한다.

| 1,024개 조건 | Qwen | Gemma |
|---|---:|---:|
| 네 방향 내부 | 769 | 769 |
| 학습형 직접 | 767 | 769 |
| 위치 코사인 | 772 | 768 |
| 과거만 틀린 내부 | 723 | 769 |
| 정정 후 내부 | 769 | 769 |

Qwen은 334개, Gemma는 10개 조건에서 기억을 사용했다. 한국어에서는 둘 다 383/512점으로 복사보다 1점 낮았다. 정상 기록과 정정 후에는 모든 답이 일치했다. Qwen은 과거 기록이 틀렸을 때 출처 신뢰도만 사용한 724점보다 1점 낮았다. 판독 점수 크기만으로 과거 기록 오류를 걸러내기는 어려웠다.

[두 번째 채점](../research/evaluations/rtm_repair_memocert_score.py) · [독립 검산](../research/evaluations/rtm_repair_memocert_verify.py) · [연구 기록](../research-history/experience-trust-followup.md#r7524-고정-신뢰도와-판독의-선택을-보존)

## 측정 범위와 재현

실행 가능한 Python 함수로 만든 통제된 양자택일 문제다. 이 시험은 틀린 기록을 반대 규칙의 실제 응답으로 대체했고 정정 시에는 올바른 값을 공급했다. 시스템이 스스로 모든 잘못을 찾아냈다고 해석할 수 없다. 일반 문장 24개에서 기억을 끄고 실행한 전체 어휘 점수는 전후에 같았다. 실제 대화에서의 기억 차단 능력은 별도 검증이 필요하다.

기본 질문 두 표시와 출처 질문 두 표시를 모델별로 공유했다. [실행 코드](../research/evaluations/rtm_repair_memofrozen_run.py)는 모든 후보의 잠재 응답을 수집했다. Qwen은 126,568토큰, Gemma는 131,136토큰을 사용했다. 일반 문장 검사는 별도다. 직접 계산과 내부 쓰기에 같은 기록을 제공했다. 마지막 블록의 계산량은 방식마다 다르며 지연 시간 이득을 측정하지 않았다.

[저장된 결과의 재현 방법](repair-trust.md)을 따른다. 체크포인트와 비어 있는 출력 폴더 두 개를 지정하면 아래 마지막 두 명령으로 모델도 다시 실행할 수 있다.

```bash
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python -m unittest discover -s tests -p 'test_repair_memofrozen*.py'
python -m unittest discover -s tests -p 'test_repair_memocert*.py'
python research/evaluations/rtm_repair_memofrozen_run.py qwen "$QWEN_DIR" research/results "$NEW_QWEN"
python research/evaluations/rtm_repair_memofrozen_run.py gemma "$GEMMA_DIR" research/results "$NEW_GEMMA"
```
