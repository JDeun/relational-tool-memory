# 내부 기억은 어느 방향으로 예측을 바꾸는가

[연구 개요](../README.md) · [실험 원장](experience-trust-followup.md#r12331648-세-번의-갱신과-현재-신호의-한계) · [과거 확인의 효과](carry-memory.md)

한 도구의 동작이 바뀐 것처럼 보일 때는 실제 규칙이 달라졌을 수도 있고 검사 장치가 고장 났을 수도 있다. 이 실험에서 모델은 과거 경험을 반영해 **지금까지 한 번이라도 변화가 있었을 가능성**을 높이거나 낮추는 신호를 낸다. 변화가 일어났다가 이미 복귀한 경우도 포함한다.

이력마다 64개 요청을 처리하며 추가 확인을 8번 받는다. 16·32·48번째까지 관측한 증거로 다음 16건에 사용할 보정을 정한다. 다음 결정 때는 이전 보정만 지우고 관측은 보존한다. 세 백본은 동결한 상태에서 학습해 둔 내부 쓰기 행렬을 재사용한다. 쓰기를 제거하면 같은 관측을 쓰는 직접 계산으로 돌아간다. 내부 판독에 연산이 더 들기 때문에 결과를 계산 효율의 우위로 해석할 수 없다.

## 세 가지 검증

1. **크기 조절의 한계**를 계산했다. 64쌍의 개발 이력에서 정답을 미리 알고 세 모델 중 하나를 골라 그 신호를 줄이거나 끄고 만료 시점까지 정해도 Brier 오차 감소 상한은 0.000189였다. 같은 관측에는 같은 결정을 요구했다. 채택 기준 0.0005에 도달하려면 현재 신호의 범위를 벗어나야 한다. [연속 강도 상한](../research/results/rtm-autoresearch-1648-repeated-limit.json)
2. **방향과 크기를 분리**했다. 크기를 0.1까지 허용하면 Qwen의 원래 방향에서 사후 이득 상한은 0.000664, 반대 방향은 0.000242였다. 이번에는 정답을 보지 않고 크기를 0.1로 고정했다. Qwen의 평균 이득은 무보정 대비 0.000190, 주요 대조 30개 중 최선 대비 0.000153이었다. 두 구간에 0이 포함됐다. [방향의 한계](../research/results/rtm-autoresearch-1649-direction.json) · [고정 규칙 평가](../research/results/rtm-autoresearch-1651-sign.json)
3. **이력에 맞는 방향인지** 확인했다. 계열과 두 이력이 관측으로 구별되는 시점을 맞춘 층 안에서 세 시점의 신호를 통째로 섞었다. Qwen에서 원래 연결이 무작위 배정 평균보다 0.000298 좋았다. 20,000회 단측 꼬리 비율은 0.01015, 여섯 판독의 최대 차이를 고려하면 0.01720이었다. 이 수치는 앞선 전체 탐색과 개발 자료 재사용에 따른 선택 효과를 다루지 않는다. [재배정 결과](../research/results/rtm-autoresearch-1652-permutation.json)

## 다른 이력에서의 확인

[기존 이력 256개를 재사용한 평가](../research/results/rtm-autoresearch-1654-transfer.json)에서는 확인 일정이 달라졌다. 변화 시기는 기존과 비슷한 경우와 크게 달라진 경우로 분리했다. 출처가 맞는 각 64개 환경의 요청 4,096건을 비교했다. Brier는 낮을수록 좋다.

| 시기 | 내부 보정 제거 | Qwen 부호 유지 | Qwen 부호 반전 | 가장 좋은 대조 |
|---|---:|---:|---:|---:|
| 기존 | 0.170401 | 0.170739 | 0.170421 | 0.170269 |
| 변경 | 0.170695 | 0.171136 | 0.170605 | 0.169868 |

**이 부호 규칙은 기각했다.** 변화 시기가 달라진 조건에서는 Qwen의 부호를 그대로 쓰면 보정 제거 대비 오차가 0.000441 증가했다. 환경별 짝 재표집 95% 구간은 [0.000188, 0.000704]였다. OLMo와 Gemma에서도 두 시기 모두 보정 제거보다 평균 오차가 컸다. 과거에 공개한 자료를 다른 규칙으로 다시 분석했다. 신규 독립 확인이 필요하다.

[원래 예측과 비교한 결과 및 한계](experience-trust-followup.md#r1654-확인-일정과-시기를-바꾼-자료에서-부호-규칙-이전-결과)에서 실제 변경·검사 고장·복귀 구간을 구분했다.

## 이력에 맞는 방향을 골랐을까

[이력별 신호를 다시 섞은 결과](experience-trust-followup.md#r1655-방향을-다른-이력에-배정했을-때)에서 변화 시기를 바꾸자 Qwen의 오차 증가 0.000441 중 0.000213은 비슷한 조건의 이력 사이에서 방향을 무작위로 섞어도 남았다. 원래 이력에 연결하면 0.000228이 더 늘었다. 이력을 하나씩 빼고 계산해도 이 추가 손해는 남았다. 개발 자료에서 본 이력별 신호의 이점이 여기서는 재현되지 않았다.

## 더 잘 고르면 해결될까

[선택할 수 있는 최선의 결과](experience-trust-followup.md#r1656-부호를-누적해도-넘을-수-없는-범위)를 계산했다. 첫 16건은 그대로 두고 이후 16건마다 보정을 끄거나 양쪽 방향으로 적용한 세 예측을 섞는다. 정답을 미리 보고 이력마다 비중을 따로 골라도 변화 시기를 바꾼 자료에서 가장 좋은 직접 계산보다 오차가 0.000055 컸다. 이 제약 아래서는 방향 선택만 개선해도 부족하다.

## 새 관측으로 과거 판단을 평가하면 어떨까

[보정 유지 시간을 바꾼 결과](experience-trust-followup.md#r1657-확인-때만-바꿀-수-있는-판단의-상한)에서 추가 확인 때마다 방향을 다시 고를 수 있어도 변화 시기를 바꾼 자료의 개선 상한은 0.000107이었다. 네 요청마다 다시 선택해도 0.000219였다. 두 요청마다 선택할 때는 0.000532로, 처음으로 기준 0.0005보다 높아졌다. 정답을 보고 고를 때의 한계다.

[매 요청에서 판단을 다시 평가한 실험](experience-trust-followup.md#r1659-직전-판단을-새-관측으로-평가한-결과)은 발생 시점의 가정도 바꿨다. 직전 판독을 그대로 쓰거나 무시하거나 반대로 해석했을 때 이번 관측을 얼마나 잘 예측했을지 계산했다. 잘 맞힌 쪽의 비중을 높인 뒤 그 비중으로 이번 판독의 세 예측을 섞었다. 보정 전 상태에는 관측과 허용된 추가 확인만 축적한다.

Qwen의 비중을 고정한 경우와 비교하면 Brier가 기존 시기에 0.000019, 변경 시기에 0.000026 줄었다. 두 구간 모두 0을 포함했다. 같은 방법을 직접 선형 계산에 적용하면 평균 개선은 각각 0.000024, 0.000049였다. 세 백본 모두 각 시기의 가장 좋은 직접 계산보다 평균 오차가 컸다. 이 결과로 모델 내부의 고유한 이득을 확인할 수 없었다.

## 잘못된 판독을 스스로 찾아냈을까

[부호 오류를 주입한 결과](experience-trust-followup.md#r1661-신호-부호가-잠시-잘못-전달됐을-때의-결과)에서 17~40번째의 신호만 반대로 전달했다. 변화 시기를 바꾼 자료에서 Qwen의 오차 증가는 비중을 고정하면 0.000077, 새 관측으로 갱신하면 0.000101이었다. 두 방식의 손해 차이는 불확실했다. 잘못된 신호를 자동으로 가려 피해를 줄였다는 증거는 얻지 못했다.

41번째부터 올바른 과거 기록을 다시 제공하고 비중을 재계산하면 여섯 판독에서 이후 예측이 원래 값과 정확하게 일치했다. 이는 **정정한 뒤의 복원**을 보여 준다. 스스로 오류를 발견하는 과제는 남아 있다.

## 입력과 판독이 일치하는지 확인하면 어떨까

[같은 입력으로 판독을 근사한 시험](experience-trust-followup.md#r1663-부호-오류를-구별한-결과와-도구-오차)에서 Qwen은 신호가 뒤집힌 24건 동안 원래 예측과의 평균제곱 차이를 기존 시기 99.60%, 변경 시기 99.71% 줄였다. 이 수치는 **오류가 없던 예측에 얼마나 가까워졌는지**를 나타낸다. OLMo와 Gemma, 직접 계산 세 방식도 이 검사를 통과했다.

원래 판단이 틀렸다면 복원해도 정답을 맞히기 어렵다. 정상 자료에서 최선의 직접 대조보다 Qwen의 Brier는 기존 시기 0.000302 높고 변경 시기 0.000030 낮았다. 두 차이의 95% 구간 모두 0을 포함했다. 입력이나 기억 자체가 잘못됐다면 이 검사도 그 오류를 함께 받아들일 수 있다.

## 검증기도 같은 잘못된 이력을 읽으면 어떻게 될까

[다른 이력의 판독을 전달한 실험](experience-trust-followup.md#r1665-다른-이력을-읽었을-때의-실패-경계)에서 Qwen의 원래 예측과의 평균제곱 차이는 신호만 바뀌면 94.08%·96.31% 줄었다. 같은 조건에서 근사식만 쓰면 이 차이는 더 작았다. 신호와 검증기 입력이 함께 바뀌면 검증을 껐을 때와 거의 같은 오차가 남았다. 두 값의 일치만으로는 어느 이력에서 왔는지 보장할 수 없다.

## 받는 쪽에서 직접 확인하면 복구할 수 있을까

[수신자가 자기 관측으로 다시 검사한 결과](experience-trust-followup.md#r1667-수신자-관측을-활용한-잘못된-연결-검증-결과), Qwen은 잘못된 이력을 받았을 때 원래 예측과의 평균제곱 차이를 74.31%·80.17% 줄였다. 검사 입력까지 함께 바꾸면 감소 폭은 32.23%·−0.07%였다. 정상 이력을 보존하는 조건까지 두 시기 모두 통과한 모델은 OLMo뿐이었다. 세 모델 모두 도구 정답에 대한 채택 기준에는 미달했다.

## 점수 재현

저장소 루트의 연구용 Python 환경에서 실행한다. 세 모델의 기존 판독과 서명 응답을 읽으며 새로운 GPU 훈련이나 목표 실행은 필요하지 않다. 채점 전에 예측을 다시 만들고 저장본과 비교하려면 `python research/evaluations/rtm_trust_sign_rule.py`와 `python research/evaluations/rtm_trust_sign_transfer.py`를 실행한다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
replay_trust_result() {
  script=$1
  result=$2
  shift 2
  python "research/evaluations/rtm_trust_$script.py" "$@" > "$work/$result.json"
  cmp "$work/$result.json" "research/results/rtm-autoresearch-$result.json"
}
replay_trust_result repeated_limit 1648-repeated-limit
replay_trust_result signal_direction 1649-direction
replay_trust_result sign_rule_score 1651-sign e90c2cfa851c9c6b593a453227389ccb25254e081f11479ddbb4669d74a158d2
replay_trust_result sign_permutation 1652-permutation
replay_trust_result sign_transfer_score 1654-transfer 3542f1726092a40764e3160205ebbb42cd7724df3c00b444c0024d4b7f97e184
replay_trust_result sign_shuffle 1655-shuffle
replay_trust_result sign_ceiling 1656-ceiling
replay_trust_result sign_resets 1657-resets
python research/evaluations/rtm_trust_reliability.py
replay_trust_result reliability_score 1659-reliability f5391a376677448c711c96b223ef913cf0fad47c699ae5a985cd58d61bd162d1
python research/evaluations/rtm_trust_reliability_fault.py
replay_trust_result reliability_fault_score 1661-fault 519ee4e16acfbf7f9af4f540bd70ff6d8b799f862cba6d399c3caa65903c3fdb
python research/evaluations/rtm_trust_reliability_consistency.py
replay_trust_result reliability_consistency_score 1663-consistency ab75b9ed1ee922cb0c2ab61141c3350da1beafeaee3538588f85cebebb3e9d8a
python research/evaluations/rtm_trust_reliability_mismatch.py
replay_trust_result reliability_mismatch_score 1665-mismatch 8dcaf84107c6908aecd822098257320856de58f85e7ff79a421bf701fc8c2b33
python research/evaluations/rtm_trust_reliability_receiver.py
replay_trust_result reliability_receiver_score 1667-receiver 5e2be639233414fc693903f091713153594ef1c81cb4b047417f5b90fc7e2fb3
```
