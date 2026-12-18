# 과거 경험과 현재 관계를 함께 읽으면 도구 예측이 좋아질까

Qwen3.5-0.8B-Base에서 도구의 규칙이 바뀐 경우와 검사 장치가 잘못된 경우를 구분하도록 마지막 어텐션에 두 값을 썼다. [기존 신호 전달 오류를 다룬 실험](sign-transfer.md)에 이어 이번에는 신호를 만드는 방식 자체를 바꿨다.

## 지금까지 확인한 범위

| 질문 | 관찰 | 해석 범위 |
| --- | --- | --- |
| 정정된 응답을 기억하면 더 나아질까? | [새 요청 16,384건](#정정-이력이-쌓이면-언제-확인-응답을-믿을까)에서 이전 내부 방식보다 두 시기 모두 Brier가 약 0.67~0.68% 줄었다. | 같은 정정 이력을 직접 계산한 대조와의 차이는 불확실했다. |
| 확인 시점만 잘 고르면 될까? | [한 번 조회하는 시험](#독립-시험에서도-시점을-더-잘-골랐을까)에서 시기 변경 후에는 정답을 미리 알아도 가능한 이득이 기준에 못 미쳤다. | 같은 최종 판독을 사용하는 한 번 조회에 한정된다. |
| 고장 가설을 계속 남겨 두면 어떨까? | [고장 가능성의 감소를 제한한 실험](#검사기가-고장-났을-가능성을-유지하면-어떨까)에서 고장 중 손해는 줄었고 전체 평균 오차는 커졌다. | 반복 사용한 개발 표본이다. 고장 여부는 채점에만 사용했다. |

아래에서 ‘상한’은 지정한 예측 후보와 표본에서 최적의 선택을 허용한 값이다. 미래 정답을 사용한 상한은 모델이 실제로 낸 점수와 구분한다. [재현 명령](#재현-방법)에서 결과 파일과 검산 순서를 확인할 수 있다.

## 어떻게 비교했나

1. 같은 이력에 대한 두 요약을 만든다. 첫 번째는 변화 시점을 과거 기록에서 추정한 분포이고 두 번째는 현재 증거를 반영했을 때 그 분포가 달라진 양이다. 두 요약은 관측을 공유한다.
2. 두 개의 8×8 행렬을 학습해 마지막 질문에서 `experience`와 `relation` 위치에 대한 어텐션 점수를 바꾼다. 기반 모델은 동결한다. 답으로 나올 네 단어의 점수를 읽어 정상, 규칙 변경, 검사 고장, 복귀에 대한 확률을 조정한다. 각 상태 안의 도구 성공 확률은 고정한다.
3. 같은 8,192개 훈련 예시로 각각 512회 갱신한다. [기존 16,384건의 기록](experience-trust-followup.md#r10441051-두-시점-분포의-독립-결과)을 재사용했다. 시기별로 출처가 맞는 4,096건이 주 평가이고 다른 출처의 4,096건은 잘못된 경험에 대한 검사다. **이미 여러 번 사용한 개발 자료다.** 새 독립 시험으로 세지 않는다.
4. Brier는 예측 확률과 실제 결과 차이의 제곱을 평균한 값으로 낮을수록 좋다. 채택하려면 두 시기에서 모든 대조보다 0.0005 이상 낮고, 환경 단위 재표집 95% 구간의 하한과 네 계열별 이득이 양수여야 한다. [구간별 보호 조건](experience-trust-followup.md#r16681670-네-가지-원인을-읽는-마지막-어텐션-쓰기-등록)도 적용한다.

## 경험을 쓴 위치가 실제로 필요했나

[R1670](../research/results/rtm-autoresearch-1670-attention.json)은 관계 쓰기를 켰을 때 네 단어의 점수가 얼마나 달라지는지 사용했다. 경험 쓰기만 끄면 평균 오차가 두 시기에서 각각 0.00000065, 0.00000060 줄었다. 두 차이의 95% 구간 모두 0을 포함했다. 관계 입력에도 과거 정보가 들어 있으므로 이 검사는 경험을 따로 쓴 위치의 추가 효과만 측정한다.

[정답을 전혀 사용하지 않은 계산](../research/results/rtm-autoresearch-1671-bound.json)으로도 이 고정된 예측 쌍에는 한계가 있다. 요청별로 RTM에 가장 유리한 정답을 부여해도 최대 이득은 각각 0.00001691, 0.00001316이다. 둘 다 채택 기준의 3.4%에 못 미친다.

## 양쪽이 함께 있을 때만 보정하면 어떻게 될까

[R1672](../research/results/rtm-autoresearch-1672-probe.json)부터는 두 위치에 모두 썼을 때의 효과에서 각 위치만 따로 썼을 때의 효과를 뺐다. 수식은 다음과 같다.

```text
F(경험, 관계) − F(경험, 0) − F(0, 관계) + F(0, 0)
```

어느 한쪽을 꺼도 이 값은 0이 된다. 이는 수식이 보장하는 성질이다. 이 결합이 유용한지는 원래 예측, 내부 계산을 간단한 식으로 근사한 방법, 같은 크기의 독립적인 직접 계산, 같은 연산량으로 단어 순서나 내부 연결을 바꾼 방법과 비교해 확인한다.

## 어떤 경우에 이득과 손해가 있었나

[R1674의 채점 결과](../research/results/rtm-autoresearch-1674-interaction.json)에서 같은 모델의 보정을 껐을 때보다 오차가 얼마나 줄었는지 표시했다. 양수는 개선이고 음수는 악화다. 괄호 안은 환경별 50,000회 재표집한 95% 구간이다.

| 상황 | 기존 시기 | 변화 시기를 옮긴 경우 |
|---|---:|---:|
| 실제 규칙 변경 중 | +0.002128 (−0.000262 ~ +0.005099) | +0.003191 (+0.001009 ~ +0.005667) |
| 검사 장치 고장 중 | −0.002269 (−0.004550 ~ −0.000125) | −0.002554 (−0.004882 ~ −0.000562) |
| 출처가 맞는 전체 요청 | −0.000069 (−0.000274 ~ +0.000139) | −0.000044 (−0.000277 ~ +0.000186) |

두 시기 모두 검사 고장 때 오차가 커졌다. 전체 평균 차이에는 불확실성이 있다. 같은 크기의 직접 계산과 비교해도 두 시기 각각 0.000037, 0.000157만큼 평균 오차가 더 컸다. [판독 시간](../research/results/rtm-autoresearch-1673-times.json)은 맥 CPU 네 스레드에서 16,384건 기준 내부 방식 7.47초, 직접 계산 0.00807초였다. 준비 시간과 도구 호출을 뺀 단일 측정이다. 이 후보는 채택하지 않았다.

두 위치를 모두 껐다가 같은 가중치로 다시 쓰면 [원래 예측이 복원](../research/results/rtm-autoresearch-1672-probe.json)됐다. 일반 입력 여섯 건에서 비활성 경로의 로짓도 그대로였다. 잘못된 경험을 스스로 발견하는 능력과 일반 대화 능력 보존은 이 검사만으로 판단할 수 없다.

## 원인 정답도 함께 가르쳤을 때

[R1675의 학습](../research/evaluations/rtm_trust_cause_states_fit.py)에서는 훈련 시점 8,192개 중 관측이 같은데 원인이 다른 470개에 두 원인의 확률을 반씩 부여했다. 나머지에는 실제 상태를 사용했다. 도구 예측과 네 상태 예측을 함께 학습했다. [R1676의 결과](../research/results/rtm-autoresearch-1676-states.json)에서 기존 시기에는 이전 모델보다 평균 상태 오차가 줄었지만 도구 오차가 커졌다. 변화 시점을 옮기면 두 지표가 반대로 움직였다. 상태 정답을 추가한 효과와 애매한 두 원인을 같은 확률로 가르친 효과가 모두 포함돼 있다.

## 어떤 판단을 모델에 맡길까

[R1678의 확인 일정 전이](../research/results/rtm-autoresearch-1678-schedules.json)에서는 기존의 64쌍을 사용했다. 첫 일정은 이상이 진행 중인지 확인할 시점을 고르고, 두 번째는 원인 구분에 유용한 시점을 고른다. 둘 다 여덟 번씩 확인했다. 같은 8,192건에 두 일정을 적용했으므로 표본 수는 8,192건이다.

[세 판단을 분리한 실험](../research/results/rtm-autoresearch-1680-factors.json)에서는 이상이 진행 중일 확률과 이미 복귀했을 확률은 원래 계산대로 두고, 진행 중인 이상이 실제 규칙 변경인지 검사 고장인지에 대한 판단만 모델로 보정했다.

| 검사 장치가 고장 났고 두 이력이 갈라진 시점 | 첫 일정 534건 | 두 번째 일정 596건 |
|---|---:|---:|
| 세 판단 모두 보정 시 무보정 대비 추가 오차 | 0.004940 | 0.003368 |
| 원인만 보정 시 무보정 대비 추가 오차 | 0.000563 | 0.000456 |
| 위 추가 오차의 감소율 | 88.6% | 86.5% |

이 비율은 **일부 구간의 추가 손해가 줄어든 비율**이다. 전체 도구 예측에서는 원인만 보정하면 무보정 대비 Brier가 0.000075, 0.000117 낮아졌다. 같은 크기의 직접 계산에서 원인만 보정할 때보다 0.000028, 0.000032 낮았다. 모두 95% 구간에 0이 포함되고 채택 기준인 0.0005에 미달했다. 검사 고장 구간에 남은 손해도 있어 이 후보를 채택하지 않았다. [세 판단의 기여도와 비교 전체](experience-trust-followup.md#r1680-어떤-판단이-검사-고장-손해를-키웠나)

## 다른 원인 배정에서도 개선됐나

[요청이 겹치지 않는 기존 기록 16,384건에 적용한 결과](../research/results/rtm-autoresearch-1682-transfer.json), 원인만 보정했을 때에도 실제 규칙이 바뀐 구간과 검사 고장 구간의 방향이 달랐다. 아래는 같은 관측으로 보정을 껐을 때보다 줄어든 Brier다. 양수면 개선이다.

| 구간 | 기존 시기 | 변화 시기를 옮긴 경우 |
|---|---:|---:|
| 실제 규칙 변경 중 | +0.004546 | +0.001967 |
| 검사 장치 고장 중 | −0.001576 | −0.003053 |
| 출처가 맞는 전체 요청 | +0.000084 | −0.000025 |

실제 규칙 변경에 대한 두 구간의 이득은 95% 재표집 하한도 양수였다. 전체 평균에서는 두 시기 모두 구간에 0이 포함됐다. 같은 크기 직접 계산에 비해 내부 방식은 각각 0.000002, 0.000014만큼 평균 오차가 더 컸다. 이 차이 역시 불확실했다. [58개 대조와 최종 판정](experience-trust-followup.md#r1682-원인만-보정한-전이-결과)에서 이번 후보를 기각했다.

## 원인만 바꾸도록 처음부터 학습하면 어떨까

[같은 훈련 자료에서 원인만 학습한 결과](../research/results/rtm-autoresearch-1684-conditional.json), 네 상태를 학습한 뒤 원인만 남기는 방식보다 검사 고장 중 도구 Brier가 두 시기 각각 0.000964, 0.000472 낮았다. 실제 규칙 변경 중에는 0.001461, 0.001006 높았다. 조건부 원인 판단은 평균적으로 나아졌지만 도구 예측은 두 시기 모두 평균 오차가 소폭 증가했다. [기존 자료를 재사용한 개발 비교](experience-trust-followup.md#r1684-원인만-학습한-결과)에서 이 후보는 채택하지 않았다.

## 모델은 언제 기존 판단을 바꿨나

[마지막 확인 한 건만 빼고 이력을 재생](../research/results/rtm-autoresearch-1686-last.json)해 그 답이 모델의 보정 방향을 지지할 때만 보정을 적용했다. 기존 16,384개 요청에서 내부 방식과 직접 계산은 똑같은 3,803건을 골랐다. 보정을 항상 쓸 때보다 두 시기 모두 평균 오차가 소폭 낮아졌지만 통계적 불확실성이 컸다.

[정답 없이 확인한 결과](../research/results/rtm-autoresearch-1687-scalar.json), 시간만으로 예상한 변화 확률과 실제 관측이 반영된 변화 확률 중 어느 쪽이 큰지만 비교해도 이번 내부 방식의 보정 방향과 적용 여부가 모든 요청에서 일치했다. 이 단순 규칙은 보정량을 정하지 않는다. 이 실험에서는 어떤 요청에 보정할지 고르는 능력을 내부 모델의 고유한 성과라고 볼 근거가 없다.

[입력의 수학적 분해와 반례](experience-trust-followup.md#r16881689-단순-규칙의-수학적-한계와-합성-입력-검사)도 확인했다. 합성 분포 1,320건에서 직접 계산은 28건이 반대 방향으로 움직였다. Qwen 내부 방식에서는 반례를 찾지 못했다. 이 결과는 이번 훈련과 입력 범위에 한정된다.

## 시간 기준을 빼고 원인에 관한 증거를 쓰면 어떨까

[두 원인을 절반씩 놓은 분포와 현재 분포의 차이를 쓴 실험](../research/results/rtm-autoresearch-1691-neutral.json)에서 예전 시간 기준과의 방향 일치율은 58.70%로 떨어졌다. 대신 기존 원인 판단의 확신을 낮추는 방향과 99.85% 일치했다. 양쪽이 처음부터 같은 확률인 경우를 제외해도 99.80%였다.

무보정과 비교하면 검사 고장 중 Brier는 0.000384와 0.000203 낮아졌다. 실제 규칙 변경 중에는 0.000523과 0.000650 높아졌다. [128개 방식과의 개발 비교](experience-trust-followup.md#r1691-중립-원인-입력의-이득과-손해)에서 채택 조건을 통과하지 못했다.

## 세 방식 중 하나를 고르면 충분할까

[정답을 미리 안다고 가정한 계산](../research/results/rtm-autoresearch-1692-limit.json)에서도 매번 무보정, 시간 입력, 중립 입력 중 가장 유리한 하나를 고르면 무보정 대비 최대 이득은 0.000365와 0.000232다. 같은 선택을 직접 계산에도 적용할 때 내부 방식의 최대 추가 이득은 0.000095와 0.000071이다. 두 조건에서 모두 기준 0.0005에 미달한다. 이 한계는 해당 자료와 세 가지 고정 예측에만 적용된다.

[가장 최근 확인에 따라 실제로 골랐을 때](experience-trust-followup.md#r1694-마지막-확인으로-고르는-방식의-결과) 규칙 변경 중에는 오차가 줄었고 검사 고장 중에는 평균 오차가 늘었다. 같은 선택을 한 직접 계산 대비 이득은 −0.000006와 +0.000001로 두 구간 모두 0을 포함했다. 이 세 값 중 하나를 고르는 탐색은 여기서 끝냈다.

## 최근 확인 결과를 모델에 직접 쓰면 어떨까

마지막 확인 응답 한 건을 가렸을 때의 분포와 그 응답으로 달라진 양을 모델 내부에 썼다. [확인의 영향이 있었던 개발 요청 12,442건](experience-trust-followup.md#r1697-최근-확인의-효과를-쓰면-어느-쪽으로-움직이나) 중 Qwen은 98.71%에서 확인의 영향과 반대 방향으로 보정했다. 직접 계산도 99.02%에서 같은 경향을 보였다. 한 응답이 여러 후속 요청에서 쓰일 수 있다.

[무보정 대비 결과](../research/results/rtm-autoresearch-1697-reply.json)에서 검사 고장 중 평균 오차가 0.000325와 0.000290 줄었고 실제 변경 중에는 0.000635와 0.000800 늘었다. 같은 입력을 쓴 직접 계산과 비교하면 전체 오차 감소는 +0.000005와 −0.000009다. 두 95% 구간에 모두 0이 들어가며 채택하지 않았다.

## 후속 관측으로 최근 확인을 재평가하면 어떨까

최근 확인을 포함한 이력과 그 응답 한 건만 가린 이력에서 다음 관측을 각각 얼마나 잘 예측했는지 비교했다. 가린 쪽이 앞설 때만 Qwen의 보정을 켰다. [두 시기에서 579건과 549건](experience-trust-followup.md#r1700-후속-관측이-최근-확인과-어긋날-때만-보정한-결과)에 해당했다. 각 시기 출처가 맞는 4,096건이 기준이다.

항상 보정했을 때보다 실제 변경 중 손해가 줄었지만 검사 고장 중 이득도 줄었다. 무보정 대비 평균 오차가 0.000002와 0.000022 커졌다. 같은 조건으로 직접 계산하면 내부 방식이 평균 0.000008과 0.000011 낮았고 두 구간 모두 0을 포함했다. [채택하지 않았다](../research/results/rtm-autoresearch-1700-evidence.json).

## 약화할 비율을 학습하면 어떨까

[정답을 미리 안다고 가정한 상한](experience-trust-followup.md#r1701-고정-보정-강도의-한계와-응답-자체를-약화할-여지)을 계산했다. 기존 모델이 낸 보정의 강도만 줄이면 무보정 대비 최대 이득은 0.000110과 0.000122였다. 원래 확인 응답이 원인 판단에 미친 영향을 요청마다 줄일 수 있다면 상한은 0.001169와 0.001281이었다. 이 두 번째 방식을 학습했다.

[실제 비교](experience-trust-followup.md#r1703-학습한-약화-비율과-도구-예측-결과)에서 평균 약화율은 1.42%와 1.98%였다. 보정을 끈 경우보다 전체 오차가 0.000033과 0.000125 낮았다. 같은 입력의 직접 계산 대비 이득은 0.000019와 0.000002였고 두 구간이 모두 0을 포함했다. 실제 규칙 변경 중에는 무보정 대비 두 시기 모두 오차가 커졌다. 따라서 [이 후보를 채택하지 않았다](../research/results/rtm-autoresearch-1703-discount.json).

## 잘못 전달된 응답을 더 의심했을까

다른 개발 이력 256개를 골라 같은 확인 결과를 그대로 전달했을 때와 한 비트가 뒤집혔을 때를 비교했다. 다음 확인에서 원본을 복구했다. 실제 도구 기록 위에 만든 가상 전달 오류다.

- [원래 방식](experience-trust-followup.md#r1706-전달된-확인을-뒤집었을-때의-반응과-예측)은 두 응답이 모두 판단을 바꾼 쌍 중 90.12%와 92.07%에서 반전 응답을 더 약화했다.
- [관측으로 직접 계산한 가중치](experience-trust-followup.md#r1709-약화-순서의-단순한-설명)도 91.94%와 92.61%에서 반전 쪽이 더 작았다. 어댑터와 97.29%, 98.83%에서 같은 순서였다. 이 수치는 응답 두 가지를 비교한 비율이다. 한 번만 받은 응답의 오류 검출 정확도는 알 수 없다.
- [같은 약화율을 도구 예측 전체에 적용하자](experience-trust-followup.md#r1708-같은-약화율을-전체-예측에-적용한-결과) 반전 상태에서 무보정 대비 Brier가 0.004201과 0.003683 낮아졌다. 같은 입력의 직접 학습 대조 대비 0.000292와 0.000303으로 기준 0.0005에 미달했다. 응답을 아예 가린 방법과 내부 연결을 순환시킨 대조는 평균 오차가 더 작았다.

## 정정 이력이 쌓이면 언제 확인 응답을 믿을까

[오류율을 바꾼 개발 평가](../research/results/rtm-autoresearch-1711-noise.json)에서는 응답이 25% 뒤집힐 때 기존 내부 방식의 오차가 같은 오류율을 알려준 직접 계산보다 두 시기 각각 0.002340과 0.001459 컸다. 실제 오류율을 아는 조건은 참고용이다.

다음 확인이 오면 이전 답이 잘못 전달됐는지 안다고 가정했다. 이력마다 오류율이 1% 또는 25%일 가능성을 반반으로 두고, 정정된 횟수와 그중 잘못 전달된 횟수로 두 가능성을 갱신했다. 현재 답의 진위나 도구 예측 정답은 알려주지 않았다. [개발 결과](../research/results/rtm-autoresearch-1715-adjust.json)에서는 이 계산에 Qwen의 내부 보정을 더하면 한 시기에는 오차가 커지고 다른 시기에는 작아졌다.

[새 시험의 예측](../research/results/rtm-autoresearch-1724-commitment.json)은 도구 결과를 요청하기 전에 고정했다. [수학적 상한](../research/results/rtm-autoresearch-1726-feasibility.json)도 함께 공개했다. 변화 시점을 바꾼 4,096건에서는 정답을 미리 보고 내부 보정을 얼마나 줄일지 매번 정해도 정정 이력만으로 계산한 예측보다 평균 Brier를 0.000294 이상 낮출 수 없다. 이 후보의 보정 강도를 줄이는 방법은 채택 기준 0.0005에 도달할 수 없다.

[독립 시험](../research/results/rtm-autoresearch-1725-trial.json)은 같은 생성기 계열의 새 로컬 HTTP·MCP 요청 16,384건을 사용했다. 절반은 출처가 맞는 주 평가, 절반은 잘못 연결한 이력에 대한 검사다. 내부 보정을 더했을 때 정정 이력만 사용한 계산보다 Brier가 기존 시기에는 0.000022 작고 변경 시기에는 0.000032 컸다. 두 차이 모두 95% 구간에 0을 포함했다. 이번 후보는 채택하지 않았다.

[같은 자료에 전달 오류율이 중간에 뒤집히도록 설정](../research/results/rtm-autoresearch-1727-reversal.json)하면 이후에는 직전 정정 한 건만 쓸 때 과거 정정을 전부 누적할 때보다 평균 오차가 줄었다. 두 시기 중 한 곳에서는 차이가 불확실했다. 전환 시점과 방향을 미리 알려준 계산은 두 시기에서 모두 개선됐다. 전달 오류와 이후 정정은 모의 조건이다.

## 오류가 언제 났는지도 중요할까

[신뢰도가 중간에 바뀔 수 있는 모의 과정](../research/results/rtm-autoresearch-1728-hidden.json)에서 일곱 번 중 첫 번째만 틀리면 다음 전달 오류 확률은 7.66%, 마지막만 틀리면 22.41%였다. 횟수만 쓰면 두 경우 모두 15.35%였다. 순서를 기억하면 다음 전달 오류를 더 정확히 예측할 수 있다. 다만 [같은 이력에서 최종 도구 결과를 예측](../research/results/rtm-autoresearch-1729-hidden.json)하면 횟수만 쓸 때와 두 시기 모두 평균 Brier 차이가 0.0000002 미만이었다. 이 확률은 가정한 변화 과정에서 직접 계산했다.

## 한 번만 정정을 앞당길 수 있다면

확인 응답 여덟 건 가운데 한 건만 도착 즉시 원본과 대조할 수 있게 했다. 나머지는 다음 확인 때 정정된다. 선택을 앞당기면 그때부터 다음 확인 직전까지 원래 응답으로 예측한다. [기록된 원본](../research/results/rtm-autoresearch-1724-observations.json.gz)에 가상의 전달 오류를 적용했다. 원본을 낸 검사 장치 자체가 틀리면 원본 대조로도 해결되지 않는다.

[직접 계산](../research/results/rtm-autoresearch-1731-early.json)은 지금 확인할 때의 기대 이득과 다음 기회까지 기다릴 때의 기대 이득을 비교했다. 현재 확인의 반전 확률을 e, 두 원본 후보를 각각 사용한 도구 성공확률의 차이를 d라 하면, 현 시점의 예상 이득은 e(1−e)d²이다. 잘못 전달될 확률이 높아도 두 답이 거의 같은 예측을 주면 확인의 가치가 작다.

[Qwen 내부 학습](../research/evaluations/rtm_trust_cause_stop.py)은 즉시 정정 여부를 고르는 순간에만 개입한다. 최종 도구 예측 계산은 같다. 훈련 때는 기다리기와 즉시 사용하기를 확률로 혼합해 다음 확인 전까지 줄이는 제곱오차를 최적화했다. 평가 때는 현재까지의 정보로 한 시점을 선택했다. 256개 전달 경로를 같은 이력 안에서 확률 가중했다. 각 시기에서 출처가 맞는 이력 64개를 네 계열과 변화 여부로 나눠 50,000회 재표집했다.

[개발 결과](../research/results/rtm-autoresearch-1733-stop.json)에서 내부 선택은 두 시기에 학습한 직접 곱보다 각각 0.000056, 0.000125 낮은 Brier를 기록했다. 두 차이의 95% 구간에 0이 들어갔다. 각 시기에서 가장 유리했던 고정 시점보다도 평균 오차가 컸다. [미래 전달 오류를 제외한 모든 정답을 알려준 상한](../research/results/rtm-autoresearch-1734-limit.json)은 기준 0.0005를 넘었다. 실제 쓰기에서 이 성능을 달성할 수 있는지는 알 수 없다.

## 독립 시험에서도 시점을 더 잘 골랐을까

[동일한 가중치와 대기 기준을 고정](../research/results/rtm-autoresearch-1743-commitment.json)하고 16,384건의 새 도구 요청에서 시험했다. 이 중 출처가 맞는 8,192건이 주 평가다. 두 쓰기 중 하나를 끄면 기대 이득을 직접 계산한 방식으로 돌아간다. [전체 결과](../research/results/rtm-autoresearch-1744-trial.json)에서 주 평가의 Brier는 다음과 같다.

| 시점 선택 방식 | 기존 시기 | 변경 시기 |
| --- | ---: | ---: |
| Qwen 내부 선택 | 0.167783 | 0.171459 |
| 내부 쓰기 제거 | 0.167788 | 0.171486 |
| 학습한 직접 곱 | 0.167821 | 0.171278 |
| 두 답이 도구 예측을 얼마나 바꾸는지로 선택 | 0.167880 | 0.171200 |

내부 선택은 쓰기를 끈 경우보다 평균 오차가 조금 줄었지만 두 시기 모두 95% 구간에 0이 포함됐다. 학습한 직접 곱과의 차이는 시기에 따라 방향이 달라졌다. [훈련처럼 확률적으로 고른 경우](../research/results/rtm-autoresearch-1745-soft.json)에도 직접 곱을 일관되게 앞서지 못했다.

**한 번만 대조할 수 있을 때의 한계**도 확인했다. 변경 시기의 주 평가에서 두 원본 후보의 예측 차이로 고른 방식은 0.17120049였다. 원본과 도구 정답을 미리 알려주고 미래의 전달 오류만 가려도 가장 낮은 기대 오차가 0.17071566이었다. 차이는 0.00048483이다. 이 자료에서 도구 판독과 모의 오류 분포를 유지하고 조회 시점만 바꾸면 기준 0.0005에 도달할 수 없다. [독립 계산과 증명](experience-trust-followup.md#r1746-한-번의-조회만으로는-이-자료에서-기준에-도달할-수-없다)

## 세 번의 기회를 나누면 달라질까

[0~8회 비교](../research/results/rtm-autoresearch-1747-allowance.json)에서는 각 예산마다 같은 횟수를 쓰는 방식끼리 비교했다. 세 번을 선택하면 가장 강한 직접 대조 대비 가능한 이득의 상한이 두 시기에서 각각 0.000699와 0.000709였다. 이 상한은 정답을 볼 수 있는 계산 결과다. 같은 자료에서 예산을 골랐으므로 이후 3회 실험은 탐색에 해당한다.

[세 번을 직접 학습한 결과](../research/results/rtm-autoresearch-1749-three.json)에서는 한 번용 보정을 세 번에 적용할 때보다 기존 시기에 Brier가 0.000139 낮아지고 변경 시기에는 0.000139 높아졌다. 같은 예산에서 학습한 직접 곱은 두 시기 모두 평균 오차가 더 낮았다. 새 후보를 채택하지 않았다.

## 왜 원본 대조가 손해가 될까

[전달 오류가 있었는지에 따른 분해](experience-trust-followup.md#r17501751-원본-전달이-맞아도-확인-후-오차가-커지는-경우)에서 실제로 전달이 뒤집힌 경우에는 두 환경과 두 예산에서 모두 정정이 이득이었다. 반면 받은 답이 원본과 같아도 원본을 확인하면 전달 오류에 대한 의심이 사라진다. 변경 시기의 세 번 선택을 예로 들면 내부 RTM과 학습한 직접 계산을 비교했을 때 반전 정정에서 0.000049를 얻고, 원본대로 받은 경우에 0.000156을 잃었다. 원본 자체에 남은 오류를 어떻게 다루는지 따로 검증할 이유가 있다.

## 원본 검사 자체도 틀릴 수 있다면

[검사 단계의 오류 가정을 달리한 분석](../research/results/rtm-autoresearch-1753-source.json)에서는 같은 시점에 원본을 조회하되 그 원본을 만드는 과정의 오류 가정만 1%에서 5%로 바꿨다. 5%는 로컬 제공자가 오류를 넣는 조건에서 가져왔다. 이후의 전달 오류와 구분했다. 세 번 조회한 경우 과거 확인까지 모두 다시 계산하면 규칙이 실제로 바뀐 동안에는 두 시기에서 평균 오차가 줄었지만, 검사 장치 고장 중에는 0.00715와 0.00959 커졌다. 이 두 손해의 이력 단위 95% 구간은 0을 포함하지 않았다. 같은 계산을 쓰는 직접 곱보다 전체 오차가 작아지지 않았다. 이 결과는 보관한 자료를 다시 분석한 것이다.

## 원본을 얼마나 믿을지만 조절해도 충분할까

[정답을 미리 알려 주고 계산한 상한](../research/results/rtm-autoresearch-1754-limit.json)에서는 검사 오류를 1%와 5%로 가정한 두 예측을 섞었다. 조회 시점은 각 방법의 기존 선택으로 고정했다. 변화 시점을 옮긴 개발 자료에서 요청마다 정답과 숨겨진 전달 오류까지 알고 가장 유리한 비율을 골라도 더 강한 고정 직접 계산 대비 Brier 감소량은 1회 조회에서 최대 0.000328, 3회에서 최대 0.000483이었다. 두 값 모두 사전에 정한 0.0005 미만이다. 이 범위에서는 비율을 학습하는 것만으로 목표를 달성할 수 없다.

## 도구가 바뀌었을 때와 검사기가 고장 났을 때를 나누면

[네 상태별 신뢰도를 조합한 개발 시험](../research/results/rtm-autoresearch-1756-states.json)에서는 실제 원인을 보지 않고 규칙 변경 가설에만 5%를 적용했다. 세 번 조회한 경우 기존 내부 RTM의 Brier가 두 환경에서 0.000041과 0.000037 줄었다. 같은 규칙의 직접 계산과 비교하면 0.000029와 0.000096 더 컸다. 변경 환경에서 정답을 미리 알아야 가능한 최적 조합은 가장 좋은 고정 직접 조합보다 최대 0.000515 앞섰다. 이 상한과 실제 성능을 구분해야 한다.

## 검사할 때마다 신뢰도를 바꾸면 충분할까

[조합 변경 시점을 제한한 계산](../research/results/rtm-autoresearch-1758-timing.json)에서 검사 때 정한 조합을 다음 검사까지 유지하면 정답과 전달 오류를 미리 알아도 네 조건 모두 0.0005를 넘을 수 없었다. 세 번 조회하는 변경 시기에서 가능한 최대 Brier 개선은 0.000374였다. 매 요청마다 바꾸면 0.000515까지 가능했다. 두 값 모두 같은 개발 표본에서 고정된 16개 조합을 대상으로 한 상한이다.

## 신뢰도에 민감한 요청을 모델이 구별하면 나아질까

[Qwen에서 검사 오류 가정의 차이를 학습한 결과](../research/results/rtm-autoresearch-1762-sensitivity.json)에서 같은 조회와 정보를 주고 내부 쓰기를 제거한 대조보다 평균 오차가 두 시기 0.000003과 0.000011 낮았다. 직접 곱과 비교하면 한 시기에서 오차가 커지고 다른 시기에서 줄었다. 특히 검사기가 실제로 고장 난 동안 무보정 대비 0.00295와 0.00235 커져 기각했다. [정답을 보고 보정 강도를 조절한 분석](../research/results/rtm-autoresearch-1763-attenuation.json)에서는 가장 유리한 강도를 매번 골라도 두 시기 모두 직접 곱보다 0.0005 앞설 수 없었다.

## 검사기가 고장 났을 가능성을 유지하면 어떨까

[검사 고장 가설의 비중을 낮출 수 없도록 제한한 결과](../research/results/rtm-autoresearch-1766-fault.json)에서 실제 고장 중에는 앞선 Qwen 후보보다 Brier가 각각 0.00286과 0.00274 줄었다. 무보정과 비교하면 이 구간에서도 개선은 불확실했다. 전체 요청으로 넓히면 기존 Qwen보다 0.000034와 0.000019 커졌고 미경험 요청에서도 무보정에 뒤졌다. 고장 구간에서 손해가 발생하는 이유를 확인했지만 이 제약을 일괄 적용하는 후보는 기각했다.

## 드문 고장 사례를 더 많이 학습하면 어떨까

[훈련 사례의 비중만 바꾼 비교](../research/results/rtm-autoresearch-1769-balanced.json)에서 검사기 고장과 규칙 변경의 학습 비중을 각각 5.26%에서 12.63%로 높였다. 기존 내부 판독보다 검사기 고장 중에는 두 시기 모두 Brier가 약 0.0031 줄었다. 실제 규칙 변경과 복귀 뒤에는 평균 오차가 커졌다. 전체에서는 무보정 대비 약 0.00005 커졌고, 같은 방식으로 학습한 직접 계산과의 차이도 두 시기 모두 불확실했다. 이번 후보를 기각했다.

## 지금까지 학습한 두 판독을 더 잘 고르면 목표에 도달할까

[개발 자료에서 고르는 규칙을 바꾼 시험](../research/results/rtm-autoresearch-1771-agreement.json)에서는 검사 오류를 두 값으로 가정했을 때 둘 다 같은 원인을 가장 유력하게 보는 경우만 내부 보정을 적용했다. 무보정보다 전체 Brier가 두 시기 모두 커졌다. 요청마다 정답을 미리 알고 두 응답에 각각 최선의 판독을 골라도 무보정 대비 최대 이득은 0.000388과 0.000286이었다. 이 자료에서 고정된 세 판독의 선택만으로는 기준을 달성할 수 없다.

## 연속된 두 확인의 효과를 함께 읽으면 어떨까

[직전 확인이 당시 판단을 바꾼 정도와 최근 확인의 효과를 함께 쓴 실험](../research/results/rtm-autoresearch-1775-consecutive.json)에서 같은 입력의 직접 곱보다 기존 시기와 변경 시기의 Brier가 각각 0.0000164와 0.0000027 낮았다. 두 차이 모두 95% 구간에 0을 포함했다. 이전 실험의 더 강한 대조에도 뒤졌고 목표인 0.0005에 미달했다. 직전 확인이 없는 5,861건에서는 무보정 예측을 정확히 유지했다.

## 보정이 너무 작아서 효과가 없었을까

[직전과 현재 확인으로 바뀐 판단의 크기](../research/results/rtm-autoresearch-1776-norm.json)가 작을수록 내부 보정도 작았다. 두 변화량을 각각 키울 수 있게 입력을 정규화하고 같은 순서로 다시 학습했다. [개발 평가](../research/results/rtm-autoresearch-1778-normalized.json)에서 확률을 바꾼 절대량은 평균 0.000027에서 0.000921로 약 34배 커졌다. 두 번 이상 확인한 10,523건 중 10,195건에서 보정량이 커졌다.

내부 보정을 끈 경우보다 평균 Brier가 기존 시기에서 0.000066, 시기를 바꾸면 0.000032 커졌다. 두 차이 모두 95% 구간에 0이 들어갔다. 시기를 바꾼 뒤 도구 규칙이 실제로 달라진 구간에서는 오차가 0.000956 커졌다. 같은 자료를 여러 번 검사했으므로 새 표본에서 이 손해가 반복되는지는 확인이 필요하다.

[두 입력과 재학습의 효과를 나눈 결과](../research/results/rtm-autoresearch-1781-scale.json)에서 도구 규칙이 실제로 변한 동안 두 입력의 크기를 조정한 기여가 전체 오차 증가의 약 70%와 86%였다. 행렬과 두 입력을 바꾸는 여섯 순서에서 각 단계의 오차 변화를 평균했다. 어느 시기에나 재학습보다 입력을 바꾼 영향이 컸다. 이 비율은 같은 표본의 두 예측기를 비교한 결과다.

[정답을 아는 선택기의 상한](../research/results/rtm-autoresearch-1782-scale-bound.json)도 계산했다. 여덟 조합과 무보정 중에서 매 요청마다 가장 유리한 값을 골라도 시기를 바꾼 환경에서 최선의 고정 직접 계산 대비 Brier를 0.0002654까지만 줄일 수 있었다. 원본과 반전 응답에 각각 다른 조합을 고르게 허용해도 0.0002747이었다. 이 표본과 후보에 한정하면 쓰기 강도를 고르는 규칙만으로 0.0005 기준을 넘을 수 없다.

## 오래된 경험을 따로 읽을 때 무엇이 달라질까

[정정된 확인을 일곱 위치에 나눠 저장](../research/results/rtm-autoresearch-1783-slots.npz)했다. 과거 기록이 둘 이상 있는 주 평가 요청 2,032건과 2,096건에서 직전 하나만 남긴 경우보다 [평균 Brier가 각각 0.0000026과 0.0000120 감소](../research/results/rtm-autoresearch-1785-slots.json)했다. 기존 시기의 구간은 0을 포함했다. 두 시기 모두 채택 기준 0.0005에 못 미쳤고 각 시기 네 계열 중 하나에서는 오차가 커졌다.

기존 방식에서는 현재 관계에 주는 점수만 달라질 때 같은 헤드에서 과거 두 경험 사이의 비율이 바뀌지 않는다. 두 칸의 어텐션 확률을 나누면 공통 분모가 약분되기 때문이다. 현재 관측과 각 경험을 곱해 과거 칸의 점수도 바꾸면 [실제 Qwen의 상대 비중이 달라졌다](../research/results/rtm-autoresearch-1786-query.json). 어느 경험이 유용한지 판별할 수 있는지는 별도로 채점한다.

[현재 관계와 과거 칸의 곱을 학습한 결과](../research/results/rtm-autoresearch-1788-query.json), 과거 기록이 두 개 이상인 8,363건 모두에서 응답을 뒤집으면 같은 헤드에서 과거 기록끼리의 상대 비중도 바뀌었다. 앞선 일곱 칸 방식 대비 전체 주 평가에서 평균 Brier가 기존 시기에는 0.00000069 줄고 변경 시기에는 0.00000187 늘었다. 두 차이의 95% 구간은 0을 포함했다.

## 어텐션의 비중이 커진 경험을 더 신뢰해도 될까

직전 한 칸에만 잘못된 응답의 효과를 넣은 뒤 원본으로 정정했을 때 [8,363건의 예측이 정확히 복원](../research/results/rtm-autoresearch-1789-damage.npz)됐다. 다른 관측과 정정 이력은 고정했다.

[비중이 커진 기록만 쓰는 실험](../research/results/rtm-autoresearch-1790-damage.json)에서 현재 관계와 과거 경험을 곱한 방식은 원본을 두 시기에 각각 48.81%와 49.52%, 오염본을 53.97%와 57.46% 사용했다. 오염된 기록을 더 많이 사용했다. 심지어 정답을 보고 요청마다 그 칸을 쓰거나 제외해도 두 대조를 함께 앞설 수 있는 폭이 각각 0.000103과 0.000048 이하였다. 비중 증가를 신뢰 판단으로 해석하기 어렵다.

## 응답이 뒤집혔는지 판별하면 도구 예측도 좋아지는가

[두 개발 자료](../research/results/rtm-autoresearch-1791-receipts.npz)에서 같은 확인을 원본과 반전으로 한 번씩 전달했다. 각 자료의 평상·변화 시기마다 출처가 일치하는 64개 이력에서 확인 448건을 평가했다. 두 답을 모두 보여 주지 않고 한 번에 한 답의 효과와 그 답을 가린 관계 분포를 제공했다.

- [Qwen 내부 판독](../research/results/rtm-autoresearch-1792-single.npz)의 [전달 오류 구분 균형 정확도](../research/results/rtm-autoresearch-1793-single.json)는 87.95~91.29%였다. MLP 연결을 섞은 대조의 확률 오차가 네 곳에서 모두 조금 더 작았다. 필터가 계산한 응답 가능성 q를 직접 사용하면 정확도는 91.74~93.08%였다. q는 동일 관측에서 만든 추가 요약이다.
- [전달 오류율을 알려 주고 도구 성공 확률을 예측](../research/results/rtm-autoresearch-1794-tools.npz)했다. [오류율 10%의 결과](../research/results/rtm-autoresearch-1795-tools.json)에서 내부 판독으로 응답의 비중을 줄이면 그대로 믿을 때보다 Brier가 상대적으로 6.5~8.6% 감소했다. 응답을 항상 제외할 때와의 차이는 네 곳 모두 95% 재표집 구간이 0을 포함했다. q 방식보다 평균 오차가 네 곳 모두 컸다.
- 과거 확인은 정정된 상태이고 전달 중 현재 답만 반전했다. 검사기 자체의 오답, 연속적인 오염, 반전율을 모르는 상황에서 같은 효과를 기대할 근거는 부족하다. 내부 판독의 고유 우위 기준은 미달했다.

### 모든 응답의 비중을 똑같이 낮춰도 될까

[신뢰도를 다른 기록과 바꿔 본 분석](../research/results/rtm-autoresearch-1796-constant.json)에서 전달 오류율 10%일 때 네 패널 모두 원래의 신뢰도를 쓰는 편이 더 정확했다. 다만 도구 정답을 보고 사후에 고른 최적의 고정 비중보다 내부 판독의 오차가 작은 곳은 한 곳뿐이었다. 이 비교는 사건과 신뢰도 간 연결의 효과를 분리하며 처음 보는 환경에 적합한 고정 비중을 알려 주지는 않는다.

### 학습 목표를 도구 성공 예측으로 바꾸면 어떨까

기존 판독은 응답이 그대로 전달됐는지 학습했다. 이 신뢰도를 [한 자료의 도구 정답으로 보정해 다른 자료로 옮긴 실험](../research/results/rtm-autoresearch-1797-transfer.npz)에서는 [두 방향과 두 시기, 세 반전율](../research/results/rtm-autoresearch-1798-transfer.json)을 합친 12조건 모두에서 보정 전보다 평균 오차가 줄었다. 차이의 95% 구간이 모두 0을 포함했고, 주 조건 10%에서 보정한 직접 계산보다 나은 곳은 네 곳 중 하나였다.

다음으로 모든 방식이 필터에서 계산한 응답 가능성 q를 공유하고, [도구 성공 확률의 예측 오차를 직접 학습](../research/results/rtm-autoresearch-1799-objective.npz)했다. 내부 보정을 끄면 q를 사용한 계산과 일치한다. 관측과 학습 횟수는 같고 [계산 시간](../research/results/rtm-autoresearch-1799-times.json)은 달랐다.

| 가정한 반전율 | [내부 보정이 q보다 평균상 나은 개발 평가](../research/results/rtm-autoresearch-1800-objective.json) | 95% 구간 전체가 이득인 곳 |
|---|---:|---:|
| 1% | 4/4 | 1/4 |
| 10% (주 조건) | 1/4 | 0/4 |
| 25% | 0/4 | 0/4 |

10%에서 같은 행렬의 이계 근사로 계산하면 네 곳 모두 내부 보정보다 오차가 작았다. 이 결과에 따라 학습 방법을 채택하지 않았다. 1%의 경향은 별도 시험에서 다시 검증할 가설이다.

## 새 요청에서도 도구 오차를 직접 학습한 방식이 유리했을까

[독립 시험의 사전 계획](https://github.com/JDeun/relational-tool-memory/commit/8ce1207e)에 따라 가중치와 [24가지 예측](../research/results/rtm-autoresearch-1809-frozen.npz)을 고정하고 [서명된 정답으로 채점](../research/results/rtm-autoresearch-1810-holdout.json)했다. 이전 176,384건과 겹치지 않는 로컬 HTTP·MCP 요청 16,384건에서 256개 이력의 처음 일곱 확인 1,792건을 사용했다. 출처가 맞는 448건씩을 시기별 주 평가로 삼았다. 한 사건의 두 전달 조건은 같은 도구 정답을 갖는다. 검사 환경의 규칙이 바뀌는 시점은 시기별로 다르다.

| 반전율 | 평상에서 내부 보정의 Brier 이득 [95% 구간] | 변화 시점 이동 후 이득 [95% 구간] |
|---|---:|---:|
| 1% | −.001149 [−.003599, .001067] | −.000409 [−.001592, .000667] |
| 10% | −.002396 [−.005000, −.000084] | −.002622 [−.004282, −.001278] |
| 25% | −.001644 [−.004057, .000576] | −.001493 [−.002894, −.000213] |

여기서 이득은 같은 관측의 응답 가능성 q를 사용하는 직접 계산의 오차에서 Qwen 내부 보정을 켠 오차를 뺀 값이다. 주 조건인 10%에서 보정을 더하면 오차가 상대적으로 2.14%, 2.64% 증가했다. 1%에서도 개발 결과가 재현되지 않았다. 이 시험은 마지막 확인에 단일 보정을 하는 방식의 결과다. RTM 전체의 가치를 판정하는 시험으로 확장하지 않는다.

[정답을 열기 전의 공동 상한](../research/results/rtm-autoresearch-1811-ceiling.json)은 문턱보다 높아 실패를 미리 판정할 수 없었다. [실제 반전율을 바꿔 본 사후 분석](../research/results/rtm-autoresearch-1812-break-even.json)에서 출처가 맞아도 응답을 그대로 쓰는 편이 항상 제외보다 평균상 유리한 구간은 평상에서는 약 6.90% 미만, 변화 시점 이동 후에는 약 0.29% 미만이었다. 같은 생성기의 표본 안에서도 손익분기점이 달라졌다. 실제 시스템에 공통으로 쓸 임계값으로 해석할 수 없다.

## 보정 강도와 보정 방향을 분리한 결과

[강도를 따로 선택한 사후 분석](../research/results/rtm-autoresearch-1813-direction.json)에서 R1809 두 시기 모두 기존 내부 보정을 공통 비율로 아무리 줄여도 10% 반전에서 q보다 이길 수 없었다. 이 시점부터 R1809도 개발 자료로 사용했다.

[새 입력과 쓰기 방식](../research/results/rtm-autoresearch-1814-preserve.npz)은 현재 응답과 가린 상태에서 두 답이 예측을 바꾸는 정도를 계산한다. 두 답에 같은 강도를 쓰면 필터의 가정 아래에서 두 답의 예측을 평균했을 때 가린 상태의 예측이 복원된다. [35가지 방식의 개발 결과](../research/results/rtm-autoresearch-1815-preserve.json)에서 10% 반전 시 이전 내부 방식보다 여섯 패널 중 다섯 곳에서 평균 오차가 작아졌다. q와는 세 곳씩으로 나뉘었고 여섯 구간 모두 0을 포함했다.

[내부 연결을 섞은 대조와의 차이 상한](../research/results/rtm-autoresearch-1816-ceiling.json)은 더 엄격한 한계를 보였다. 두 판독에 공통으로 적용하는 비율과 도구 정답을 사건마다 가장 유리하게 고르더라도 세 반전율과 여섯 패널에서 얻을 수 있는 최대 이득은 0.000261 미만이다. 이 예측을 고정한 채 비율만 바꾸는 방법으로는 채택 기준 0.0005를 넘을 수 없다.

### 개선이 모델 내부에서 나온 걸까

[기존 예측에 평균 보존만 적용](../research/results/rtm-autoresearch-1817-projected.npz)해도 [10% 반전에서 출처가 맞는 여섯 조건](../research/results/rtm-autoresearch-1818-projection.json) 모두 평균 오차가 줄었다. 그중 세 곳은 이력별 95% 재표집 구간 전체가 양수였다. 새 입력과 재학습을 더한 효과는 여섯 구간 모두 0을 포함했다.

[같은 제약을 적용한 방식끼리 비교](../research/results/rtm-autoresearch-1819-project-compare.json)하면 내부 방식이 직접 내적을 앞선 곳은 다섯 곳, q를 앞선 곳은 세 곳, 자기 행렬의 이계 근사를 앞선 곳은 한 곳이었다. 두 가능한 응답을 모두 계산하는 추가 비용이 들고, 이미 열어 본 자료에서 얻은 결과다. 평균을 유지하는 제약만으로도 설명되는 개선을 내부 기억의 고유 효과로 해석하기 어렵다.

## 비슷한 과거 사례의 실제 결과를 기억하면 좋아질까

[훈련 이력에서 비슷한 사건 일곱 건을 검색](../research/results/rtm-autoresearch-1820-analog.npz)했다. 이미 연 세 자료에서 10% 확률로 응답이 뒤집히고 출처가 맞는 경우를 비교했다. [거리로 가중한 직접 계산](../research/results/rtm-autoresearch-1821-analog.json)은 한 건만 쓰는 방식에 여섯 조건 중 네 곳에서 앞섰지만 일곱 건에 똑같은 가중치를 주면 두 곳에서만 앞섰다.

[같은 일곱 건을 내부 어텐션에 쓴 판독](../research/results/rtm-autoresearch-1822-writes.npz)은 [과거 정답을 가린 대조](../research/results/rtm-autoresearch-1823-writes.json)를 여섯 곳 중 다섯 곳에서 앞섰다. 최대 이득은 Brier .000020 미만이었다. q를 이긴 네 곳을 포함해 q와 비교한 여섯 구간 모두 0을 포함했다. 같은 입력과 192개 가중치를 쓴 직접 내적이나 모델 연결을 섞은 대조보다 좋은 곳은 각각 한 곳이었다. [판독 시간](../research/results/rtm-autoresearch-1822-times.json)은 내부 2.607초, 연결 순열 2.729초, 직접 내적 0.00321초였다. 이 방식은 채택하지 않는다.

### 선택을 더 잘하면 이 모델을 살릴 수 있을까

[사건마다 정답을 미리 보고 비율을 고르는 상한](../research/results/rtm-autoresearch-1824-bound.json)을 구했다. 일곱 과거 결과를 그대로 쓰는 예측과 가린 예측을 섞을 때, 가린 경우 대비 Brier 이득은 10% 반전에서 최대 .000029 미만이다. 반전율 세 개와 평가 조건 여섯 개의 조합 모두 .0005에 못 미쳤다. 기존 두 예측을 고르고 섞는 것만으로는 해결되지 않는다. 이 한계는 다른 가중치로 다시 학습하면 달라질 수 있다.

### 실제 결과가 예상과 달랐을 때만 경험을 쓰면 어떨까

[예상과 실제 결과의 차이로 학습한 후보](../research/results/rtm-autoresearch-1825-residual.npz)는 과거 일곱 결과를 가리면 모든 조건에서 q를 복원한다. [10% 반전과 출처 일치에서 가장 가까운 과거 결과를 뒤집었을 때](../research/results/rtm-autoresearch-1826-residual.json) 예측은 이전보다 약 12~41배 크게 변했다. 올바른 결과를 기억할 때 오차가 더 작은 곳은 3/6이었다. q보다 작은 곳은 2/6이었고 여섯 구간 모두 0을 포함했다. [판독에 쓴 시간](../research/results/rtm-autoresearch-1825-times.json)은 내부 2.547초, 직접 내적 0.00309초였다. 이 후보도 채택하지 않는다.

## 과거 일곱 건 중 하나만 원본과 대조한다면

훈련 저장소에서 검색한 일곱 기록을 복사해 하나를 뒤집었다. 어느 위치가 잘못됐는지 숨긴 채 [후보별 예측](../research/results/rtm-autoresearch-1827-verify.npz)으로 [확인할 위치](../research/results/rtm-autoresearch-1828-choices.npz)를 먼저 정하고 저장된 결과로 대조했다. 실제 오류율을 추정한 시험이 아니다. 일곱 위치는 한 사건에 합쳤다.

[10% 반전·출처 일치에서](../research/results/rtm-autoresearch-1828-verify.json) 예상과 어긋날 가능성이 가장 큰 기록을 확인하면 잘못된 위치를 60.2~65.2% 찾았다. 내부 판독의 변화까지 곱하면 48.7~52.4%, 무작위는 14.3%였다. 내부 방식에서 확인 전보다 Brier가 줄어든 곳은 여섯 곳 중 네 곳이지만 여섯 곳 모두 구간이 0을 포함했다. [시간 기록](../research/results/rtm-autoresearch-1827-times.json)은 세 자료의 모든 반전 상태를 계산한 시간이다.

[정답과 오염 위치를 안다고 가정한 경우](../research/results/rtm-autoresearch-1829-check-bound.json)에도 미확인 대비 최대 개선은 여섯 곳에서 .000118~.000380이었다. 확인 후 오염을 찾아 복원하거나 못 찾아 원래 판독을 유지하는 두 선택지만으로는 이번 모델에서 목표 .0005를 얻을 수 없다.

### 확인한 기록에 오류가 없어도 나머지 판단을 바꾸면 나아질까

[오염 가능성에 따라 확인 위치를 정하고](../research/results/rtm-autoresearch-1830-posterior.npz), 확인한 기록이 맞으면 그 위치가 잘못됐다는 가설을 버렸다. [평가](../research/results/rtm-autoresearch-1831-posterior.json)에서 과거 일곱 기록 중 정확히 하나가 뒤집힌 경우, 갱신 전 가설 평균보다 실제 도구 오차가 줄어든 곳은 2/6이었다. 절반의 사례가 깨끗한 조건에서도 2/6이었다. 그중 깨끗한 사례만 따로 보면 0/6이었다. 모두 현재 응답의 반전 확률이 10%이고 출처가 맞는 개발 비교이며, 이 차이들의 95% 구간은 0을 포함했다.

### 원래 기억을 되찾는 데 성공해도 왜 예측이 빗나갈까

[조회 효과를 두 항으로 나눈 결과](../research/results/rtm-autoresearch-1832-recovery.json), 한 건 오염과 10% 반전에서 원본 대조 후 예측은 여섯 곳 모두 오염 전 모델의 예측에 가까워졌다. 그 거리의 감소량은 여섯 곳 모두 이력 단위 95% 구간이 양수였다. 실제 도구 결과와의 오차는 평균상 두 곳에서 줄고 네 곳에서 늘었다. 실제 결과에 대한 이득 구간은 모두 0을 포함했다. 오염 전 모델의 예측 자체가 틀릴 수 있으므로 복원만으로 최종 성능 개선을 판정할 수 없다.

### 조회를 학습에 포함하면 해결될까

[조회 후의 기억을 학습](../research/results/rtm-autoresearch-1833-learn.npz)할 때 표시된 결과와 뒤집힌 결과의 표현을 각 위치에 남은 오류 확률로 섞었다. [절반의 사례가 깨끗하고 현재 전달 오류가 10%인 개발 자료](../research/results/rtm-autoresearch-1834-learn.json)에서 출처가 맞을 때 같은 위치를 확인하던 이전 방식보다 오차가 작았던 곳은 3/6, q보다 작았던 곳은 2/6이었다. [내부 판독과 직접 내적의 시간](../research/results/rtm-autoresearch-1833-times.json)은 각각 39.207초와 0.0482초였다. 세 자료 모두에서 깨끗한 경우와 일곱 오류 위치의 확인 전후를 합산했다.

[이미 계산한 예측 사이의 최적 선택](../research/results/rtm-autoresearch-1835-selective.json)은 q, 조회 전, 조회 후 예측을 매번 정답을 보고 섞는 상한이다. 여섯 조건 중 다섯 곳에서 개선할 여지가 .0005 이상이었다. R1809의 변화 조건은 상한이 .000314여서 세 가지를 아무리 잘 골라도 전체 기준에 도달할 수 없다. 이 상한은 확인 위치와 학습 가중치를 고정한 경우에만 적용된다.

### 확인 위치까지 매번 최적으로 고르면 충분할까

[각 위치를 따로 확인한 예측](../research/results/rtm-autoresearch-1836-locations.npz)에서 어느 한 위치를 선택할 수 있게 해도 [R1809 변화의 사후 상한](../research/results/rtm-autoresearch-1837-locations.json)은 .000314에서 .000338로 올랐다. 정답과 잘못된 위치를 알고 비용 없이 확인해도 이 모델의 세 예측을 조합하는 범위에서 기준 .0005에는 못 미쳤다. [판독 시간](../research/results/rtm-autoresearch-1836-times.json)은 전체 141초였다.

### 원인 가설마다 서로 다른 비중을 줄 수 있다면

기존에는 현재 답의 영향만 조절했다. 이제 과거 경험이 뒷받침하는 가설에 따라 안정, 규칙 변화, 검사 오류, 복귀의 비중을 각각 조정한다. [가중치를 정답으로 고른 사후 계산](../research/results/rtm-autoresearch-1838-causes.json)에서 네 비중의 배수를 각각 0.5 또는 2로 제한해도 여섯 조건 모두 .0094 이상 개선할 수 있었다. 이 계산은 가설을 잘 고를 때의 가능성을 나타낸다. 어떤 가설을 지지할지 미리 알아내는 능력은 별도 학습으로 검증해야 한다.

### 실제 규칙 변화와 검사 오류를 더 잘 구별했을까

[Qwen의 원인별 판독](../research/results/rtm-autoresearch-1839-tilt.npz)을 학습할 때 실제 도구 결과만 목표로 썼다. [도구 예측](../research/results/rtm-autoresearch-1840-tilt.json)은 기록의 출처가 맞고 절반의 사례에 과거 오류 한 개가 있으며 현재 응답이 10% 뒤집히는 조건에서 q보다 여섯 곳 중 세 곳에서 좋았다. [학습과 판독 시간](../research/results/rtm-autoresearch-1839-times.json)은 내부와 연결 순열에서 비슷했으며, 직접 곱이 훨씬 짧았다.

[평가 환경이 정한 실제 원인별 집계](../research/results/rtm-autoresearch-1841-phase.json)에서 규칙이 바뀐 동안 원인과 도구의 오차는 여섯 곳 모두 줄었지만 검사기만 고장 난 동안에는 두 오차 모두 여섯 곳에서 커졌다. 고장 구간에 모델이 실제 고장 가설에 준 확률은 평균 5.5~9.4%p 낮아졌다. 구간당 실제 고장 상태에 해당한 사건은 22~50건이었다. 전체 원인 오차가 줄어든 곳은 한 곳뿐이었다. 이 판독은 채택하지 않는다.

## 훈련 중 원인 정답까지 주면 고장을 더 잘 알아차릴까

[훈련](../research/evaluations/rtm_trust_analog_supervise.py)에서 도구의 성공 여부에 더해 네 가지 원인 상태의 확률 오차도 ¼의 가중치로 반영했다. 규칙 변화와 검사 오류는 각각 69건이었다. 평가 시에는 원인을 알려주지 않았다. [결과](../research/results/rtm-autoresearch-1843-supervise.json)는 위와 같은 개발 자료 세 벌의 두 시기씩을 사용했다. 현재 응답이 뒤집힐 확률 10%, 과거 조회 기록이 오염된 경우와 깨끗한 경우의 비중은 각각 절반이다. 출처가 맞는 이력 64개씩을 비교했다.

- 이전 내부 방식보다 전체 원인 오차가 줄어든 곳과 고장 중 도구 오차가 줄어든 곳은 각각 여섯 곳 중 네 곳이었다.
- 같은 응답 오류율을 적용한 직접 계산 q보다 전체 도구 오차가 줄어든 곳은 다섯 곳이었다. 여섯 곳 모두 차이의 95% 구간에 0이 포함됐다. 같은 입력을 학습한 직접 곱보다 나은 곳은 세 곳이었다.
- 실제 규칙 변화에서는 여섯 곳 모두 q보다 도구 오차가 작았다. 검사기가 고장 난 경우에는 다섯 곳에서 더 컸다. 실제 고장일 때 고장 가설에 부여한 확률은 여섯 곳 모두 q보다 낮았다. 이번 후보도 채택하지 않았다.

## 원인을 가르는 판단은 나아졌을까

[두 원인만 남긴 진단](../research/results/rtm-autoresearch-1844-contrast.json)에서는 규칙 변화와 고장이 실제로 일어난 사건에 같은 비중을 줬다. 규칙 변화가 맞을 때와 고장이 맞을 때의 보정량을 따로 계산했다. 두 평균의 중점은 여섯 곳 모두 원인 정답을 추가하기 전보다 작아졌지만 여전히 규칙 변화 쪽으로 기울었다. 여섯 곳 중 다섯 곳은 실제 규칙 변화일 때보다 실제 고장일 때 규칙 변화 쪽으로 더 강하게 보정했다. 이 역방향 차이의 95% 구간이 0을 제외한 곳은 두 곳이다. 두 원인 사이의 조건부 예측 오차가 q보다 작았던 곳은 두 곳이고, 여섯 구간 모두 0과 양립한다. 각 원인에 해당하는 이력은 조건당 6~16개였다. 이 진단은 이미 사용한 개발 자료에서 편향의 방향을 살피는 용도다.

## 원인 사이의 판단만 직접 계산에 맡기면 어떨까

[두 배수를 묶은 시험](../research/results/rtm-autoresearch-1845-tied.json)에서는 현재 응답을 보기 전에 모델이 두 원인에 나눠 준 확률의 합을 유지했다. 두 원인 사이의 상대적 확률만 직접 계산 q에 맡겼다. 앞선 내부 방식에 비해 고장 중 예측은 네 곳에서 좋아졌지만 실제 규칙 변화 중에는 여섯 곳 모두 나빠졌다. 전체 오차는 두 곳에서만 줄었다. 같은 제약을 적용한 직접 곱보다 나은 곳은 세 곳이었다. 원인을 구분할지 여부를 한 번 정해 모든 경험에 적용하는 방법으로는 두 경우를 모두 보호하지 못했다.

## 검사 응답이 오기 전에 두 원인을 구별할 수 있을까

[훈련 환경에서 같은 조건에 원인만 바꾼 69쌍](../research/results/rtm-autoresearch-1848-visibility.json) 중 27쌍은 이전 검사 응답에 차이가 있었다. 나머지 42쌍은 저장된 과거 경험을 다시 확인해도 보정 단계의 입력이 같았다. 이 중 22쌍은 현재 검사 응답이 처음 달라지는 시점이었다. 10쌍은 그 이후에야 응답이 달라졌다. 10쌍은 여덟 응답이 모두 같았다. 입력이 같은 42쌍에서는 과거 기록만으로 반대인 두 정답을 모두 맞힐 수 없다.

[보정이 어느 쪽을 가리키는지 직접 학습한 결과](../research/results/rtm-autoresearch-1847-direction.json), 실제 규칙 변화 때 고장 때보다 규칙 변화 쪽으로 더 많이 보정했다. 세 개발 자료의 두 시기에서 모두 나타났고 직접 곱과 순열 대조도 마찬가지였다. 고장 중 도구 오차는 여전히 여섯 곳 모두 q보다 컸다. 이 후보는 채택하지 않았다.

## 원인별 검사 응답 확률을 학습하면 어떨까

[새 보정 방식](../research/evaluations/rtm_trust_analog_likelihood.py)은 응답을 받기 전의 원인과 도구 성공 확률을 유지한다. 각 원인과 도구 결과 조합 안에서 두 응답이 나올 가능성을 조정한 뒤 전달 오류를 반영한다. [개발 평가](../research/results/rtm-autoresearch-1850-likelihood.json)에서 직접 계산 q보다 전체 도구 오차가 낮은 곳은 여섯 곳 중 두 곳, 고장 중 오차가 낮은 곳은 한 곳이었다. 같은 목표로 학습한 직접 곱보다 여섯 곳 모두 전체 오차가 컸다. 실제 받은 응답에 해당하는 한 분포와 가린 분포, 응답 가능성만으로 복원한 확률은 전체 계산과 최대 3.50×10⁻¹⁵ 차이가 났다.

## 원본을 한 번만 대조할 수 있다면 무엇을 확인할까

[한 번의 확인을 배분한 시험](../research/results/rtm-autoresearch-1852-allocation.json)에서 과거 경험 한 건이 잘못 저장됐는지 또는 지금 받은 답이 전달 중 뒤집혔는지 중 하나를 확인했다. 현재 답의 전달 오류 확률 10%, 과거 오염과 깨끗한 사례가 절반씩일 때 내부 방식은 평균 99.80%에서 현재 응답을 확인했다. 매번 과거만 확인할 때보다 여섯 조건 중 네 곳에서 도구 오차가 줄었지만 같은 모형으로 매번 현재만 확인했을 때와의 차이는 최대 0.00000745였다. 항상 현재를 확인하는 q보다 오차가 줄어든 곳은 세 곳이고 여섯 곳 모두 95% 구간에 0이 포함됐다.

[사후에 정답을 보고 선택한 상한](../research/results/rtm-autoresearch-1853-threshold.json)을 따로 계산했다. 조건마다 하나의 공통 기준값을 마음대로 고를 수 있어도 여섯 곳 중 네 곳은 지정한 네 대조 중 최선에 비해 이득 0.0005에 도달할 수 없었다. 사건마다 정답을 보고 고른다면 여섯 곳 모두 가능했다. 두 값은 이미 정한 예측과 확인 대상에서 선택하는 경우의 한계다. 실제로 관찰 가능한 특징으로 이득을 얻을 수 있는지는 별도 문제다.

## 과거를 확인할지 사건마다 학습하면 어떨까

[훈련](../research/evaluations/rtm_trust_analog_benefit.py)에서는 확인하기 전에 알 수 있는 11개 값으로 두 확인의 도구 예측 오차 차이를 추정했다. [선택 결과](../research/results/rtm-autoresearch-1855-benefit.json)에서 현재 응답을 확인한 비중은 평균 51.36%였다. 이전 99.80%보다 낮았다. 항상 현재 응답을 확인하는 q에 비해 전체 오차는 여섯 조건 중 다섯 곳에서 작았고 실제 고장 중에는 다섯 곳에서 더 컸다. 전체 차이의 95% 구간은 모두 0을 포함했다.

[선택과 판독을 분리한 비교](../research/results/rtm-autoresearch-1856-cross.json)에서는 최종 계산을 모두 q로 고정했다. 내부 방식이 고른 대상을 확인할 때 같은 입력의 직접 곱이 고른 대상을 확인할 때보다 평균 오차가 여섯 곳 모두 낮았다. 다만 한 곳에서만 95% 구간이 0을 제외했고, 연결을 섞은 대조보다 나은 곳은 세 곳이었다. q는 과거 기록을 확인해도 그 답을 쓰지 않는다. 이 비교는 사실상 현재 전달 오류를 언제 정정할지의 효과를 측정한다. 과거 기록이 독립적인 가치를 제공했다는 증거로 쓰지 않는다.

## 과거 기록의 확인 결과가 실제로 도움이 됐을까

[과거 정보를 가린 실험](../research/results/rtm-autoresearch-1857-mask.json)에서 R1855의 선택과 최종 판독을 그대로 두고 과거를 확인한 경우에만 답을 숨겼다. 현재 응답을 이미 받았다는 점을 반영해 두 가능성을 섞었다. 실제 답을 쓴 경우가 가린 경우보다 나은 곳은 여섯 곳 중 세 곳이었다. 이득은 −0.0000362에서 +0.0000187 사이였다. R1044의 변화 시기에는 오히려 손해였고 차이의 95% 구간도 0을 제외했다. 이 방식에서는 과거 경험의 확인 결과가 전체 개선을 설명하기 어렵다.

## 과거 확인 결과를 잘 골라 쓰면 충분할까

[고정한 과거 대조와 판독의 상한](../research/results/rtm-autoresearch-1858-limit.json)을 계산했다. 모든 요청에서 과거를 확인할 수 있고 정답을 미리 보고 대조 결과를 쓸지 무시할지 정해도 내부 방식의 실제 이득 상한은 여섯 조건에서 0.000062~0.000183이었다. 각 사건의 도구 정답마저 모델에 유리한 쪽으로 바꿔도 최대 0.000464로 0.0005에 못 미쳤다. 과거 대조 자체와 답을 반영하는 방식을 유지하는 한 선택 기준만으로 해결되지 않는다.

## 재현 방법

저장소 루트의 연구용 Python 환경에서 아래를 실행한다. 커밋된 예측의 채점은 모델 없이 가능하다. 결과를 다시 계산해 저장본과 비교한다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
work=$(mktemp -d)
replay_cause_result() {
  script=$1
  result=$2
  shift 2
  python "research/evaluations/rtm_trust_cause_$script.py" "$@" > "$work/$result.json"
  cmp "$work/$result.json" "research/results/rtm-autoresearch-$result.json"
}
replay_cause_result attention_score 1670-attention b4b7a1db398e46e539cf1cf74c64560259983628defd066d036327c46acabee9
replay_cause_result attention_bound 1671-bound
replay_cause_result interaction_score 1674-interaction 6e8f73fa1f338d01b503996895acdbd03ec09363ea3b78a2ab2fd3f0963fd9b5
replay_cause_result states_score 1676-states 949b6de4f7865d55280940ed1295cec509070fcd30df8bf11f5f812b1be5079e
replay_cause_result schedules_score 1678-schedules 599da4f7ac6637cc7b96745c5b098452acfc7bb5f0450e8b894e8848419c64fa
python research/evaluations/rtm_trust_cause_factors.py
replay_cause_result factors_score 1680-factors 38b7ba5832e1cc34a812baa0f8a82ae02d4c446ec67bc774d1fbd80c6c40d577
replay_cause_result transfer_score 1682-transfer cabb228b0e04173aabc78a7b82432255e5f94e58972514014a2cbde4179b1180
python research/evaluations/rtm_trust_cause_conditional_reference.py
replay_cause_result conditional_score 1684-conditional a0c85ec31b1a943b97430cd29a8f53382f8aff218c6639ccc4e5f2888b9d8e07
python research/evaluations/rtm_trust_cause_last.py
replay_cause_result last_score 1686-last ec7eb24b92b82fdd3d091b2c127e5317ef12121dc3083cbdf1025d5b3059b661
replay_cause_result neutral_score 1691-neutral 56b7374e206b3b54cd4a8cb3755d78784222c08caca2f9c821c6f38b84fe7a69
replay_cause_result route_limit 1692-limit
python research/evaluations/rtm_trust_cause_route.py
replay_cause_result route_score 1694-route 9230b485a041f09b6a4ac73e15943d9a8c4ca8be975cea170550bc38d60b852c
python research/evaluations/rtm_trust_cause_reply_inputs.py
replay_cause_result reply_score 1697-reply 53c7c5347310526eb641d048efc8f47081a6c2f277db044f8b1324a2e19e3f33
python research/evaluations/rtm_trust_cause_reply_fractions.py
python research/evaluations/rtm_trust_cause_reply_evidence.py
replay_cause_result reply_evidence_score 1700-evidence 181c053348ce411854abd39c057ecb4c56a7a08fe0271ef4a71811f99b44a290
replay_cause_result reply_bound 1701-bound
replay_cause_result reply_discount_score 1703-discount 7a952153cc2d861c9fe0486347c8ae210e82bbbd5acafc0f3947b22736d901f8
python research/evaluations/rtm_trust_cause_reply_pairs.py
replay_cause_result reply_paired_score 1706-paired f5494f213c6915dcb7b69d9cfff742949f2f9931ba8cac243f65b8957ff7c1a9
python research/evaluations/rtm_trust_cause_reply_full.py
replay_cause_result reply_full_score 1708-full 08aeb496098fa994500419773cd8c4c902f11da55bfacb9481446fca29ee0149
replay_cause_result reply_rank 1709-rank
python research/evaluations/rtm_trust_cause_reply_noise.py
replay_cause_result reply_noise_score 1711-noise 06a3a433f587848d7cd45b22d5254b501f370fe699e31e10188c369de45d3942
python research/evaluations/rtm_trust_cause_reply_training.py
python research/evaluations/rtm_trust_cause_reply_history.py
replay_cause_result reply_adjust_score 1715-adjust dfdb285d813ed1f4afb47f6f7b02a4f9d5bb541b03fe9ca753ba28233f6c14d7
mkdir -p "$work/r1716"
python research/evaluations/rtm_trust_cause_reply_panel.py "$work/r1716" --replay
python research/evaluations/rtm_trust_cause_reply_commitment.py
replay_cause_result feasibility 1726-feasibility
replay_cause_result reply_trial 1725-trial
replay_cause_result reversal 1727-reversal
replay_cause_result hidden 1728-hidden
replay_cause_result hidden_score 1729-hidden
python research/evaluations/rtm_trust_cause_early.py
replay_cause_result early_score 1731-early aa5f4a2a27cb6d8d43b39cdb86e90cb1fb6e5189e1f878579caaef39d5e0bb46
replay_cause_result stop_score 1733-stop a271c3c76afa5e352adc8dcb679b5ed9a5724f301c4c5bc8fe9de57e18f9167e
replay_cause_result stop_limit 1734-limit
python research/evaluations/rtm_trust_cause_stop_panel.py "$work/r1735" --replay
python research/evaluations/rtm_trust_cause_stop_commitment.py
replay_cause_result stop_trial 1744-trial
replay_cause_result stop_soft 1745-soft 95b84516449594f1d8cd4510f8dd6bbd3814d66bc6b6c545d0a635418f0feb89
replay_cause_result stop_dual 1746-dual
python research/evaluations/rtm_trust_cause_allowance.py
replay_cause_result allowance_score 1747-allowance a653d08d15c44d5fbb8815740c6520daa879364fe00902019a531cd228ce02e9
replay_cause_result three_score 1749-three e6144314bb39396d66fdb9f2b98610f1c76901b88002d0b8d611d9fa2214cc5f
replay_cause_result repair 1750-repair
python research/evaluations/rtm_trust_cause_source.py
replay_cause_result source_score 1753-source c2a2593ad3ce1a7585245d925b409e019f5aa71c1a20759979a10359e640e927
replay_cause_result source_limit 1754-limit
replay_cause_result source_states 1756-states
replay_cause_result source_timing 1758-timing
python research/evaluations/rtm_trust_cause_source_training.py
replay_cause_result sensitivity_score 1762-sensitivity 9e9e453211785d533b70fe1accab8b31007cac02e75b32ccd6af3b5e00d22261
replay_cause_result sensitivity_limit 1763-attenuation
replay_cause_result fault_floor_score 1766-fault f31304f0d67fc610e4a31f3901c9ae90965a681b200207cc41f7aab060509294
replay_cause_result phase_balance_score 1769-balanced 88159e06453c92b34f0c1d6c3eb835ea67e48275f592d4f3d2175e976e40bcf1
python research/evaluations/rtm_trust_cause_agreement.py
replay_cause_result agreement_score 1771-agreement 5ecc211165c3be57a8c32d35754167fa2d8033fc64f21f14953a6e58c97cc3be
python research/evaluations/rtm_trust_cause_consecutive.py
replay_cause_result consecutive_score 1775-consecutive 943263059652dc4ebc237cae556594e24a9d792c74fc16dd40b41ddb1b78c16a
replay_cause_result consecutive_norm 1776-norm --score 133c31e301044096558258efa537c8583945cc5924ac283439f1bd2885cb799e
replay_cause_result norm_score 1778-normalized 819d2d719570f69b89363f0b9435af75a5ada3ea0e27fbcd2de193c88fe1b327
replay_cause_result scale_score 1781-scale f2eec8c9dcd94e31f0372817f90231ab64e358655f0d5b57e3295137ea0ae749
replay_cause_result scale_bound 1782-scale-bound
replay_cause_result slot_score 1785-slots 64510199cb114f2b37f61ff1d945d322df17167dbcc5002d21a9f2c0f8ab675c
replay_cause_result slot_query_score 1788-query 1034f79ac9c07d881f978a33f16f30894da0a6d9c3643f96c28436c85b98d02c
replay_cause_result slot_damage_score 1790-damage 91d413ccacce7c09df5001aed70553a6b1470c7e7499e9963d313cd5bbb529f8
python research/evaluations/rtm_trust_receipt_score.py deba3c296ff25c0b79616ca9a9701acea7de50868a8c83d58b9f96d4d733d746 > "$work/1793-single.json"
cmp "$work/1793-single.json" research/results/rtm-autoresearch-1793-single.json
python research/evaluations/rtm_trust_receipt_tool.py
python research/evaluations/rtm_trust_receipt_tool_score.py d12661ee2b32b816b07b8c6a0d4c21e94a250db8f7835e92af780c357ff3ede4 > "$work/1795-tools.json"
cmp "$work/1795-tools.json" research/results/rtm-autoresearch-1795-tools.json
python research/evaluations/rtm_trust_receipt_constant.py > "$work/1796-constant.json"
cmp "$work/1796-constant.json" research/results/rtm-autoresearch-1796-constant.json
python research/evaluations/rtm_trust_receipt_calibrate.py
python research/evaluations/rtm_trust_receipt_calibrate_score.py aa0a1d17cd5523abd7fc03e46d5519a673d296455c9671efd0e0fb9083d0f229 > "$work/1798-transfer.json"
cmp "$work/1798-transfer.json" research/results/rtm-autoresearch-1798-transfer.json
python research/evaluations/rtm_trust_receipt_objective_score.py 0e04210a62770c7416087ceadc405f6514d4de0c33126bbe7a1f3af540c06905 > "$work/1800-objective.json"
cmp "$work/1800-objective.json" research/results/rtm-autoresearch-1800-objective.json
python research/evaluations/rtm_trust_receipt_commitment.py
python research/evaluations/rtm_trust_receipt_ceiling.py > "$work/1811-ceiling.json"
cmp "$work/1811-ceiling.json" research/results/rtm-autoresearch-1811-ceiling.json
python research/evaluations/rtm_trust_receipt_holdout_trial.py > "$work/1810-holdout.json"
cmp "$work/1810-holdout.json" research/results/rtm-autoresearch-1810-holdout.json
python research/evaluations/rtm_trust_receipt_break_even.py > "$work/1812-break-even.json"
cmp "$work/1812-break-even.json" research/results/rtm-autoresearch-1812-break-even.json
python research/evaluations/rtm_trust_receipt_direction.py > "$work/1813-direction.json"
cmp "$work/1813-direction.json" research/results/rtm-autoresearch-1813-direction.json
python research/evaluations/rtm_trust_receipt_preserve_score.py 3fbfb29b76898a120522ac720fdffcc6f03c3628b98488892b1a8534451ca4a4 > "$work/1815-preserve.json"
cmp "$work/1815-preserve.json" research/results/rtm-autoresearch-1815-preserve.json
python research/evaluations/rtm_trust_receipt_preserve_bound.py > "$work/1816-ceiling.json"
cmp "$work/1816-ceiling.json" research/results/rtm-autoresearch-1816-ceiling.json
python research/evaluations/rtm_trust_receipt_project.py
python research/evaluations/rtm_trust_receipt_project_score.py bd7e5f0c98bae25ef202f06902fe9234cb800645dd68cce613543d7ebe2b759e > "$work/1818-projection.json"
cmp "$work/1818-projection.json" research/results/rtm-autoresearch-1818-projection.json
python research/evaluations/rtm_trust_receipt_project_compare.py > "$work/1819-project-compare.json"
cmp "$work/1819-project-compare.json" research/results/rtm-autoresearch-1819-project-compare.json
python research/evaluations/rtm_trust_analog_memory.py
python research/evaluations/rtm_trust_analog_score.py 17ebab619291342252c40bec3271835df10ee3e6747df836398025f6ed33d5b9 > "$work/1821-analog.json"
cmp "$work/1821-analog.json" research/results/rtm-autoresearch-1821-analog.json
python research/evaluations/rtm_trust_analog_assess.py 1982c884f29b78d51c31056c2af2cb27b4b627e876a469c8ba14e7409a132913 > "$work/1823-writes.json"
cmp "$work/1823-writes.json" research/results/rtm-autoresearch-1823-writes.json
python research/evaluations/rtm_trust_analog_bound.py > "$work/1824-bound.json"
cmp "$work/1824-bound.json" research/results/rtm-autoresearch-1824-bound.json
python research/evaluations/rtm_trust_analog_residual_score.py 7c5f87ce410bca222c9a0425d0dd21b72a61a09d30ae7137a9fe5024b2b450e9 > "$work/1826-residual.json"
cmp "$work/1826-residual.json" research/results/rtm-autoresearch-1826-residual.json
python research/evaluations/rtm_trust_analog_policy.py 0a93df9944f201b94bce9c27d19c31fa9773ca68f87b2260669477440fca352e
python research/evaluations/rtm_trust_analog_check_score.py 0a93df9944f201b94bce9c27d19c31fa9773ca68f87b2260669477440fca352e eb2c536ee49b2908489d1601a3a3202a2eda46e14af3730e6eba2bd4a99cbd9a > "$work/1828-verify.json"
cmp "$work/1828-verify.json" research/results/rtm-autoresearch-1828-verify.json
python research/evaluations/rtm_trust_analog_check_bound.py cfcb36a97f290b4e5e8e2b08783fe84b28cf70bcd63cadc9969fd24e6d4c01a3 > "$work/1829-check-bound.json"
cmp "$work/1829-check-bound.json" research/results/rtm-autoresearch-1829-check-bound.json
python research/evaluations/rtm_trust_analog_posterior.py
python research/evaluations/rtm_trust_analog_posterior_score.py > "$work/1831-posterior.json"
cmp "$work/1831-posterior.json" research/results/rtm-autoresearch-1831-posterior.json
python research/evaluations/rtm_trust_analog_recovery.py > "$work/1832-recovery.json"
cmp "$work/1832-recovery.json" research/results/rtm-autoresearch-1832-recovery.json
python research/evaluations/rtm_trust_analog_learn_score.py bb144e94f5b8f2fb312693249564e8885bb7aef037b46f7adba4c5969bb5127f > "$work/1834-learn.json"
cmp "$work/1834-learn.json" research/results/rtm-autoresearch-1834-learn.json
python research/evaluations/rtm_trust_analog_learn_bound.py > "$work/1835-selective.json"
cmp "$work/1835-selective.json" research/results/rtm-autoresearch-1835-selective.json
python research/evaluations/rtm_trust_analog_location_bound.py c4197b4e1c94fdbe107c22b8d82409fba362fdb1d3e8073701168401a4cc7408 > "$work/1837-locations.json"
cmp "$work/1837-locations.json" research/results/rtm-autoresearch-1837-locations.json
python research/evaluations/rtm_trust_analog_causes.py > "$work/1838-causes.json"
cmp "$work/1838-causes.json" research/results/rtm-autoresearch-1838-causes.json
python research/evaluations/rtm_trust_analog_tilt_score.py a75473f753c8ead5b284299c551d5f1717e54114011be800e68582a7aa34fe95 > "$work/1840-tilt.json"
cmp "$work/1840-tilt.json" research/results/rtm-autoresearch-1840-tilt.json
python research/evaluations/rtm_trust_analog_phase.py > "$work/1841-phase.json"
cmp "$work/1841-phase.json" research/results/rtm-autoresearch-1841-phase.json
python research/evaluations/rtm_trust_analog_supervise_score.py 2366e02c95001c9c1dfd859f232ecf6a443625d68de0caf7769a61f3020de783 > "$work/1843-supervise.json"
cmp "$work/1843-supervise.json" research/results/rtm-autoresearch-1843-supervise.json
python research/evaluations/rtm_trust_analog_contrast.py > "$work/1844-contrast.json"
cmp "$work/1844-contrast.json" research/results/rtm-autoresearch-1844-contrast.json
python research/evaluations/rtm_trust_analog_tied.py > "$work/1845-tied.json"
cmp "$work/1845-tied.json" research/results/rtm-autoresearch-1845-tied.json
python research/evaluations/rtm_trust_analog_direction_score.py 100b9e4b6cb3298d564da4fd09d8dc9ae1e694ffec535a4bcf7f041ab95e584a > "$work/1847-direction.json"
cmp "$work/1847-direction.json" research/results/rtm-autoresearch-1847-direction.json
python research/evaluations/rtm_trust_analog_visibility.py > "$work/1848-visibility.json"
cmp "$work/1848-visibility.json" research/results/rtm-autoresearch-1848-visibility.json
python research/evaluations/rtm_trust_analog_likelihood_score.py e01001b238a750ed9288cff8053be8fbbbf2402087d865b51b7be7272b40759a > "$work/1850-likelihood.json"
cmp "$work/1850-likelihood.json" research/results/rtm-autoresearch-1850-likelihood.json
python research/evaluations/rtm_trust_analog_allocate_score.py 7c130b2256d4e1407ebfabc79616c5af09a97f27cb4655c8cdf4e91845609bb1 > "$work/1852-allocation.json"
cmp "$work/1852-allocation.json" research/results/rtm-autoresearch-1852-allocation.json
python research/evaluations/rtm_trust_analog_allocate_bound.py > "$work/1853-threshold.json"
cmp "$work/1853-threshold.json" research/results/rtm-autoresearch-1853-threshold.json
python research/evaluations/rtm_trust_analog_benefit_score.py 20373cc2e675858c58eaa18d802b0820781d3306d705f14d195668a2a054dedd > "$work/1855-benefit.json"
cmp "$work/1855-benefit.json" research/results/rtm-autoresearch-1855-benefit.json
python research/evaluations/rtm_trust_analog_benefit_cross.py > "$work/1856-cross.json"
cmp "$work/1856-cross.json" research/results/rtm-autoresearch-1856-cross.json
python research/evaluations/rtm_trust_analog_benefit_mask.py > "$work/1857-mask.json"
cmp "$work/1857-mask.json" research/results/rtm-autoresearch-1857-mask.json
python research/evaluations/rtm_trust_analog_benefit_limit.py > "$work/1858-limit.json"
cmp "$work/1858-limit.json" research/results/rtm-autoresearch-1858-limit.json
replay_cause_result scalar 1687-scalar
replay_cause_result certificate 1688-certificate
```

전체 모델 검산과 학습 재현에는 Qwen/Qwen3.5-0.8B-Base의 리비전 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`이 필요하다. 위 셸에서 `MODEL`에 로컬 체크포인트 디렉터리를 지정한다. 같은 계산 환경에서 학습 스크립트는 기존 예측 파일을 덮어쓰지 않고 배열 단위 일치를 검사한다. 다른 하드웨어나 라이브러리에서는 부동소수점 차이가 생길 수 있다.

```sh
replay_cause_result attention 1668-probe "${MODEL:?Set MODEL to the local checkpoint directory}"
python research/evaluations/rtm_trust_cause_attention_fit.py "$MODEL"
replay_cause_result interaction 1672-probe "$MODEL"
python research/evaluations/rtm_trust_cause_interaction_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_states_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_schedules.py "$MODEL"
python research/evaluations/rtm_trust_cause_transfer.py "$MODEL"
python research/evaluations/rtm_trust_cause_conditional_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_neutral_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_reply_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_reply_discount.py "$MODEL"
python research/evaluations/rtm_trust_cause_reply_paired_reader.py "$MODEL"
python research/evaluations/rtm_trust_cause_reply_adjust.py "$MODEL"
python research/evaluations/rtm_trust_cause_reply_frozen.py "$MODEL"
python research/evaluations/rtm_trust_cause_stop.py "$MODEL"
python research/evaluations/rtm_trust_cause_stop_frozen.py "$MODEL"
python research/evaluations/rtm_trust_cause_three.py "$MODEL"
python research/evaluations/rtm_trust_cause_sensitivity.py "$MODEL"
python research/evaluations/rtm_trust_cause_fault_floor.py "$MODEL"
python research/evaluations/rtm_trust_cause_phase_balance.py "$MODEL"
python research/evaluations/rtm_trust_cause_consecutive_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_consecutive_norm.py "$MODEL"
python research/evaluations/rtm_trust_cause_norm_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_scale_cross.py "$MODEL"
python research/evaluations/rtm_trust_cause_slots.py
python research/evaluations/rtm_trust_cause_slot_fit.py "$MODEL"
replay_cause_result slot_query 1786-query "$MODEL"
python research/evaluations/rtm_trust_cause_slot_query_fit.py "$MODEL"
python research/evaluations/rtm_trust_cause_slot_damage.py "$MODEL"
python research/evaluations/rtm_trust_receipt_single.py
python research/evaluations/rtm_trust_receipt_head.py "$MODEL"
python research/evaluations/rtm_trust_receipt_objective.py "$MODEL"
python research/evaluations/rtm_trust_receipt_holdout.py "$work/receipt" --replay
python research/evaluations/rtm_trust_receipt_frozen.py "$MODEL"
python research/evaluations/rtm_trust_receipt_preserve.py "$MODEL"
python research/evaluations/rtm_trust_analog_fit.py "$MODEL"
python research/evaluations/rtm_trust_analog_residual.py "$MODEL"
python research/evaluations/rtm_trust_analog_verify.py "$MODEL"
python research/evaluations/rtm_trust_analog_learn_fit.py "$MODEL"
python research/evaluations/rtm_trust_analog_locations.py "$MODEL"
python research/evaluations/rtm_trust_analog_tilt_fit.py "$MODEL"
python research/evaluations/rtm_trust_analog_supervise.py "$MODEL"
python research/evaluations/rtm_trust_analog_direction.py "$MODEL"
python research/evaluations/rtm_trust_analog_likelihood.py "$MODEL"
python research/evaluations/rtm_trust_analog_allocate.py "$MODEL"
python research/evaluations/rtm_trust_analog_benefit.py "$MODEL"
replay_cause_result grid 1689-grid "$MODEL"
```
