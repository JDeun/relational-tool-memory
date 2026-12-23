# 과거 판단을 언제 다시 쓸까

[연구 개요](../README.md) · [내부 신호의 방향](sign-transfer.md) · [추가 확인이 잘못된 경우](audit-memory.md) · [실험 등록과 결과 원장](experience-trust-followup.md#r1105-세-모델의-누적-학습과-판독-결과)

과거 경험에 근거한 **판단을 얼마나 오래 유지할지** 살펴본 개발 실험이다. 도구가 달라진 상황과 검사 장치가 고장 난 상황은 처음에는 비슷해 보일 수 있다. 실제 규칙이 바뀌었다면 이전 규칙을 고집하면 손해다. 검사 장치가 고장 났다면 이전 규칙을 유지하는 편이 유리할 수 있다.

## 결과를 읽는 법

새 관측이 과거와 다를 때는 두 질문을 구분해야 한다. 실제로 변화가 생겼는가? 그 변화가 이번 도구의 결과까지 바꾸는가? 변화 여부를 잘 맞혀도 도구의 결과에 영향이 거의 없는 요청에서만 맞히면 최종 오차는 커질 수 있다.

쌍선형 직접 계산에서 두 번째 질문을 학습에 반영하자 16가지 학습 순서 모두에서 단순 감지 학습보다 전체 오차가 줄었다. 규칙이 바뀐 동안에는 16회 모두 오차가 커졌다. 이 차이는 같은 384개 이력에서 훈련 순서만 바꿔 측정했다. 모델 내부 보정의 우위는 아직 입증되지 않았다.

## 실험 범위

- OLMo 1B, Qwen 2B, Gemma E2B에서 모델 내부 쓰기가 만들어 낸 세 원인 점수를 고정했다. 같은 관측을 사용한 선형·쌍선형 직접 학습에도 같은 후속 처리를 적용했다.
- 세 집합은 총 384개 이력, 이력마다 64개 요청과 추가 확인 8개로 구성된다. 같은 24,576개 요청을 재사용했다. 반복 실험이 독립 표본을 늘리지는 않는다.
- 과거 관측과 개별 판단을 분리했다. 하나의 판단을 철회해도 원관측은 남는다. 이 실험에서 점수의 기간을 정하는 계산은 모델 외부에서 수행했다.
- 양수인 Brier 이득은 대조보다 확률 예측 오차가 작다는 뜻이다. 채택에는 각 집합에서 모든 대조보다 0.0005 이상 개선, 보정 제거 대비 95% 구간 하한 양수, 미학습 조건과 변화·복귀 구간별 기준 통과가 필요하다.

## 측정한 결과와 수학적 한계

| 질문 | 관찰 또는 결론 | 근거 |
|---|---|---|
| 이전 점수를 계속 누적해도 되는가? | 출처가 맞은 구간에서 검사 고장 중에는 세 모델 모두 제거 대비 평균 오차가 줄었다. 규칙 변경 중에는 OLMo와 Qwen에서 오차가 커졌다. | [누적과 제거](../research/results/rtm-autoresearch-1105-internal.json) |
| 이전 점수를 나중에 빼면 효과도 없어지는가? | 이미 바뀐 상태에 영향이 남았다. 최근 네 번의 보정만 적용해 재계산하자 만기 후 철회 유무에 따른 차이가 사라졌다. 이 조치만으로 최선의 직접 계산을 앞서지는 못했다. | [차분](../research/results/rtm-autoresearch-1569-expiry.json) · [재계산](../research/results/rtm-autoresearch-1571-window.json) |
| 추가 확인 때만 기억 비중을 바꾸면 충분한가? | 네 가지 고정 예측에 한해 정답을 아는 최적 비중도 아홉 비교 모두 기준 미달이었다. | [변경 빈도별 상한](../research/results/rtm-autoresearch-1572-limits.json) |
| 개별 판단을 골라 두면 가능한가? | 매 요청에 최근 네 판단을 독립적으로 약화하고 전 구간 누적도 고를 수 있으면 세 모델 모두 이론적 여지가 있다. 실제로 정답 없이 이런 선택이 가능한지는 별도 문제다. | [쓰기별 상한](../research/results/rtm-autoresearch-1574-corners.json) |
| 새 관측이 누적을 지지할 때 다시 읽으면? | 중지 후 처음 다시 읽은 위치에서 세 모델 모두 단기 대비 평균 오차가 줄었다. 이력별 재표집 구간은 모두 0을 포함했다. 같은 위치에서 두 직접 학습의 누적 예측이 세 모델보다 평균 오차가 작았다. | [재사용](../research/results/rtm-autoresearch-1576-reuse.json) · [지속 시간](../research/results/rtm-autoresearch-1579-duration.json) |
| 관측 우도비 기준점을 바꾸면 되는가? | 단기와 누적 두 예측이 고정된 경우 우도비에 따른 모든 단조 가중치의 이득 상한이 음수였다. | [단조 정책 상한](../research/results/rtm-autoresearch-1577-calibration.json) |
| 원인별로 과거 판단을 다시 검토하면? | 출처 일치 시 규칙 변경과 검사 고장 두 구간에서 세 모델 모두 내부 보정 제거 대비 평균 오차가 줄었다. 전체 아홉 비교에서 보정 제거 대비 95% 구간은 0을 포함했고 최선의 직접 계산이 앞섰다. | [원인별 재검토](../research/results/rtm-autoresearch-1581-review.json) |
| 시작 시점 분포도 개선하면? | 기존 검토와 비교하면 아홉 경우 모두 오차가 줄었다. 같은 시점 분포에서 내부 보정을 끄면 세 모델 모두 전체 평균 오차가 더 낮았다. | [상태 분포를 맞춘 대조](../research/results/rtm-autoresearch-1583-onset.json) |
| 이전 버전보다 나아진 이유는? | 시점 분포만 바꾼 이득은 +0.00009043이었다. 같은 분포에서 내부 보정의 기여가 달라진 정도는 세 모델 모두 절댓값 0.0000031 미만이었다. | [이득 분해](../research/results/rtm-autoresearch-1584-attribution.json) |
| 변화가 일어났을 확률을 유지하고 원인만 바꾸면? | 이전 방식보다 안정 구간의 손해는 세 모델에서 줄었다. 반면 실제 규칙 변경 중 출처가 맞을 때는 세 모델 모두 보정을 끈 쪽이 평균상 나았다. | [구간별 확률 보존](../research/results/rtm-autoresearch-1586-preserve.json) |
| 현재의 원인별 검토를 거친 점수만 골라 약화하면? | 정답을 알고 구간별로 독립 선택해도 아홉 비교 중 일곱 곳에서 상한이 목표에 못 미쳤다. 세 모델 모두 최소 한 집합에서 미달했다. | [조합별 상한](../research/results/rtm-autoresearch-1588-range.json) |
| 실제 원인만 정확히 알려 주면 충분한가? | 변화 시점을 완벽히 알고 현재 구간별 확률을 보존할 때, 원인을 100% 맞혀도 최고 대조를 0.0005 이상 앞선 것은 한 집합이다. | [원인 정보의 가치](../research/results/rtm-autoresearch-1590-cause.json) · [판별 정확도와 강도](../research/results/rtm-autoresearch-1591-threshold.json) |
| 변화 자체를 알아차리면? | 실제 변화가 진행 중일 때 그 사실을 정확히 알려 주는 진단에서는 원인을 숨겨도 세 집합 모두 평균 이득 0.0005를 넘었다. 실제 모델의 감지 능력은 별도 검증 대상이다. | [활성 여부와 원인 분리](../research/results/rtm-autoresearch-1593-condition.json) |
| 실제 변화를 알려 주지 않으면? | 내부 점수로 활성 확률만 바꾸자 세 모델 모두 변화 여부 오차는 평균상 작아졌고 도구 오차는 커졌다. 두 지표의 전체 95% 구간은 모두 0을 포함했다. | [활성 확률만 조절](../research/results/rtm-autoresearch-1595-activity.json) |
| 변화 감지가 나아져도 도구 예측에 도움이 안 된 이유는? | 정상과 변화 중의 예측 차이가 큰 요청에 더 큰 비중을 주면 세 모델에서 감지 이득의 평균이 음수였다. 두 예측을 정답에 맞춰 매번 섞어도 아홉 조건 중 여덟 곳은 기준 미달이다. | [오차 분해와 상한](../research/results/rtm-autoresearch-1596-detection.json) |
| 변화 판단의 학습 목표를 바꾸면? | 도구 예측 차이의 제곱을 가중치로 쓴 쌍선형 직접 계산은 단순 감지 학습보다 세 집합에서 모두 도구 오차를 줄였다. 기존 최선 대조에는 세 집합 모두 미달했다. | [학습 목표 비교](../research/results/rtm-autoresearch-1599-utility.json) |
| 같은 가중 학습을 모델 내부에서 실행하면? | 세 모델 모두 내부 보정을 끄면 평균 도구 오차가 조금 커졌지만 세 구간 모두 0을 포함했다. 같은 가중 쌍선형 계산보다 오차가 줄어든 모델은 OLMo 하나였다. | [세 모델 비교](../research/results/rtm-autoresearch-1600-utility.json) |
| 민감도와 요청의 대응이 중요했나? | 쌍선형 직접 계산에서 대응을 유지하면 전체 도구 오차가 임의 배정 31개 중 30개보다 작았다. 이득은 주로 안정 구간에서 나왔고 집합별로 순위 차이가 컸다. | [가중치 순열 비교](../research/results/rtm-autoresearch-1602-permutation.json) |
| 학습 순서가 달라도 이득이 유지되나? | 16개 순서 모두 단순 감지와 균등 배정보다 전체 오차가 줄었다. 단순 감지와 비교하면 규칙 변경 중에는 16회, 검사 고장 중에는 15회 오차가 커졌다. 기존 최선에는 모두 미달했다. | [순서별 비교](../research/results/rtm-autoresearch-1604-order.json) |
| 변화 중 감지 손실을 늘리는 방향을 학습에서 줄이면? | 가중 학습 대비 변화 중 도구 오차를 줄인 경우가 16회 중 2회였다. 무작위로 보호 위치를 고른 대조 대비 평균 이득도 음수였다. | [갱신 제약 검증](../research/results/rtm-autoresearch-1606-guard.json) |
| 새 관측이 원인 판단을 바꿀 때 과거 쓰기를 약화하면? | 변화 중 OLMo와 Qwen의 평균 오차가 같은 감쇠를 쓴 쌍선형 직접 계산보다 작았다. 전체 평균에서는 세 모델 모두 쌍선형보다 오차가 컸다. | [관측 기반 감쇠](../research/results/rtm-autoresearch-1608-decay.json) |
| 변화 확률 50% 이상에서만 내부 쓰기를 고르면? | 요청 1,267개 중 954개는 실제 변화 중이었다. 세 모델 모두 선택된 요청과 전체 요청에서 쌍선형만 쓸 때보다 오차가 컸다. | [선택적 쓰기](../research/results/rtm-autoresearch-1610-select.json) |
| 선택 규칙의 손해는 언제 생겼나? | 50% 기준에 새로 진입한 222개 요청의 현재 쓰기에 전체 순손해 중 약 70%가 귀속됐다. 한 단계 지연의 전체 이득 구간은 세 모델 모두 0을 포함했다. | [현재·과거 분리](../research/results/rtm-autoresearch-1612-split.json) |
| 진입할 때만 내부 신호의 방향을 바꾸면? | Qwen의 전체 평균은 쌍선형보다 소폭 나아졌지만 구간이 0을 포함했다. 변화 중에는 세 모델 모두 쌍선형보다 오차가 컸다. | [진입 방향 비교](../research/results/rtm-autoresearch-1614-entry.json) |
| 진입할 때만 최적으로 조절해도 될까? | 고정한 신호들의 부호와 크기를 정답에 맞출 수 있어도 진입에 한정하면 아홉 비교 모두 목표 미달이다. 활성 확률 50% 이상인 모든 시점까지 넓히면 상한만으로는 판단할 수 없다. | [변경 위치별 상한](../research/results/rtm-autoresearch-1616-envelope.json) |
| 시점 분포를 반영해 재학습한 뒤 원인만 조정하면? | 세 모델 모두 내부 쓰기를 끈 경우보다 전체 평균은 나아졌다. 출처가 맞은 규칙 변경과 검사 고장 중에는 모두 오차가 커졌다. 강한 대조를 넘는 일관된 이득은 없었다. | [같은 행렬의 원인 보정](../research/results/rtm-autoresearch-1617-timed-cause.json) |
| 한 번만 쓸 판단과 누적할 판단을 나누면? | OLMo와 Qwen의 전체 평균은 같은 선택 조건을 쓴 네 직접 계산 조합보다 나아졌지만 95% 구간은 모두 0을 포함했다. 실제 변경과 고장 중에는 세 모델 모두 내부 보정을 끈 쪽이 더 정확했다. | [두 경로 비교](../research/results/rtm-autoresearch-1619-dual.json) |
| 변화 확률이 50%를 넘을 때만 보정을 끄면? | 검사 고장 시 출처가 일치한 OLMo와 Qwen의 초과 오차는 약 절반 줄었다. 안정·복귀 구간에 손해가 생겨 세 모델 모두 전체 평균 오차가 커졌다. | [통과 시점 분해](../research/results/rtm-autoresearch-1621-transition.json) |
| 관측이 검사 고장을 더 지지할 때만 끄면? | OLMo와 Qwen에서 고장 때 개선의 약 88%를 보존했지만 안정 구간 손해도 약 90% 남았다. 전체 평균 오차는 세 모델 모두 커졌다. | [원인 방향 대조](../research/results/rtm-autoresearch-1623-fault.json) |
| 선택한 출력의 강도만 줄이면 충분한가? | 매 요청 정답으로 강도를 정해도 최선 대조 대비 이득 상한은 0.000490 미만이었다. R1618에서 선택한 판독과 저장 상태를 고정한 경우다. | [강도 상한](../research/results/rtm-autoresearch-1624-attenuation.json) |
| 임시 규칙이 적용되는 동안에만 보정을 누적하면? | 종료 후에도 계속 남기는 경우보다 OLMo와 Qwen의 복귀 구간 오차는 작아졌다. 실제 변경 중에는 현재 점수만 쓸 때보다 오차가 커졌다. | [규칙별 만료](../research/results/rtm-autoresearch-1626-rule.json) |
| 추가 확인이 과거 판단을 지지할 때만 다시 쓰면? | 출처 일치 규칙 변경 중에는 세 모델 모두 전부 누적보다 나았지만 전체 평균은 현재만 사용하거나 확인 시각만 이용할 때보다 나빴다. | [추가 확인의 방향과 재사용](../research/results/rtm-autoresearch-1628-confirmation.json) |
| 동일 지점의 재확인으로 실제 변경과 정상을 구별할 수 있는가? | 현재 필터에서 원검사 결과를 고정하면 3,072회 모두 두 가설의 상대 가능도가 유지됐다. 원검사의 방향만으로 바꿔도 전체 도구 오차는 줄지 않았다. | [조건부 구분 한계](../research/results/rtm-autoresearch-1630-identify.json) |
| 같은 횟수로 다른 지점을 확인하면? | 3,072회 중 2,303회에서 정상과 규칙 변경을 구별할 정보가 있는 다른 지점이 있었다. 이 결과는 필터의 기대치다. | [지점별 기대 정보량](../research/results/rtm-autoresearch-1631-alternative.json) |
| 확인 지점을 실제로 바꾸면? | 통제된 파서에서 확인한 3,072건은 같은 지점의 오차 0.12084에서 정상 대 변경 구분 0.10870, 예상 도구 오차 기준 0.10319로 낮아졌다. 검사 고장 중에는 반대 방향이었다. | [지점별 실측](../research/results/rtm-autoresearch-1634-probe.json) |
| 확인 결과를 다음 요청에도 계속 반영하면? | 5% 오류율을 가정한 24,576건에서 오차가 0.172736에서 0.170194로 낮아졌다. 평균 개선의 약 93%는 확인 시점 자체에서 생겼다. 내부 어댑터 고유 효과는 별도다. | [연속 확인 결과](../research/results/rtm-autoresearch-1636-rollout.json) |
| 과거 확인 자체를 저장하면 다음 요청에 도움이 되는가? | 도구 오차 기준에서 첫 확인 뒤 현재 확인이 없는 15,746건의 Brier가 과거 확인을 지웠을 때보다 0.000848 낮았다. 두 지점 선택법 사이의 저장 효과 차이는 불확실하다. | [저장과 선택 분리](../research/results/rtm-autoresearch-1641-retained.json) |
| 과거 확인을 위치 선택과 예측 양쪽에 다 써야 할까? | 확인 위치를 고를 때 과거 답을 숨겨도 이후 확인이 없는 요청에서 예측에 과거 답을 쓴 이득은 +0.000784였다. 위치 선택에 과거 답을 쓴 추가 이득은 불확실했다. | [두 사용처의 교차 비교](../research/results/rtm-autoresearch-1643-crossed.json) |
| 확인 답이 연속으로 세 번 뒤집히면 알아차릴까? | 반전 가능성을 추정하면 무조건 수용보다 전체 오차가 줄고 정상화 뒤 무시보다 나았다. 산발 오류와 전부 반전에서는 무시가 나았다. 같은 위치에서 전달만 바꾼 개발 실험이다. | [전달 오류와 복귀](../research/results/rtm-autoresearch-1645-reversals.json) |
| 오류 감지에 유리한 곳을 다시 확인하면? | 연속 오류 중 반전 감지와 도구 예측이 나아졌다. 원본에서는 손해가 났고 네 조건 평균은 고정 위치에 미달했다. | [진단용 확인 위치 비교](../research/results/rtm-autoresearch-1647-diagnostic.json) |

상한은 매 요청의 정답이나 이후 정보를 볼 수 있도록 완화한 조건이다. 상한이 작아도 이 한계는 해당 후보 집합과 개발 자료에만 적용된다. 개발 평가에서 보인 부분 이득은 독립 시험에 성공했다는 근거가 될 수 없다.

## 규칙 변화와 검사 고장을 구별하는 검사를 고르면 어떨까

[사전 선택](../research/results/rtm-autoresearch-1859-excursion.npz)에서 두 원인이 서로 다른 응답을 낼 것으로 기대되는 위치를 고르고, [한 위치의 답만 사용한 결과](../research/results/rtm-autoresearch-1860-excursion.json)를 도구 예측 오차 감소가 가장 클 것으로 기대되는 위치와 비교했다. 동일한 로컬 검사 기록 3,072건을 재사용했다. 5% 오류를 가정했을 때 출처가 맞고 실제로 두 원인 중 하나가 발생한 200건에서 조건부 원인 Brier가 0.129250에서 0.107123으로 줄었다. 전체 검사 기회의 도구 Brier는 0.102012에서 0.118932로 늘었다. 두 지표의 대상이 다르다. 한 단계의 직접 선택 실험이며 장기간 누적이나 내부 RTM의 이득은 검증하지 않았다.

[도구 예측 손해를 제한한 선택](../research/results/rtm-autoresearch-1861-allowance.npz)은 예상 Brier 손해가 0.00025 이내인 후보 중 두 원인을 더 잘 가르는 지점을 골랐다. [실제 차이](../research/results/rtm-autoresearch-1862-allowance.json)는 5% 오류로 다시 계산한 도구 정책보다 전체 도구 오차가 0.000159 작고, 기존 정책보다는 0.000144 컸다. 두 차이의 95% 구간 모두 0을 포함했다. 예상 손해를 제한한 것만으로 원인 구분과 도구 예측이 함께 개선되지는 않았다.

[이력당 여덟 번씩 답을 누적한 실험](../research/results/rtm-autoresearch-1864-later.json)에서도 두 목표가 갈렸다. 원인 구분을 우선하면 출처가 맞고 규칙 변화나 고장이 발생한 1,291건에서 조건부 원인 Brier가 0.197181에서 0.171360으로 줄었다. 전체 24,576건의 도구 Brier는 0.170194에서 0.172465로 늘었다. 도구 손해를 제한한 방식은 0.170120으로 차이가 불확실했다. 기존 개발 기록에 직접 계산을 적용한 결과다. 세 방식 모두 과거 답을 유지하므로 기억을 지운 대조는 R1641을 참조한다.

[이전 이력을 고정하고 검사 하나만 바꾼 결과](../research/results/rtm-autoresearch-1866-fork.json), 원인 우선 선택이 검사 다음부터 다음 검사 직전까지 출처가 맞는 변화·고장 836건의 조건부 원인 오차를 0.023068 줄였다. 반면 후속 15,746건의 도구 오차 개선은 0.000073으로 불확실하고 현재 검사한 3,072건의 도구 오차는 0.016895 늘었다. 도구 기준으로 선택한 마지막 답을 가리면 규칙 변화와 고장 중에는 후속 도구 오차가 커지고 규칙 복귀 뒤에는 줄었다. 실제 복귀 시점은 사후 분석에만 쓰며 예측할 때는 알 수 없다.

[복귀를 추정해 마지막 답을 약화한 실험](../research/results/rtm-autoresearch-1868-return.json)에서 임시 규칙 종료 확률만큼 마지막 답의 효과를 줄였다. 실제로 규칙이 복귀한 요청에서 평균 22.27% 약화했고 도구 오차가 0.000053 줄었지만, 후속 전체에서는 0.000003 늘었다. 두 추정의 95% 구간이 모두 0을 포함해 채택하지 않았다.

[약화율 보정의 상한](../research/results/rtm-autoresearch-1869-return-bound.json)을 계산할 때는 개발 정답을 모두 사용했다. 복귀 확률 세 가지와 경과 시간 각각에 비감소 함수를 적용하고 고정 가중치로 혼합하면 세 집합의 개선 상한은 0.000082, 0.000090, 0.000224다. 이 자료에서 채택 기준 0.0005를 넘으려면 해당 함수군 밖의 판단이 필요하다. 요청별로 정답을 보고 두 방식 중 하나를 고르면 세 집합에서 모두 0.0012 이상이 가능하나 실제로 그런 판단을 학습할 수 있는지는 별도 문제다.

[검사마다 한 번씩 신뢰 여부를 정하는 상한](../research/results/rtm-autoresearch-1872-interval-bound.json)은 개발 정답을 보고 유지 또는 무시만 골라도 세 집합 모두 0.0005를 넘었다. [실제 갱신 실험](../research/results/rtm-autoresearch-1874-reopen.json)에서는 새 관측이 최근 전달값을 얼마나 뒷받침하는지에 따라 답을 약화하거나 다시 썼다. 전달값을 일부러 뒤집은 경우 항상 믿는 것보다 후속 오차가 0.000521 줄었다. 원본과 반전을 9 대 1로 섞은 기대 오차는 오히려 0.000023 늘었다. 이 비율은 실험 가정이다.

[고장 가설을 보호한 결과](../research/results/rtm-autoresearch-1876-shelter.json), 10% 반전 혼합 조건에서 최근 답을 일괄적으로 약화하는 갱신 방식보다 실제 고장 중의 후속 오차가 0.002070 줄었다. 그러나 항상 답을 수용하는 대조보다 아직 0.000315 컸다. 고장일 때 도구가 성공할 확률만 보호하는 것보다 고장 가설 자체의 확률까지 보존하는 조치가 중요했다. 전체 후속 개선은 불확실해 채택하지 않았다.

[최근 전달값을 가린 상태에서 고장 확률을 추정](../research/results/rtm-autoresearch-1879-relative.json)하면 두 전달 조건에 같은 보호율을 적용할 수 있다. 혼합 고장 구간에서 일반 갱신 대비 0.000928 개선했지만 후속 전체에서 20% 고정 약화보다 0.000037 악화했다. [정답을 보고 보호율을 고른 상한](../research/results/rtm-autoresearch-1880-relative-bound.json)도 항상 수용 대비 세 집합 모두 0.0004 미만이었다. 이 한계는 일반 갱신과 고장 확률 보존 예측 사이를 섞는 경우에 해당한다.

[Qwen3.5-0.8B-Base의 어텐션에 두 시점의 정보를 따로 쓴 결과](../research/results/rtm-autoresearch-1883-temporal.json), 10% 반전 혼합에서 쓰기 제거 대비 실제 고장과 규칙 복귀 시 오차가 줄고 규칙 변화 시에는 늘었다. 전체 도구 이득은 −0.0000016이었다. [같은 행렬의 직접 근사](../research/results/rtm-autoresearch-1885-temporal-cross.json)와 실제 판독 가운데 정답에 따라 고를 때에도 근사 대비 집합별 최대 이득은 0.000026 미만이었다. 실제 모델로 학습을 재현하려면 [Qwen 체크포인트](cause-attention.md)를 지정해 `python research/evaluations/rtm_carry_probe_temporal.py "$MODEL"`과 `python research/evaluations/rtm_carry_probe_temporal_cross.py "$MODEL"`을 실행한다.

[훈련 때도 평가와 같은 방식으로 확인 대상을 고른 실험](../research/results/rtm-autoresearch-1889-aligned-fit.json)에서 규칙 변화 시 손실이 일부 줄었지만 여전히 내부 기억 제거보다 불리했다. 후속 요청 15,746건에서 확인 응답 하나가 뒤집힐 확률을 10%로 둔 평균 제곱 오차는 내부 0.170313, 직접 곱 0.170309, 고정 20% 약화 0.170261이었다. [정답을 미리 가정한 상한](../research/results/rtm-autoresearch-1890-temporal-bound.json)은 가중치 범위의 제약만으로 실패가 설명되지는 않음을 보인다. 이 상한은 학습 가능한 성능을 뜻하지 않는다. 새 가중치의 재현 명령은 `python research/evaluations/rtm_carry_probe_aligned_fit.py "$MODEL"`이다.

[성공과 실패의 표기를 바꿔도 원인별 신뢰도를 유지한 실험](../research/results/rtm-autoresearch-1892-invariant.json)은 같은 자료에서 내부 판독 0.170310, 직접 곱 0.170307이었다. 내부 판독은 일반 갱신보다 검사 장치 고장 시 오차가 작았지만 실제 규칙 변경 시에는 컸다. 직접 곱과의 전체 차이는 불확실했고 채택 기준에 미달했다. 훈련은 `python research/evaluations/rtm_carry_probe_invariant.py "$MODEL"`로 재현한다.

[예측에 미치는 영향으로 훈련 가중치를 바꾼 실험](../research/results/rtm-autoresearch-1894-impact.json)은 같은 개발 자료의 세 집합 모두에서 이전 내부 판독과 직접 곱보다 오차가 소폭 늘었다. 학습은 `python research/evaluations/rtm_carry_probe_impact.py "$MODEL"`로 재현한다.

[후속 증거의 방향을 문장으로도 준 실험](../research/results/rtm-autoresearch-1896-context.json)은 후속 예측 오차 0.1703064로 같은 방향을 쓴 직접 곱보다 평균 .0000130 작았다. 95% 구간은 0을 포함했고 고정 20% 약화보다 오차가 컸다. [문장 선택만 바꾸는 상한](../research/results/rtm-autoresearch-1897-context-bound.json)은 같은 행렬에서 후속 .00000072였다. 학습은 `python research/evaluations/rtm_carry_probe_context.py "$MODEL"`로 재현한다.

[증거 문장을 두 기억 위치보다 앞에 둔 실험](../research/results/rtm-autoresearch-1899-prefix.json)에서는 기억 위치의 은닉 상태가 달라졌지만 후속 예측 오차가 이전보다 .00000187 커졌다. [세 경로 선택 상한](../research/results/rtm-autoresearch-1900-prefix-bound.json)은 1.89배로 늘어도 .00000136에 그쳤다. 학습은 `python research/evaluations/rtm_carry_probe_prefix.py "$MODEL"`로 재현한다.

[동사 한 토큰과 문장 위치를 통제한 비교](../research/results/rtm-autoresearch-1902-paraphrase.json)에서 내부 가중치는 고정했다. 앞 문장을 올바른 방향으로 주면 반대 방향 대비 후속 이득이 .00000005였다. 95% 구간에 0이 들어가며 유지 문장과도 차이가 작았다. `python research/evaluations/rtm_carry_probe_paraphrase.py "$MODEL"`로 다시 읽을 수 있다.

[과거 오류가 누적되는 조건](../research/results/rtm-autoresearch-1905-delivery.json)은 24,576개 요청에서 여덟 번 받은 응답의 해석 256개를 모두 비교한다. 10% 혼합 가정에서 독립 반전을 가정할 때보다 오류가 이어지는 경우를 고려한 직접 계산의 Brier가 .000220 줄었다. 한 구간만 오류일 수 있다고 가정한 대조가 더 낮은 평균 오차를 냈다. 같은 목표를 반복 채점했고 내부 모델의 이득은 별도 검증 대상이다.

[오류 과정을 미리 안다면](../research/results/rtm-autoresearch-1906-delivery-oracle.json) 해당 과정의 직접 필터로 얻는 혼합 대비 이득은 .000294였다. 모든 오류 위치를 알고 원본을 사용할 경우 .001437이었다. 실제로 얻을 수 있는 정보량을 확인하는 데는 개별 기록을 다시 조회하는 시험이 필요하다.

[네 번째 확인 시점에 원본 한 건만 재검증한 모의 시험](../research/results/rtm-autoresearch-1908-review.json)에서 가장 의심스러운 기록은 19.63%가 실제로 뒤집혀 있었다. 현재 예측에 영향이 큰 기록은 10.62%만 뒤집혀 있었지만 이를 확인할 때 이후를 포함한 오차가 .000184 작았다. 최신 기록을 확인하는 방식과는 우열이 불확실했다. 이 결과는 직접 계산의 개발 시험이다.

[조회 위치 선택의 한계](../research/results/rtm-autoresearch-1909-review-bound.json)는 같은 네 번째 확인 시점에 한 번 고르되 미래 정답까지 알 때, 예측 영향 기준 대비 .000778이었다. 이는 실제 모형이 관측만으로 달성한 성능을 뜻하지 않는다.

[Qwen 내부에서 원본을 확인할 기록을 고른 결과](../research/results/rtm-autoresearch-1913-policy.json), 네 번째 확인부터 10,167건의 오차는 내부 .149963, 학습한 직접 곱 .149923, 확인 결과의 즉시 영향을 계산한 방식 .149921이었다. 다음 요청부터 관찰된 작은 개선은 확인 시점의 손해를 상쇄하지 못했다. `python research/evaluations/rtm_carry_delivery_policy.py "$MODEL"`로 다시 훈련한다.

[첫 시점만 조건부 기대 손실로 바꾼 실험](../research/results/rtm-autoresearch-1916-expected.json)에서는 앞선 내부 모델보다 바로 그 시점의 오차는 줄었고 이후에는 늘었다. 전체 20개 방식 가운데 즉시 영향이 가장 낮은 평균 오차를 보였다. [기존 후보만 섞는 상한](../research/results/rtm-autoresearch-1914-policy-bound.json)과 별도로 평가했다. 재훈련은 `python research/evaluations/rtm_carry_delivery_expected.py "$MODEL"`로 실행한다.

## 원본을 한 번만 확인한다면

[독립 시험](../research/results/rtm-autoresearch-1929-transfer.json)에서는 로컬 HTTP·MCP 도구에서 256개 새 이력의 요청 16,384건을 받았다. 네 번째 확인 시점부터 남은 6,576건이 주 평가 대상이었다. 각 이력에서 전달 오류의 가능한 256가지 조합을 먼저 확률로 합쳤다. 실제 고객의 오류 빈도를 추정한 결과는 아니다.

| 네 번째에 확인한 기록 | 기존 시기의 실제 오류 비율 | 변경 시기의 실제 오류 비율 |
|---|---:|---:|
| 틀렸을 확률이 가장 큰 기록 | 19.30% | 20.45% |
| 현재 예측에 미치는 영향이 가장 큰 기록 | 10.77% | 10.92% |

두 번째 방식은 오류를 더 적게 찾았지만 확인 직후의 확률 예측 오차를 각각 .005896과 .003622만큼 줄였다. 두 시기 모두 이득의 95% 구간 하한이 양수였다. 그 다음 요청부터의 이득은 불확실했다. Qwen 내부에서 대상을 고른 주 후보는 같은 훈련 목적의 직접 곱보다 평균 오차가 각각 .000164와 .000125 컸다. [사전 등록과 판정](experience-trust-followup.md#r1929-독립-시험에서-확인할-기록의-선택-효과는-재현됐고-내부-후보는-탈락했다)에 구간과 원본을 정리했다.

[시점을 바꾼 실험](../research/results/rtm-autoresearch-1931-stopping.json)은 기존 개발 384개 이력의 전체 24,576건으로 돌아갔다. 즉시 영향이 .01 이상이면 확인하고 기회가 없으면 마지막에 확인했다. 고정된 여덟 시점 각각보다 오차가 작았지만 현재 들어온 응답만 고려한 규칙과는 우열이 불확실했다. [정답을 아는 낙관적 상한](../research/results/rtm-autoresearch-1932-stopping-bound.json)에서도 이 시점을 고정하고 확인 대상만 바꾸면 개선 폭이 .000322였다. 채택 기준 .0005에 미달하므로 시점 선택 자체를 학습한다.

[Qwen 내부에서 재확인 시점을 학습](../research/results/rtm-autoresearch-1935-stopping-policy.json)하자 기존 규칙과 비교해 13.45%의 경로에서 시점이 바뀌었다. 네 번째 고정보다 오차가 .000329 작았지만 내부 보정을 끄고 직접 규칙만 쓸 때보다 평균 오차가 .000011 컸다. 후자의 차이는 불확실했다. [한 개의 공통 기준값을 최적화](../research/results/rtm-autoresearch-1937-threshold.json)해도 개발 정답을 아는 경우의 이득 상한이 .000029였다. 재학습은 `python research/evaluations/rtm_carry_delivery_stopping_policy.py "$MODEL"`로 실행한다.

[지금 확인할 때와 기다릴 때의 차이를 직접 학습](../research/results/rtm-autoresearch-1941-advantage.json)하자 이전 내부 정책보다 오차가 .000012 줄었지만 불확실했다. 같은 목적의 소형 직접 신경망이 새 내부 정책보다 .000025 낮은 평균 오차를 보였다. [조정 크기별 상한](../research/results/rtm-autoresearch-1938-stopping-range.json)은 이전 정책을 그대로 켜거나 끌 때의 개선 여지가 .000109에 그쳤음을 보여 준다.

## 재확인 시점의 독립 시험

[새 요청 16,384건의 시험](../research/results/rtm-autoresearch-1953-timing-transfer.json)에서 주 후보와 직접 규칙에 동일한 한 번의 원본 조회를 허용했다. 평균 Brier는 작을수록 좋다.

| 방법 | 기존 시기 | 변경 시기 |
|---|---:|---:|
| 재확인 생략 | .173421 | .173509 |
| 네 번째 고정 | .173106 | .173300 |
| 직접 규칙 및 내부 제거 | .172914 | .172983 |
| Qwen 내부에서 시점 조정 | .172907 | .172978 |

내부 후보는 재확인을 생략할 때보다 오차를 줄였지만, 내부 보정을 끈 방식과의 차이는 두 시기 모두 불확실했다. 직접 규칙을 네 번째 고정과 비교하면 두 시기 모두 평균이 나아졌으나 95% 구간 하한이 양수인 경우는 변경 시기 하나였다. [사전 공개와 두 가설의 판정](experience-trust-followup.md#r1953-재확인-시점의-독립-시험-결과)에 전체 대조를 기록했다.

[개발 자료의 판독 방향 분석](../research/results/rtm-autoresearch-1955-advantage-direction.json)에서 내부 후보는 선택을 바꿀 수 있는 범위에서 99.64%의 가중 비율로 기다리는 방향의 신호를 냈다. [평균을 뺀 후속 개발 실험](../research/results/rtm-autoresearch-1958-centered.json)에서도 앞당기는 비율이 4.21%에 그쳤고 내부 제거 대비 우위를 얻지 못했다. 이 비율은 각 시점에서 나온 신호의 부호이며 실제로 기다린 경로의 비율과 다르다.

## 관측 이력이 바뀐 세 모델에서의 검증

[과거에 학습한 내부 가중치를 그대로 옮긴 실험](../research/results/rtm-autoresearch-1639-transfer.json)에서 OLMo 1B·Qwen 2B·Gemma E2B 모두 내부 원인 보정을 끈 쪽이 더 정확했다. 각각 24,576건의 **동일한** 개발 요청을 사용했다. 모델별 일반 입력 612건에서 최대 로짓 차이가 0이었으나 일반 능력 전체에 대한 보장은 아니다.

[최근 확인을 그대로 쓰거나 약화하는 범위로 제한](../research/results/rtm-autoresearch-1871-projection.json)하자 고장 복귀 구간에서 이득이 보였다. 이 구간 1,280건 중 고장 중에 마지막 확인을 한 요청 461건에 순이득의 [94% 이상](../research/results/rtm-autoresearch-1969-recovery-origin.json)이 집중됐다. 선형과 쌍선형 계산에도 같은 현상이 있었다. 실제 고장 상태를 숨기고 [관측으로 종료 확률을 추정](../research/results/rtm-autoresearch-1971-recovery.json)하면 두 그룹의 평균은 49.48%와 2.53%로 갈렸다. 후속 15,746건에서 내부 후보 세 개 모두 유지 대비 이득의 95% 구간이 0을 포함했다. 이 두 예측 사이에서 정답을 보고 최적으로 골라도 모든 모델과 집합에서 이득 상한이 .000103 미만이었다.

## 재확인 시점 학습의 후속 개발 실험

[확인을 미룬 손익을 분리](../research/results/rtm-autoresearch-1959-attribution.json)하자 이득과 손해가 대부분 상쇄됐다. [이번 응답만 뒤집어 비교](../research/results/rtm-autoresearch-1961-paired.json)하면 앞당기는 신호가 48.12%로 늘었지만 평균 오차는 커졌다. [기존 방향을 유지한 상한](../research/results/rtm-autoresearch-1962-paired-bound.json)이 첫 집합에서 목표에 미달했다. [두 응답을 함께 학습](../research/results/rtm-autoresearch-1964-contrast.json)하자 기존 규칙과 시점이 달라진 비율이 0.026%로 줄었다.

[확인의 효과가 지속되는 기간까지 기대 손실에 반영](../research/results/rtm-autoresearch-1967-duration.json)한 Qwen은 기존 규칙 대비 평균 Brier를 .00002310 줄였다. 세 집합 중 둘째에서는 손해였다. 같은 목표로 학습한 직접 내적이 평균 .00001373 더 낮았고 차이는 불확실했다. [공통 배율만 조절](../research/results/rtm-autoresearch-1968-scale-sweep.json)해서는 개발 정답을 보고 골라도 채택할 수 없다. 이 결과와 앞선 독립 시험은 자료가 다르다.

재학습하려면 Qwen3.5-0.8B-Base의 로컬 경로를 `MODEL`에 넣고 아래 재현 환경에서 `python research/evaluations/rtm_carry_delivery_contrast_policy.py "$MODEL"`과 `python research/evaluations/rtm_carry_delivery_duration_policy.py "$MODEL"`을 사용한다. 저장한 예측의 검산에는 모델이 필요하지 않다.

## 연속 오류와 독립 오류의 차이

같은 기계가 연속으로 잘못된 값을 보냈다면 인접한 기록도 다시 볼 이유가 생긴다. 서로 독립적인 입력 실수라면 이 추론의 근거가 약하다. [새 이력 256개와 로컬 도구 요청 16,384건](../research/results/rtm-autoresearch-1988-revision-transfer.json)에서 오류율을 20%로 맞추고 오류가 이어지는 정도만 바꿨다. 전달 오류는 모의했고, 같은 기록을 같은 시점에 한 번 확인했다.

| 관련 기록까지 재평가한 Brier 이득 | 기존 시기 | 변경 시기 |
|---|---:|---:|
| 지속 오류 | +.00023064 | +.00004579 |
| 독립 오류 | −.00000346 | −.00004901 |
| 두 이득의 차이와 95% 구간 | +.00023411 [+.00015590, +.00031661] | +.00009480 [+.00002960, +.00016167] |

두 조건의 차이가 재현됐다. 독립 오류에서 개별 손해의 구간은 모두 0을 포함했다. [개발 이력에서 확인한 차이](../research/results/rtm-autoresearch-1986-propagation.json)와 방향이 같다. [전달 과정과 위치별 영향](../research/results/rtm-autoresearch-1990-channel-effects.json)을 나눠 보니 독립 오류에서 인접한 기록까지 연관 지은 단계의 손해가 컸다. [관측으로 두 과정을 구분한 개발 실험](../research/results/rtm-autoresearch-1992-persistence-gate.json)에서 오류 유형의 추정은 나아졌지만, 그 확률이 절반을 넘을 때만 공동 갱신하면 항상 공동 갱신할 때보다 최종 예측 오차가 늘었다.

[두 갱신 방식 사이에서 정답을 보고 고르는 경우](../research/results/rtm-autoresearch-1993-persistence-bound.json)도 여섯 개발 조건에서 최대 이득이 .000313 미만이었다. 이 두 예측만 섞는 방법은 .0005 기준에 도달할 수 없다.

[같은 새 이력에서 52개 방식을 비교](../research/results/rtm-autoresearch-1983-duration-transfer.json)했다. Qwen 내부가 재확인 시점을 고르면 같은 학습 목표의 직접 계산보다 평균 오차가 .00002159, .00001459 컸다. 두 차이의 95% 구간 모두 0을 포함했다. [학습 목표 변경 효과](../research/results/rtm-autoresearch-1984-objective-difference.json)에서도 내부 판독이 더 나아졌다는 근거는 없었다. 이 후보는 채택하지 않았다.

예측을 직접 다시 생성하려면 R1981은 `python research/evaluations/rtm_carry_delivery_duration_features.py a2c51f1f7c241fc5a6ef8534d10ba4592c2e226730327dd8296aec9cac191629`, R1982는 `python research/evaluations/rtm_carry_delivery_duration_frozen.py "$MODEL" 283aa537c5e763b3f2f671f4ffe629bf3c2d3bdcf6daccd8dd544a84f03a2da5`을 사용한다. 아래 검산은 저장한 예측을 읽어 채점한다.

## 한 기록만 제외하면 얼마나 나아질까

[개발 기록 384개에서 정답을 보고 제외할 위치를 고르는 진단](../research/results/rtm-autoresearch-1995-withdrawal-bound.json)에서는 평균 Brier를 최대 .001611 줄일 수 있었다. 하지만 [실제로 잘못 전달된 위치만 제외](../research/results/rtm-autoresearch-1999-withdrawal-status.json)하면 정답까지 알아도 원래 혼합의 세 집합 모두 .0005에 미달했다. 위 첫 상한에는 올바르게 전달된 기록을 버려 우연히 정답을 맞히는 경우도 있다.

[Qwen이 원본을 한 번 재확인한 뒤 다른 기록을 잠시 제외하도록 학습](../research/results/rtm-autoresearch-1998-withdrawal-trial.json)했다. 집합별 128개 이력에서 원본과 여덟 개 모의 오류 경로를 사용했다. 같은 요청에서 나온 여러 경로는 이력 안에서 먼저 평균했다. 내부 판독은 직접 내적보다 오차가 작았지만, 유지 대비 전체 Brier 이득은 −.00000204 [−.00000592, +.00000128]이었다. [한 문턱 최적화](../research/results/rtm-autoresearch-2000-withdrawal-range.json)만으로는 기준에 도달하지 못했다.

[실제 오류 위치 하나를 원본으로 복원하는 진단](../research/results/rtm-autoresearch-2001-repair.json)에서 정답을 보고 고른 경우 세 집합 모두 .0005를 넘었다. 원본을 모두 수용할 때의 예측에 가장 가깝게 고르면 세 집합 모두 미달했다. 실제 판단에서는 원본이 숨겨져 있으므로 두 수치 모두 추가 정보가 있는 진단으로만 해석한다.

R1997을 재학습하려면 아래 환경에서 `python research/evaluations/rtm_carry_delivery_withdrawal_policy.py "$MODEL"`을 실행한다. R1996 입력은 먼저 생성하거나 저장된 파일을 사용한다.

## 기록 제외와 반대 가설을 학습한 결과

[Qwen의 내부 판독과 대조군을 합친 24개 방식](../research/results/rtm-autoresearch-2004-replay-trial.json)에서 기존 기록을 잠시 제외하거나 반대 내용이 맞는다고 가정했다. 훈련 목표는 실제 훈련 정답 또는 모든 원본이 온전할 때 계산한 확률이었다. 개발 중에는 원본 한 개만 재확인했다.

주 후보인 반대 가설·원본 확률 학습은 기록을 유지할 때보다 평균 Brier가 .00000094 낮았다. 95% 구간은 −.00000154부터 +.00000338까지였다. 세 집합 모두 이득이 .0005에 미달했고 고장 구간에서 오차가 늘었다. [학습 목표를 바꾼 효과](../research/results/rtm-autoresearch-2005-replay-difference.json)가 내부에서 더 컸다는 근거는 직접 내적과 비교할 때만 보였고 직접 신경망과 비교하면 불확실했다. [직접 회귀](../research/results/rtm-autoresearch-2007-replay-ridge-comparison.json)는 항상 유지를 골랐다.

재학습에는 R1997 가중치와 R2002 입력을 준비한 뒤 `python research/evaluations/rtm_carry_delivery_replay_policy.py "$MODEL"`을 쓴다. 파일이 이미 있으면 검증 후 해당 훈련을 건너뛴다.

## 오류를 잘 찾으면 정정도 잘할까

[개발 이력 384개에서 각 기록의 오류 확률을 갱신](../research/results/rtm-autoresearch-2009-endpoint-score.json)했다. 원본 하나를 재확인하고 이후 관측까지 반영하자 오류 확률의 Brier가 .08519에서 .06685로 개선됐다. 오류 확률이 절반을 넘는 기록 중 가장 의심스러운 것을 골랐을 때 실제로 틀린 비율은 처음 받았을 때의 추정을 쓰면 58.8%, 갱신한 추정을 쓰면 76.4%였다. 두 방식이 선택한 기록은 서로 다르다.

그렇다면 이 기록을 곧바로 고쳐도 될까? [같은 선택을 고정한 비교](../research/results/rtm-autoresearch-2011-conditioning-effects.json)에서는 오류 가능성을 이미 반영한 예측을 유지하는 편이 나았다. 아래는 전달 오류를 모의한 원래 혼합 조건의 결과다. 음수는 전체 도구 예측의 오차가 커졌다는 뜻이다.

| 선택한 기록을 다루는 방식 | 유지 대비 Brier 이득 | 95% 구간 |
|---|---:|---:|
| 수신값이 틀렸다고 확정해 관련 기록의 신뢰도도 변경 | −.00004947 | [−.00008049, −.00002262] |
| 반대 값을 입력해 같은 계산 반복 | −.00006734 | [−.00009960, −.00003674] |

여기서 실제 도구의 정답과 전달 중 오류가 생겼는지는 서로 다른 질문이다. 후속 실험에서는 오류 여부가 불확실하고 두 가설의 도구 예측이 크게 갈리는 기록을 우선한다. 이 직접 계산 결과로 내부 어댑터의 우위를 판단할 수 없다.

## 오류 확률을 조금씩 바꾸면 어떤가

Qwen3.5-0.8B-Base 내부에서 경험과 관계를 함께 읽고 한 기록의 오류 확률을 조정했다. [세 개발 집합의 채점](../research/results/rtm-autoresearch-2015-reliability-trial.json)에서 같은 연산을 하며 관계 쓰기만 끈 경우의 평균 오차는 .17104493, 켠 경우 .17104489, 직접 신경망 .17104379였다. 두 비교 모두 95% 구간이 0을 포함한다. [조정 방향을 고정한 상한](../research/results/rtm-autoresearch-2016-reliability-range.json)은 로그 오즈 ±1 이내에서 세 집합 모두 채택 기준 .0005 미만이었다. 이 신호의 크기만 키워서는 부족하다.

R2012 입력을 준비한 뒤 `python research/evaluations/rtm_carry_delivery_reliability_policy.py "$MODEL"`로 훈련과 예측을 재현한다.

## 정확한 기록과 유용한 기록은 같은가

[훈련 때만 전달 오류의 실제 위치를 알려 준 결과](../research/results/rtm-autoresearch-2018-reliability-teacher-trial.json), 선택한 기록의 오류 확률을 추정할 때와 최종 도구 결과를 예측할 때 모두 평균 오차가 미세하게 커졌다. 두 차이의 95% 구간 모두 0을 포함했다. 전달 오류와 도구의 최종 정답은 다르다. 예를 들어, 고장 난 검사 장치에서 온 응답은 정확하게 전달돼도 틀릴 수 있다.

[정답을 미리 활용한 진단](../research/results/rtm-autoresearch-2019-reliability-consistency.json)에서 한 기록의 로그 오즈를 ±1 범위로 바꿀 때 실제 전달 오류를 바로잡는 방향만 허용하면 세 집합 중 두 집합에서 .0005를 달성할 수 없었다. 최종 도구 정답에 유리한 방향을 선택하면 기록마다 한 번 정한 보정량을 계속 유지해도 세 집합 모두 .0005를 넘는 조합이 있었다. 이 계산은 실제 모델이 그 선택을 할 수 있는지 알려 주지 않는다.

학습과 예측은 `python research/evaluations/rtm_carry_delivery_reliability_teacher.py "$MODEL"`로 재현한다.

## 같은 기록을 다시 쓸 때 처음 내린 판단도 유지해야 할까

[두 정책을 따로 학습한 개발 실험](../research/results/rtm-autoresearch-2022-reliability-retention.json)에서는 세 집합 모두 다시 판단한 쪽의 평균 오차가 작았다. 전체 차이는 0.00000022였고 95% 구간에는 0이 포함됐다. [가중치를 같게 두고 최초 판단만 다시 사용](../research/results/rtm-autoresearch-2023-reliability-reuse.json)해도 추가 확인 이후에는 평균 오차가 조금 커졌지만 역시 불확실했다.

[정답을 보고 두 정책, 최초 판단 재사용과 보정 생략 중 고르는 경우](../research/results/rtm-autoresearch-2024-reliability-router.json)에도 개선 폭은 집합별로 최대 약 0.0000021이었다. 현재 예측을 조합하는 것만으로는 0.0005에 도달할 수 없다. 신뢰도 조정의 방향과 크기를 바꾼 방법은 이 한계에 포함되지 않는다.

두 후보의 학습과 예측은 `python research/evaluations/rtm_carry_delivery_reliability_retention.py "$MODEL"`로 재현한다.

## 기록의 진위와 별개로 도구 오차를 직접 줄이면

[잔차를 직접 학습한 실험](../research/results/rtm-autoresearch-2027-reliability-residual-trial.json)에서는 현재 예측이 얼마나 빗나갈지 배운 뒤 해당 기록이 맞는 경우와 틀린 경우의 두 예측 사이로 보정 결과를 제한했다. 같은 개발 이력 384개에서 측정했다. 아래 오차는 낮을수록 좋다.

| 방식 | 도구 Brier |
|---|---:|
| Qwen 내부에서 두 쓰기의 상호작용을 판독 | .17102698 |
| 관계 쓰기 제거 | .17104493 |
| 직접 내적 | .17108129 |
| 직접 신경망 | .17115564 |
| 계열별 교차 검증을 한 직접 회귀 | .17103471 |
| 출력 위치를 회전한 내부 대조 | .17102646 |

내부 방식이 직접 내적과 직접 신경망을 앞섰다. 관계 쓰기 제거와 직접 회귀에 비해 평균 오차가 작았으나 두 차이 모두 95% 구간에 0이 포함됐다. 세 집합 중 둘째에서는 관계 쓰기를 끄는 편이 나았다. 현재까지 내부 계산의 고유한 이득을 확인하지 못했다.

[여러 판단이 같은 방향일 때만 조정](../research/results/rtm-autoresearch-2028-reliability-coverage.json)하거나 [올리고 내리는 확률 폭을 같게 맞춘 경우](../research/results/rtm-autoresearch-2029-reliability-symmetric.json)도 조사했다. 두 경우 모두 둘째 집합에서 보정한 쪽의 오차가 컸다. 이 두 진단에서는 앞 절의 최초 판단과 재판단을 사용했다.

회귀는 `python research/evaluations/rtm_carry_delivery_reliability_regression.py`, 내부 잔차 학습은 `python research/evaluations/rtm_carry_delivery_reliability_residual.py "$MODEL"`로 재현한다.

## 추론에서 Qwen 내부 판독이 꼭 필요했을까

[내부 판독을 두 가지 직접 계산으로 교체](../research/results/rtm-autoresearch-2031-reliability-collapse-trial.json)했다. 원점에서의 혼합 미분을 그대로 쓰면 도구 오차가 .00008100 증가했다. 훈련 입력에서 Qwen의 판독을 모사한 64계수 계산식은 내부 판독과 도구 Brier 차이가 .00000112였다. 차이의 95% 구간은 −.00000208부터 +.00000428까지였고 세 개발 집합 모두 미리 정한 동등 범위 ±.00005 안에 들었다.

이 후보에서는 Qwen의 훈련 판독을 이용해 추론 시 내부 판독을 대체할 수 있었다. 모사 회귀를 학습할 때는 여전히 Qwen을 사용했다. 다른 환경에서의 재현이나 이 방법으로 전체 어댑터를 대체할 수 있는지는 확인하지 않았다. `python research/evaluations/rtm_carry_delivery_reliability_collapse.py "$MODEL"`로 두 계산식과 예측을 만든다.

## 최초 판단 이후 달라진 증거를 기억하면 도움이 될까

오류 확률과 두 조건부 예측의 차이가 최초 선택 이후 얼마나 바뀌었는지를 기존 크기의 입력에 담았다. [같은 가중치에서 이 두 값만 지운 비교](../research/results/rtm-autoresearch-2034-reliability-drift-trial.json)에서 세 개발 집합 모두 두 값을 지운 쪽의 오차가 더 작았다. 추가 도구 확인을 받은 뒤에는 두 값을 쓴 쪽이 요청당 .00001300만큼 오차가 컸다. 이 차이의 95% 구간은 +.00000181부터 +.00002555까지였다. 현재 인코딩을 기각했다. 이 결과는 증거의 변화를 활용하는 모든 방법에 적용되지는 않는다.

내부 후보와 변화량 제거는 `python research/evaluations/rtm_carry_delivery_reliability_drift.py "$MODEL"`로 재현한다.

## 내부 판독의 직접 모사와 독립 시험

도구 정답을 받기 전에 [예측과 채점 기준](../research/results/rtm-autoresearch-2046-commitment.json)을 고정했다. [새 요청 16,384건의 결과](../research/results/rtm-autoresearch-2048-surrogate-transfer.json)에서 계수 64개로 Qwen의 훈련 판독을 모사한 식과 원래 판독의 Brier 차이는 통상 시기 +.00000278, 변화 시점을 옮기면 −.00000486이었다. 양수면 내부 판독이 우세하다. 두 95% 구간 모두 ±.00005 안에 들었다. 평균 절대 예측 차이는 내부 보정 크기의 9.20%, 9.43%였다. 두 연속 응답을 손상시킨 추가 시험에서는 통상 시기에 이 비율이 10.014%여서 10% 미만 기준에 미달했다. [시기별 수치와 변화량 후보의 실패](experience-trust-followup.md#r20472048-새-요청에서-내부-판독과-직접-모사-비교)

기존 관측에서 판독을 새로 계산하려면 같은 0.8B 모델로 `python research/evaluations/rtm_carry_delivery_surrogate_frozen.py "$MODEL" 2968955482ce4e8e9cbffb4c41c567ae6a3a3781ee06c97258b8b6b8200dd39f`를 사용한다. 아래 재채점은 저장된 예측과 서명된 응답을 읽는다. 최초 수집에만 사용한 `--acquire`는 재채점에 필요하지 않다.

## 백본 크기를 키우면 같은 기억을 더 잘 읽을까

Qwen3.5-0.8B에서 학습한 경험과 관계의 쓰기 행렬을 Qwen3.5-2B에 옮겼다. [이력 384개를 다시 평가](../research/results/rtm-autoresearch-2051-size-transfer.json)했을 때 전체 도구 Brier는 0.8B .171027, 2B .171015, 관계 쓰기 제거 .171045였다. 2B가 앞선 평균 차이는 작았고 세 집합에서 0.8B와의 차이 구간은 모두 0을 포함했다. 2B의 64계수 모사는 전체 오차가 가까워도 개별 예측 차이가 보정 크기의 약 17%여서 10% 기준에 미달했다.

[두 크기의 현재 예측과 보정 생략을 섞는 상한](../research/results/rtm-autoresearch-2053-size-bound.json)은 정답을 미리 알고 요청별로 최선의 비중을 정해도 세 집합 각각 .000434, .000375, .000401이었다. 같은 비중을 적용해 [내부 판독만 모사식으로 바꾸는 비교](../research/results/rtm-autoresearch-2052-size-bound.json)에서도 내부 판독의 최대 이득은 .000180 미만이었다. 두 상한은 현재 가중치와 입력에만 해당한다.

[잔차의 방향과 크기를 바꾼 교차 검증](../research/results/rtm-autoresearch-2056-size-crossfit.json)도 채택 기준에 도달하지 못했다. 2B에서는 모사식이 설명하지 못하는 신호를 남겨 두면 세 집합 모두 최초 선택에서 오차가 줄고, 추가 확인을 받은 뒤에는 오차가 늘었다. 두 상황 모두 구간에 0이 포함됐다. [계산 방법과 재현 환경](experience-trust-followup.md#r2051-채점기-대조-검사)

## 새 확인이 도착하면 이전 판단을 중단해야 할까

두 크기의 Qwen에서 직접 모사식으로 설명하기 어려운 내부 신호만 따로 떼었다. 한 기록을 처음 사용한 뒤 도구에서 확인을 더 받으면 그 기록의 내부 신호 사용을 멈췄다. [이전에 0.8B로 조사한 256개 이력의 재분석](../research/results/rtm-autoresearch-2059-expire-trial.json)에서 2B는 내부 신호를 계속 쓰는 경우보다 통상 시기에 오차가 .00000335 늘고, 변화 시점을 옮기면 .00000118 줄었다. 두 구간 모두 0을 포함했다. 새 확인이 왔다는 사실 하나로 중단 시점을 정하기 어려웠다.

[같은 기록을 고른 채 마지막 확인의 전달값만 바꾼 1,547쌍](../research/results/rtm-autoresearch-2061-twins-trial.json)을 비교했다. 정상 전달에서 내부 신호가 더 유리하리라는 예상은 빗나갔다. 2B의 통상 시기에는 반전된 경우에 내부 신호가 주는 상대적 이득이 더 컸고 이동 시기에는 차이가 불확실했다. [두 시기의 차이를 나눠 본 진단](../research/results/rtm-autoresearch-2062-twins-decomposition.json)에서는 두 예측의 중점보다 보정량이 달라진 항의 기여가 컸다. 이미 결과를 본 자료에서 나온 가설이므로 실제로 전달 오류가 발생하면 이득이라는 뜻으로 해석할 수 없다.

2B 판독 재생성에는 2B 체크포인트 디렉터리와 새 출력 파일을 지정해 `python research/evaluations/rtm_carry_transfer_read.py "$QWEN_2B" "$work/read.npz"`를 쓴다.

## 두 크기에서 추가 확인 뒤 보정을 끄는 독립 시험

[정답 실행 전 예측](../research/results/rtm-autoresearch-2076-commitment.json) · [채점 및 원본](experience-trust-followup.md#r2077-새-도구-요청에서-만료와-마지막-반전-가설의-독립-시험-결과) · [기존 판독의 추가 비교](../research/results/rtm-autoresearch-2082-original-readouts.json).

개발 자료에서 마지막 전달 하나를 바꾸면 2B의 내부 보정이 유리한 정도가 두 시기에서 다르게 나타났다. 서로 다른 새 요청 16,384개를 사용해 재시험하자 두 시기 차이의 95% 구간에 0이 포함됐다. 추가 확인이 오면 내부 보정 일부를 중지하는 방식도 두 크기 모두 채택 기준을 넘지 못했다. 2B의 기존 판독은 관계 쓰기를 껐을 때보다 Brier가 약 0.000009, 0.000002 낮았지만 두 차이는 불확실하다. 로컬 HTTP·MCP 실행과 모의 전달 오류를 사용했다.

[긴 확인 이력에서 직접 계산의 검산](experience-trust-followup.md#r20782079-전달-횟수와-무관한-신뢰도-상태의-검증)에서는 여덟 번의 전달을 전부 전개한 경우와 같은 답을 얻었다. [작은 상태 실험](experience-trust-followup.md#r20802081-회복할-때-기존-규칙을-복원하는-작은-기억의-한계)에서 예전 규칙을 유지하면 초기화보다 원래 계산에 가까웠으나 32회와 64회 확인에서는 일부 예측이 크게 달라졌다.

아래 재현은 보관된 판독과 서명된 정답을 사용한다. 별도로 모델 판독을 재생성하려면 연구 환경에서 다음 명령으로 원래 체크포인트를 지정한다. 2B 출력은 새 파일을 지정한다. 장비와 라이브러리에 따라 부동소수점 차이가 있을 수 있다.

```sh
python research/evaluations/rtm_carry_transfer_prospective.py 29c12d135848a211a9767d44b026583d55c23a41da99ca798d91ee63d8f7c920 --checkpoint "$QWEN_08"
python research/evaluations/rtm_carry_transfer_prospective_large.py "$QWEN_2B" "$work/large.npz" 29c12d135848a211a9767d44b026583d55c23a41da99ca798d91ee63d8f7c920
```

## 예전 규칙으로 돌아왔다는 판단을 누적하면

[복원과 초기화](experience-trust-followup.md#r20852086-실제-도구-예측에서-복원과-초기화의-차이) · [두 쓰기를 학습한 0.8B](experience-trust-followup.md#r2091-내부-복귀-판단-누적의-개발-결과) · [확인 순번만 쓴 대조](experience-trust-followup.md#r2097-순번별-평균-대조가-내부-누적을-앞선-개발-결과) · [모델 크기와 배율 비교](../research/results/rtm-autoresearch-2094-scale.json).

과거 규칙을 기록해 둔 뒤 회복했다는 가설에 다시 연결할지, 회복하면 공통 사전분포로 초기화할지 비교했다. 같은 384개 이력과 8회 확인으로 계산했다. 어느 쪽에도 실제 회복 시점을 알려 주지 않았다. 원래 규칙을 기억한 직접 계산이 초기화보다 전체 오차가 작았다. 규칙이 아직 바뀐 상태에서 원래 규칙으로 일찍 돌아가면 손해였다.

다음으로 Qwen 내부에서 각 확인의 경험과 관계 상태를 결합해 이미 복귀한 가설의 비중을 조정했다. 실제로 복귀한 구간 3,027건에서 0.8B의 모든 확인 점수를 누적하면 관계 제거보다 Brier가 .00006579 낮았다. 같은 기본 필터 위에 훈련 시 구한 여덟 순번의 평균 점수를 쓰자 약 .00009500 낮았다. 개별 상황을 읽은 보정이 더 유리하다는 가설을 지지하지 않는다. 개발 이력을 반복 사용한 분석이며, 여러 전달 경로가 같은 도구 응답을 공유한다.

## 새 이력에서 확인 결과를 누적하면

[독립 시험의 비교표와 원본](experience-trust-followup.md#r2115-새-이력에서-복귀-판단을-누적한-결과) · [예측 고정 목록](../research/results/rtm-autoresearch-2114-commitment.json) · [전체 채점 결과](../research/results/rtm-autoresearch-2115-online-trial.json).

이전 네 계열에서 새로 만든 이력 256개를 사용했다. 이력당 64개 요청 중 8번 도구를 확인했다. 정답을 요청하기 전에 24가지 예측을 고정했다. 규칙이나 검사기가 원래 상태로 돌아온 구간의 2,011건이 주 비교 대상이었다. 두 시기에서 각각 32개 이력이 이 비교에 기여했다.

0.8B에서 내부 보정이 관계 쓰기 제거보다 확실히 나은 경우는 변화 시기를 옮겼을 때였다. 훈련 순번 평균이 내부 보정보다 확실히 나은 경우는 기본 시기였다. 개발 자료의 순위는 두 조건에서 일관되게 재현되지 않았다. 마지막 확인만 쓸 때보다 누적이 나았지만 이동 시기에는 0.8B와 2B 모두 기본 MLP의 직접 계산에 뒤졌다. 이 비교는 복귀 구간에 한정된다.

저장한 모델 판독을 쓰면 아래와 같이 오프라인에서 채점할 수 있다. 모델 판독 자체를 다시 생성하려면 별도 복제본에서 출력 경로가 비어 있는 상태로 `python research/evaluations/rtm_carry_online_read.py "$QWEN_08" 4c1f7b5e33c1b6acc8af18a17ce17488af9eddba9671b8a08962476043f59b26`을 실행한다. 2B는 체크포인트를 `"$QWEN_2B"`로 바꾸고 `--large-output "$work/new.npz"`를 추가한다. 시간 필드가 달라질 수 있어 예측 배열을 비교한다. 정답 수집은 반복하지 않는다.

## 다음 확인까지 기다리는 동안

[판단이 늦어질 때의 손실](experience-trust-followup.md#r21192121-다음-확인을-기다리는-동안의-손실)과 [실제 복귀 여부를 가린 실험](experience-trust-followup.md#r21222124-실제-복귀-여부를-가린-채-적용-범위를-넓힌-결과)을 비교했다. 개발 자료에서 마지막 확인 이후에 복귀한 가설까지 조정하면 기존 0.8B보다 다음 확인 전 오차가 줄었다. 같은 변경을 작은 신경망에 적용하면 복귀 구간에서 0.8B보다 정확했다. 이전 경험을 무조건 더 믿으면 규칙이 바뀌어 있는 동안 손해가 났다.

## 매번 다시 판단해도 같은 답을 한다면

[매 요청 판독](experience-trust-followup.md#r21272129-매-요청의-복귀-판단에서-얻은-이득과-손해) · [8회 제한](experience-trust-followup.md#r21302131-판독-횟수를-줄였을-때의-손실) · [검사기 고장과 규칙 변경의 구분](experience-trust-followup.md#r21322135-이전-규칙이-유효한-모든-경우에-적용한-결과) · [고정값 비교](experience-trust-followup.md#r21362138-거의-항상-복귀-가설을-높인-내부-판독).

이미 사용한 개발 요청 24,576건에서 마지막 확인과 현재 증거를 함께 읽었다. 복귀한 3,027건에서 Qwen3.5-0.8B의 내부 보정이 같은 입력의 작은 신경망보다 Brier .00007138만큼 앞섰다. 그러나 같은 시점부터 무조건 복귀 가설의 비중을 최대한 높이는 방식보다는 .00000339 뒤졌다. 첫 확인 뒤 내부 보정의 87.97%가 상한의 95% 이상이었다. 기본 필터는 관측에 따라 비중을 조절한다. 그 위에 더한 내부 보정에서 신뢰도 조절의 고유 이득을 확인하지 못했다.

아래 재생에서는 저장된 판독을 검증한다. Qwen을 다시 학습하려면 별도 복제본의 빈 R2127 출력 경로에서 `python research/evaluations/rtm_carry_online_current.py "$QWEN_08"`을 사용한다. 시간은 기기에 따라 달라진다.

## 반대 응답까지 비교해 기억을 정정하면

[두 방향의 학습 결과](experience-trust-followup.md#r21412142-양방향-보정과-거의-사라진-예측-효과) · [정정 후 복원](../research/results/rtm-autoresearch-2145-repair.json) · [분기 계산 검산](experience-trust-followup.md#r2146-분기-직전-상태를-보존한-입력-검산).

실제 확인 결과와 그 반대 결과를 가정해 두 점수의 차이를 사용했다. 추가 도구 호출은 없었다. 복귀 가설의 비중을 내리는 비율은 0%에서 47.03%로 바뀌었지만 조정 폭이 작아 전체 오차는 관계 쓰기를 끌 때와 거의 같았다. 한 번 잘못 전달된 응답이 다음 확인 전에 정정된 경우, 원본 경로의 예측은 1e−9 이내로 복구됐다. 정정을 무시할 때보다는 나았으나 기본 필터에 더해 내부 점수까지 정정한 이득은 불확실했다. 모두 개발 이력에서의 결과다.

저장된 예측으로 아래 채점을 재생할 수 있다. 별도 복제본에서 판독을 다시 생성할 경우 R2141과 R2144의 출력 경로를 비우고 R2139를 생성한 뒤 `python research/evaluations/rtm_carry_online_current_pair.py "$QWEN_08" 6f1088fd926a6a734d0873d66400e4080a6a10271db94e81719ec652c15fa44c`을 실행한다. R2143 생성 뒤 `python research/evaluations/rtm_carry_online_current_repair.py "$QWEN_08" 9dfbfac8127b6828074b68ec0ef492a5519f9c5617c17d1d7ab8ab52311973ba`을 실행한다. 원본 해시를 검증하는 채점에는 저장된 파일을 사용한다.

## 원본을 확인한 뒤 주변 기록을 다시 평가하면

[검증 시점 학습](experience-trust-followup.md#r2154-검증-시점을-정정의-효과로-학습한-결과)에서 Qwen3.5-0.8B의 관계 쓰기를 끄면 검증 여부나 시점이 달라지는 비율은 0.03%에서 7.68%로 늘었다. 내부 판단이 달라져도 직접 계산보다 오차가 작다는 근거는 부족했다.

[원본을 한 번 확인하는 개발 평가](experience-trust-followup.md#r2157-원본-확인-결과를-신뢰-분포에-반영한-결과)는 384개 이력, 24,576개 요청에서 확인 대상을 고정했다. 틀린 기록만 교체할 때보다 확인 결과에 따라 주변 전달 기록의 신뢰도까지 다시 계산할 때 전체 Brier가 .171627에서 .171501로 약 0.074% 줄었다. 맞았다는 확인만으로도 개선되는지는 불확실했다. 같은 처리를 쓰면 오류 가능성 기준으로 시점을 고르는 규칙이 내부 선택보다 나았다. 이 결과는 직접 계산을 포함하므로 내부 어댑터 단독의 우위를 뜻하지 않는다.

아래 재현 절차는 저장한 판독을 쓴다. 별도 복제본에서 Qwen을 다시 실행할 때는 해당 출력이 비어 있는 상태로 다음 명령을 각각 R2147 입력 생성 뒤, R2148 지연 예측 생성 뒤, R2151 훈련 입력 생성 뒤에 넣는다. 시간은 달라질 수 있다.

```sh
python research/evaluations/rtm_carry_online_current_review_read.py "$QWEN_08" 16f1cb7b7857ddcc4e68cd40624b2ace18b3ba6cf3d541fc023f625a95a903ad
python research/evaluations/rtm_carry_online_current_review_verify.py "$QWEN_08" ca41e1ebee0cc4ed060e40172c99c5251c5497922d5450c458cf161bf8648891
python research/evaluations/rtm_carry_online_current_utility_fit.py "$QWEN_08" de90a995e4333a88d0cb8742acad64bff71f77769aeb1f9f55d385afdc31b7fd
```

## 확인 이후의 이득을 다시 학습하면

[개발 평가](experience-trust-followup.md#r2160-확인-보상을-바꾼-뒤의-선택-비교)에서 내부 선택은 원본 확인을 69.1% 요청한 반면, 전달 오류 확률을 기준으로 정한 규칙은 51.4% 요청했다. 두 방식 모두 확인을 생략할 때보다 평균 오차가 줄었다. 적게 확인한 규칙이 더 정확했다. 내부 선택을 채택하지 않았다.

R2158 생성 후 판독을 별도로 재현하려면 빈 출력 경로에서 `python research/evaluations/rtm_carry_online_current_conditional_fit.py "$QWEN_08" 2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21`을 실행한다. 아래 채점은 저장한 판독을 사용한다.

## 맞았다는 확인이 중요한 이유

[개발 이력에서 차이가 생긴 시점](experience-trust-followup.md#r2161-단순-규칙이-앞선-이유의-분해)을 보면, 오류 확률 규칙이 이전 내부 선택에 앞선 오차 차이 중 98.6%가 의심했던 기록이 맞았음을 확인한 뒤에 발생했다. 서로 다른 시점에 확인한 정책의 비교라서 맞았다는 사실 자체의 효과는 별도로 검사해야 한다.

[같은 오류 확률에서 출발한 후보](experience-trust-followup.md#r2163-오류-확률을-기준으로-바꾼-결과)는 이전 내부 선택과 관계 제거보다 비용 포함 오차가 작았다. 같은 기준에서 출발한 작은 신경망과는 차이가 불확실했다. 판독 재현은 별도 복제본의 빈 출력 경로에서 `python research/evaluations/rtm_carry_online_current_anchor_fit.py "$QWEN_08" 2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21`으로 한다.

## 확인 횟수를 맞춰도 내부 선택이 앞설까

[같은 개발 이력에서 검증 요청률을 맞춘 비교](experience-trust-followup.md#r2181-요청률을-맞춘-단일-문턱과의-비교)에서 오류 확률의 문턱만 바꾼 대조의 평균 오차가 내부 선택보다 조금 작았다. 95% 구간은 0을 포함했다. 평균 확인 횟수를 맞추기 위해 관측 자료를 쓴 사후 비교다.

## 원본이 맞았다는 확인만 따로 측정하면

[독립 시험 결과와 불확실성](experience-trust-followup.md#r2178-독립-시험에서-맞았다는-확인의-가치) · [고정한 예측](../research/results/rtm-autoresearch-2177-commitment.json) · [채점 원본](../research/results/rtm-autoresearch-2178-trust.json).

네 계열의 로컬 HTTP·MCP 도구에 새 요청 16,384건을 보냈다. 전달 오류만 모의했다. 이력당 8개 확인 기록 중 원본을 한 번까지 다시 요청하고 두 요청 뒤에 결과를 받았다. 의심한 기록이 실제로 틀리면 두 대조 모두 동일하게 정정했다. 원본이 맞았다는 확인까지 반영하자 오류 확률 규칙의 전체 Brier가 두 일정에서 각각 0.109%, 0.115% 줄었다. 시점을 고정한 이 비교에서는 두 개선의 95% 구간 모두 0보다 컸다.

Qwen3.5-0.8B 내부 선택은 재확인을 생략할 때보다 비용 포함 오차가 작았지만, 동일한 검증을 허용한 직접 결합보다 두 일정 모두 평균 오차가 조금 컸다. 이 차이는 불확실했다. 규칙 복귀 후에는 미확인 대비 평균 오차도 커졌다. 내부 선택의 우위와 보호 조건은 충족하지 못했다.

[별도 개발 자료의 판독 모사](experience-trust-followup.md#r2185-내부-판독을-훈련-평균으로-바꾼-결과)에서는 오류 확률에 순번별 훈련 평균만 더해도 내부 선택과 94.14% 일치했다. 순번과 확률을 함께 쓴 표는 일치율과 실용 동등성 기준에 미달했다.

아래 명령은 보관한 도구 응답을 사용한다. 새로운 정답을 요청하지 않는다. 별도 복제본에서 Qwen 판독을 재현하려면 해당 출력 경로가 비어 있는 상태에서 R2173 생성 뒤 첫 명령을 실행한다. 둘째 명령은 별도 개발 이력에서 R2184 생성 전에 실행한다. 시간 파일과 연결된 원본 식별자는 보관한 결과에 맞춰져 있다.

```sh
python research/evaluations/rtm_carry_online_current_prospective_read.py "$QWEN_08" 3c59cf2445f70a5e42b8129cbfa215aaf47b188c7733dac777e1141930fc6b1c
python research/evaluations/rtm_carry_online_current_distill.py "$QWEN_08" 2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21
```

## 확인한 정보를 시간이 지나면 덜 믿어야 할까

[개발 이력에서 원본 확인 효과를 8개 요청마다 절반으로 줄인 결과](experience-trust-followup.md#r21862188-확인-정보의-시간-약화-결과), 맞았다는 확인에만 적용하면 규칙 복귀 뒤 평균 손해가 줄었다. 복귀 이득은 불확실했고 전체 오차는 커졌다. 같은 시간 규칙을 내부 선택과 관계 제거에 각각 적용해도 전체 악화가 나타났다.

## 확인 이후 새 관측이 들어오면

[나중 관측이 과거 확인과 잘 맞지 않을 때 그 영향만 낮춘 실험](experience-trust-followup.md#r2191-일치-확인-이후의-가중치를-되돌릴-수-있게-한-결과)에서는 일치 확인을 시간에 따라 약화할 때보다 전체 오차가 작았다. 계속 유지할 때보다 규칙 복귀에서 확실히 낫다고 보기 어려웠고 전체 허용 한계도 통과하지 못했다. 확인을 약화하고 되돌리는 계산은 직접 계산으로 했다.

## 확인 뒤에 모델이 스스로 영향력을 조절하면

[오류 확률로 같은 시점을 고정한 개발 비교](experience-trust-followup.md#r2195-확인-효과를-학습한-내부-후보의-개발-결과)에서 Qwen3.5-0.8B의 내부 보정과 직접 결합, 작은 신경망은 모두 원본 일치 확인의 영향을 강화했다. 일부 입력에서 약화하는 행동은 나타나지 않았다. 훈련 128개 이력 중 판단을 바꿀 기회가 있었던 이력은 46개였다.

별도 복제본의 빈 출력 경로에서 R2192 생성 후 `python research/evaluations/rtm_carry_online_current_postcheck_fit.py "$QWEN_08" 6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005`으로 학습한다. 아래 채점은 보관된 가중치와 예측을 사용한다.

## 확인의 강도를 한 값으로 정할 수 있을까

[같은 가중치로 2B에서 다시 판독](experience-trust-followup.md#r2197-같은-내부-가중치의-크기-전이-결과)하면 모든 입력에서 일치 확인의 효과가 약해졌다. 0.8B에서 관찰한 강화와 반대 방향이었다. 두 크기 모두 같은 모델에서 관계 쓰기를 제거한 대조를 확실하게 넘지 못했다.

[단일 계수의 범위를 전부 검사](experience-trust-followup.md#r22002201-단일-계수로-두-구간을-모두-개선할-수-있는가)하자 기존 확인 효과를 그대로 유지할 때보다 전체 평균과 규칙 복귀 평균을 동시에 개선할 값이 없었다. 개발 표본에서 두 목표는 서로 다른 조절을 요구했다.

별도 경로에 2B 판독을 생성하려면 R2192와 R2193을 두고 `python research/evaluations/rtm_carry_online_current_postcheck_large.py "$QWEN_2B" "$work/r2196-new.npz"`를 실행한다. 판독 파일에는 측정 시간도 담긴다.

[현재까지의 관측에서 추정한 복귀 가능성으로 강도를 바꾼 네 가지 직접 계산](experience-trust-followup.md#r22042205-복귀-가능성으로만-조절한-결과)도 개발 표본에서 확인 효과를 유지하는 방식보다 전체 평균은 좋았지만, 규칙 복귀 평균은 나빴다. 네 방식 모두 채택하지 않았다.

## 한 경험을 다시 쓰면서 신뢰를 높였다 낮출 수 있을까

[확인 직후와 현재의 판독을 비교한 실험](experience-trust-followup.md#r2209-확인-직후와-현재의-판독-차이-결과)에서는 내부 보정도 일치 확인의 효과를 강화하거나 약화했다. 같은 입력을 사용한 MLP의 전체 오차가 더 작았다. [경과 시간만 바꾼 대조](experience-trust-followup.md#r2212-같은-경로에서-조절-방향이-바뀌는가)에서 한 경로 안의 양방향 조절은 관찰되지 않았다. 다른 관측 정보까지 갱신하면 내부 75.78%, 직접 결합 74.02%, MLP 77.32%의 가중 경로에서 두 방향이 모두 나타났다. 이 수치는 정확도가 아니다.

별도 복제본의 빈 출력 경로에서 `python research/evaluations/rtm_carry_online_current_arrival.py "$QWEN_08" 6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005`로 두 판독을 학습하고 `python research/evaluations/rtm_carry_online_current_elapsed.py "$QWEN_08" 99eb45bb94c821ed3a75adff19680e327ad448fdc47a7154ea089119b4a20b17`로 경과 시간 대조를 생성한다. 두 번째 명령은 보관본과 같은 R2208 해시를 요구한다. 시간 측정은 실행마다 달라진다.

## 조절 방향이 바뀌면 예측도 좋아질까

[학습에서부터 경과 시간을 맞춘 실험](experience-trust-followup.md#r2216-시간-정렬을-학습에-포함한-결과)에서 관계 쓰기를 제거했을 때보다 내부 방식의 전체와 규칙 복귀 평균 오차가 동시에 줄었다. 개선폭은 .000003030과 .000003937로 작고 각각의 95% 구간은 0을 포함했다. 같은 두 입력의 직접 결합과 MLP도 두 평균을 함께 개선했다. [정답을 아는 경우의 상한 분해](experience-trust-followup.md#r2219-신뢰-조절의-방향과-강도에-따른-오차-분해)에서도 내부 방식이 방향을 더 잘 선택했다는 근거는 부족했다.

학습은 별도 출력 경로가 비어 있는 복제본에서 `python research/evaluations/rtm_carry_online_current_matched_age.py "$QWEN_08" 6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005`로 실행한다.

## 강화와 약화 강도를 따로 정하면

[훈련에서 두 크기를 따로 최적화](experience-trust-followup.md#r2223-두-폭을-학습한-개발-결과)한 여섯 후보 모두 강화 신호에서는 확인 효과를 두 배로 키우고 약화 신호에서는 변화 없이 유지했다. 시간 정렬 내부의 개발 전체 오차는 연속 보정보다 줄었지만 규칙 복귀 오차가 늘어 채택하지 않았다. [훈련 이력 재표집](experience-trust-followup.md#r2226-약화-폭의-훈련-이력-재표집-결과)에서는 시간 정렬 내부의 약화 폭이 양수가 되는 경우가 26.39%였다. 이 비율은 판독 가중치를 고정한 상태에서 이력 구성에 따른 민감도를 나타낸다.

별도 복제본의 빈 출력 경로에서 `python research/evaluations/rtm_carry_online_current_asymmetric.py "$QWEN_08" 6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005`로 훈련 판독과 강도를 계산한다. 판독 시간도 저장하므로 아래 해시는 보관한 파일에 해당한다.

## 훈련에서 더 많은 경험을 확인하면

[첫 순회에 확인 시점을 다양화](experience-trust-followup.md#r2231-첫-순회-확인-시점을-넓힌-개발-결과)해 같은 9,403쌍에서 46개 대신 105개 이력을 사용했다. 0.8B 내부는 같은 훈련의 직접 결합과 MLP보다 전체와 규칙 복귀의 평균 오차가 모두 작았다. 각 차이의 95% 구간이 0을 포함했고 다른 직접 계산 중 전체 오차가 더 낮은 후보도 있었다. 개발에서 채택하지 않았다. [새 로컬 HTTP·MCP 이력의 독립 반증 시험](experience-trust-followup.md#r22362250-확인-시점-확장이-새-이력에서도-유리한지-독립-반증-시험-등록)은 별도로 등록했다.

[확인 시점 다양화 전의 시간 정렬 가중치를 2B로 옮긴 비교](experience-trust-followup.md#r22342235-같은-가중치와-경과-시간을-쓴-2b-판독-결과)에서는 두 모델 모두 양방향으로 조절했다. 두 모델의 조절이 모두 0이 아닌 행에서 방향은 44.63%만 일치했다. 정확도 우위도 확인하지 못했다.

빈 출력 경로가 있는 복제본에서 `python research/evaluations/rtm_carry_online_current_explore.py`로 훈련 입력을 만든 뒤 `python research/evaluations/rtm_carry_online_current_explore_fit.py "$QWEN_08" 489417574a7d3af8af882ac0dcb36d723fedcd2936b76bc91e44d3183b34d455`로 학습한다. 2B 전이는 R2192와 R2214를 두고 `python research/evaluations/rtm_carry_online_current_age_transfer.py "$QWEN_2B" "$work/r2233-new.npz"`로 판독한다.

## 확인 시점을 다양화한 독립 시험

[새 요청 16,384건](experience-trust-followup.md#r2250-확인-시점-다양화의-독립-시험-결과)에서 훈련 때 더 다양한 시점의 경험을 확인한 Qwen3.5-0.8B를 평가했다. 같은 정보를 쓴 직접 결합에 비해 내부의 Brier가 통상 일정에서 0.00002645 낮았지만, 변화 시점을 옮기면 0.00002268 높았다. 두 차이의 95% 구간 모두 0을 포함했다. 같은 모델에서 관계 쓰기를 끈 대조에도 일관된 우위가 없었다. 이 후보는 채택하지 않았다.

[강화와 약화의 기여](experience-trust-followup.md#r22512252-강화와-약화의-기여도-결과)를 나누면 조절 가능한 경로의 90% 이상에서 두 방향을 모두 사용했다. 확인의 영향을 키운 부분은 두 일정 모두 전체 평균 오차를 높였다. [한 이력씩 제외](experience-trust-followup.md#r22532255-이력을-하나씩-제외한-결과)해도 직접 결합과의 전체 순위는 그대로였다. 출처가 맞고 규칙이 돌아온 구간은 각 일정의 16개 이력 중 4개에서만 두 예측이 달랐다. 통상 일정에서는 이력 하나가 그 구간의 순위를 바꿀 수 있었다.

[사전 등록](experience-trust-followup.md#r22362250-확인-시점-확장이-새-이력에서도-유리한지-독립-반증-시험-등록) · [목표 정답 전에 공개한 커밋](https://github.com/JDeun/relational-tool-memory/commit/ba493b0b6cb51aeaf88be4498976bd3d013adb58) · [13개 방식의 예측](../research/results/rtm-autoresearch-2248-explore-frozen.npz) · [채점](../research/results/rtm-autoresearch-2250-exposure.json) · [방향별 기여](../research/results/rtm-autoresearch-2252-parts.json)

아래 재현 명령은 이미 수집한 목표 응답을 사용할 때의 절차다. 직접 판독을 재현하려면 R2244 관측과 R2245 입력을 두고 R2246 출력만 별도 복제본의 빈 경로에 생성한다. R2246을 직접 계산하는 명령은 `python research/evaluations/rtm_carry_online_current_explore_read.py "$QWEN_08" 9752c4536cf5b2b19acde4d9bd30b5be37211b529e611cc451b847d059d0f8e3`다. 판독 시간 파일은 환경에 따라 다르다. R2249의 파일 일치 검사에는 원래 시간 파일을 사용한다.

## 확인을 앞당기면 규칙 복귀에 도움이 될까

[384개 개발 이력에서 확인 순번을 바꾼 결과](experience-trust-followup.md#r22562259-확인할-기회와-확인의-가치-결과), 첫 번째 기록을 항상 확인하면 복귀 시점에 일치 확인을 반영할 수 있는 이력이 48개 중 20개에서 48개로 늘었다. 하지만 두 방식 모두 복귀 구간에서 미확인보다 평균 오차가 높았다. 전체에서는 오류가 의심될 때 확인한 방식이 평균 절반 정도만 조회하고도 첫 번째를 항상 확인하는 방식보다 오차가 낮았다. 이 비교는 직접 계산에서 확인 시점만 바꾼 개발 진단이다.

## 넷째까지 확인하면 내부 경보가 유리할까

[오류 확률로 확인 시점을 정하면](experience-trust-followup.md#r22602262-조기-경보와-확인-기한-조합-결과), 넷째에만 확인할 때보다 평균 오차가 줄었다. 복귀 시 세 개발 묶음 중 한 곳은 미확인보다 나빠져 채택하지 않았다.

[같은 조회 횟수에서 경보를 비교한 개발 시험](experience-trust-followup.md#r22632265-같은-조회-횟수에서-내부-경보의-기여-결과)에서는 모든 방식이 1~3번째 중 첫 경보 또는 넷째에서 확인했다. Qwen 내부 경보는 학습한 직접 결합보다 전체와 복귀에서 모두 평균 오차가 작았지만, 훈련 때의 내부 판독을 순번별로 평균한 간단한 대조에 뒤졌다. 같은 Qwen에서 관계 쓰기를 제거하면 복귀 오차가 오히려 작아졌다. 개발 과정에서 기한을 선택했으므로 [새 이력의 독립 검증](experience-trust-followup.md#r22662280-넷째-기한에서-내부-경보와-단순-판독의-독립-시험-등록)을 따로 등록했다.

## 내부 경보가 확인 시점을 더 잘 골랐을까

[새 요청 16,384건의 독립 결과](experience-trust-followup.md#r2280-넷째-기한의-독립-경보-시험-결과)에서 개발 때의 우위를 재현하지 못했다. 같은 조회 한 번을 쓴 직접 결합과 비교해 내부 경보의 전체 Brier는 통상에서 0.00000015 높고, 변화 시점을 옮기면 0.00000501 낮았다. 두 구간 모두 0을 포함했다. 후자의 규칙 복귀 550건에서는 두 방식이 모두 같은 예측을 냈다. 관계 쓰기 제거 대비 결정은 일정별로 4.10%, 5.08% 바뀌었지만 일관된 오차 감소는 없었다. 훈련 때의 순번별 평균을 섞는 방식도 채택하지 않았다.

[시점별 기여](experience-trust-followup.md#r22812283-확인을-먼저-한-구간과-양쪽이-확인한-뒤의-기여)를 보면, 직접 결합보다 늦게 확인할 때 그동안의 손해와 양쪽이 확인한 뒤의 이득이 통상 일정에서 거의 상쇄됐다. 6,912개 입력의 판독 시간은 로컬 PyTorch에서 내부 3.064초, 관계 쓰기 제거 3.075초, 직접 결합 0.00152초였다. 모델 초기화와 공통 계산을 뺀 단일 실행이다.

[독립 시험 등록](experience-trust-followup.md#r22662280-넷째-기한에서-내부-경보와-단순-판독의-독립-시험-등록) · [정답 수집 전 공개한 예측과 채점 코드](https://github.com/JDeun/relational-tool-memory/commit/5473aaa7b7aad77530a97d9103494f73b0fd1565) · [입력과 파일 목록](experience-trust-followup.md#r22742279-독립-경보-입력과-예측-고정) · [주 결과](../research/results/rtm-autoresearch-2280-alarms.json) · [시점별 분해](../research/results/rtm-autoresearch-2283-parts.json)

아래 명령은 저장된 관측과 응답을 검증하며 새 목표 요청을 만들지 않는다. Qwen 판독까지 재현하려면 별도 복제본에서 R2276 출력만 빈 경로로 준비하고 `python research/evaluations/rtm_carry_online_current_alarm_read.py "$QWEN_08" 4452243668feb865d157eb74c9695e44cea3e6cfd2aaf058360755b767e6f7b2`를 실행한다. 판독 시간은 환경에 따라 달라진다. R2279의 파일 검사에는 공개한 원래 시간 파일을 사용한다.

## 확인 시점의 차이와 기록 선택을 분리하면

[훈련에서 순번별 확인 비율을 맞추자](experience-trust-followup.md#r22842287-확인-순번별-비율을-맞춘-결과) 개발에서 직접 결합과 내부가 다른 기록을 고른 비율이 9.83%에서 2.15%로 줄었다. 직접 결합 대비 복귀 구간의 평균 이득도 사라졌다.

[넷째까지 반드시 확인하도록 다시 학습한 내부](experience-trust-followup.md#r22882291-넷째까지-확인하도록-훈련한-결과)는 기존 내부보다 전체 오차가 평균 0.00000640 낮았다. 차이의 95% 구간은 0을 포함했다. 같은 모델에서 관계 쓰기를 제거한 대조보다 전체 오차는 낮았으나 규칙 복귀에서는 오히려 높았다. 같은 훈련의 MLP와 기존 순번별 평균에도 전체 오차에서 뒤져 채택하지 않았다. 두 실험은 같은 개발 자료를 사용했다.

별도 복제본에서 R2289 출력을 생성하려면 빈 출력 경로에서 `python research/evaluations/rtm_carry_online_current_deadline_fit.py "$QWEN_08"`을 실행한다. 아래 명령은 이미 저장한 가중치와 판독을 쓴다.

## 관계 기억이 확인 순번을 바꾸는 경우

[확률에 따라 확인하는 실험](experience-trust-followup.md#r22922294-확률에-따라-한-번-확인한-결과)에서 다섯 방식 모두 경보가 기준을 넘는 즉시 확인할 때보다 평균 오차가 컸다. Qwen 내부 RTM의 전체 Brier는 확률을 따라 선택하면 0.00004393 커졌다.

[Qwen 두 크기](experience-trust-followup.md#r22952299-크기-전이와-비선형-상호작용-결과)에서 모델별로 내부 상호작용을 8×8 행렬로 근사했다. 0.8B와 2B에서 원래 내부와 근사가 같은 기록을 선택한 비율은 각각 99.40%, 99.46%였다. 행렬을 만들려면 모델과 학습한 쓰기 가중치가 필요하다. 이 비교는 행렬을 만든 뒤에도 매번 전체 내부 계산을 거칠 가치가 있는지 묻는다.

[OLMo와 Gemma로 이식](experience-trust-followup.md#r23002305-olmo와-gemma의-확인-순번-비교)한 뒤 Qwen 0.8B와 같은 기록을 고른 비율은 각각 98.45%, 91.52%였다. 둘 중 하나라도 관계 쓰기를 끈 규칙과 다른 순번을 고른 경우에는 45.71%, 21.77%로 내려갔다. Gemma에서는 예전 규칙이 돌아왔을 때 내부가 자체 8×8 근사보다 예측 오차가 컸다. 네 모델 모두 같은 개발 요청 24,576건에서 사전 기준을 통과하지 못했다.

다음 명령은 로컬에 준비한 체크포인트에서 판독을 다시 만든다. 입력 경로에는 코드에 명시한 체크포인트 파일과 출처 기록이 있어야 한다. 실행 시간과 장치별 반올림에 따라 파일 해시가 달라질 수 있다. 아래의 저장 자료 재현 명령은 공개한 원본의 해시를 검사한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
tmp=$(mktemp -d)
script=research/evaluations/rtm_carry_online_current_alarm
python "${script}_size.py" "$QWEN_08" 0.8B "$tmp/q08.npz"
python "${script}_size.py" "$QWEN_2" 2B "$tmp/q2.npz"
python "${script}_port.py" "$OLMO_1" olmo-1b "$tmp/olmo.npz"
python "${script}_port.py" "$GEMMA_E2B" gemma-e2b "$tmp/gemma.npz"
```

## 여러 경보가 동의할 때도 판단을 바꿔야 할까

[내부와 자체 근사가 다르면 관계의 영향을 보류](experience-trust-followup.md#r23062308-불일치-때-관계-효과를-보류한-결과)하자 Gemma의 규칙 복귀 오차가 원래 내부보다 0.000146 줄었다. 자체 근사만 쓸 때도 최종 확인 순번이 전부 같았다. Qwen 0.8B에서는 원래 내부보다 전체 오차가 커졌다.

[정답을 아는 가상의 선택자](experience-trust-followup.md#r23092311-기존-경보의-조합-상한-결과)에게 전달 경로별 최적 순번을 고르게 했다. 원래 내부, 자체 근사, 관계 제거, 학습 직접 결합 네 경보가 모두 같은 판단을 하면 반드시 따른다는 제약만으로도 네 백본 모두 두 번째 개발 묶음의 규칙 복귀 보호 기준이 불가능했다. 이 결론은 이 네 경보와 개발 자료에 한정된다.

[직전 관계와의 차이만 내부에 썼을 때](experience-trust-followup.md#r23122318-관계-변화량을-내부에-쓴-결과) Gemma의 규칙 복귀 오차는 줄었지만 네 모델 모두 전체 평균 오차가 기존 내부보다 컸다. [만장일치 결정을 번복한 효과](experience-trust-followup.md#r23192320-기존-네-경보의-만장일치를-뒤집은-효과)만 분리하면 Gemma의 복귀 이득은 0이었다. 개발 이력 384개를 재사용했다.

네 모델의 차분 판독을 새로 생성하는 명령이다. 체크포인트와 실행 환경은 위와 같다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
tmp=$(mktemp -d)
script=research/evaluations/rtm_carry_online_current_alarm_change.py
python "$script"
hash=7b3763abb965c78cbf7b617b7b5e9d4fb923ccc22694c7b0e7a34dd5d64a7cf8
python "$script" "$QWEN_08" 0.8B "$tmp/change08.npz" "$hash"
python "$script" "$QWEN_2" 2B "$tmp/change2.npz" "$hash"
python "$script" "$OLMO_1" olmo-1b "$tmp/change-olmo.npz" "$hash"
python "$script" "$GEMMA_E2B" gemma-e2b "$tmp/change-gemma.npz" "$hash"
```

## 첫 확인에서 더 강한 근거를 요구하면

[훈련 이력 128개에서 정한 대기 기준](experience-trust-followup.md#r23232324-첫-확인을-보수적으로-고른-결과)은 개발에서 5.19~7.16%의 확인을 늦췄다. 네 모델 모두 기존 내부보다 규칙 복귀 평균 오차가 줄었지만 그 차이의 구간은 0을 포함했다. 전체 오차는 네 모델 모두 커졌다. 같은 개발 자료에서 이 보정은 채택하지 않았다.

## 내부에서 배울 때와 내부에서 읽을 때의 효과

[같은 초기값으로 내부와 쌍선형을 따로 학습](experience-trust-followup.md#r23252326-두-번째-순회의-결정-경계를-바꾼-학습)한 뒤 [학습과 추론 네 조합을 비교](experience-trust-followup.md#r23292332-학습과-추론을-따로-바꾼-결과)했다. Qwen 0.8B에서 학습 방법을 바꾸면 확인 순번이 평균 0.334%, 추론 방법을 바꾸면 0.122% 달라졌다. 내부 학습이 전체 평균에서 앞선 경우는 384개 중 3~4개 이력의 차이였다. 이득의 95% 구간은 0을 포함했고 내부 추론은 두 학습 모두에서 전체 오차를 줄이지 못했다. 같은 개발 이력을 썼다.

원본이 없는 별도 복제본에서 R2326과 R2330을 다시 생성하려면 저장소 루트에서 다음을 실행한다. 아래 재생 명령은 공개한 원본 해시를 검사한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_alarm_sharp.py "$QWEN_08"
python research/evaluations/rtm_carry_online_current_alarm_cross.py "$QWEN_08"
```

## 네 원인 신호를 어떻게 섞어야 할까

Qwen3.5-0.8B-Base가 한 번만 원본을 확인할 수 있을 때 안정·규칙 변경·검사기 고장·복귀 신호를 함께 읽었다. [원인의 현재 확률](experience-trust-followup.md#r23332338-네-가설의-현재-확률로-판독한-결과)이나 [확인으로 원인을 구별할 수 있는 정도](experience-trust-followup.md#r23462347-현재-가설을-가려낼-만한-기록을-고른-결과)로 가중하면 관계 기억을 끈 경우보다 전체 Brier가 각각 0.000018, 0.000084 커졌다. [단어 순서를 바꾼 비교](experience-trust-followup.md#r23392341-단어-배정과-현재-확률의-효과)에서도 전체와 복귀에 유리한 배정이 달랐다.

[훈련 이력 128개의 지연 손익으로 고른 비율](experience-trust-followup.md#r23522354-지연-손익으로-고른-가중치-동결)은 변경과 고장이 절반씩이었다. [개발 24,576건](experience-trust-followup.md#r23552356-지연-손익으로-고른-가중치의-개발-결과)에서 기존 직접 계산보다 규칙 복귀 오차가 0.000070 줄었지만 전체 오차가 0.000037 커졌다. 관계 기억을 껐을 때보다도 전체 오차가 0.000030 커졌다. 이 방식을 채택하지 않았다.

[관측별로 결정을 달리할 수 있을 때의 상한](experience-trust-followup.md#r23482351-동일-관측에서-같은-판단을-강제한-상한)과 [모든 이력에 같은 비율을 적용할 때의 상한](experience-trust-followup.md#r23572360-공통-가중치의-한계)을 비교했다. 두 번째 개발 묶음의 복귀 499건에서 네 단어·현재 확률·확인 가치·보정 생략을 어떤 공통 비율로 섞어도 미확인보다 손해였다. 이 결론은 R2345의 학습된 쓰기와 해당 자료에 한정한다. [순번별로 다른 비율을 쓴 0.25 간격의 조합](experience-trust-followup.md#r23612362-분할-경계-검산과-순번별-조합)도 모두 실패했다.

기존 R2335·R2345·R2353 출력이 없는 별도 복제본에서 같은 Qwen3.5-0.8B-Base 가중치 경로를 QWEN_08에 지정하고 다음을 실행한다. 공개한 R2343 입력과 훈련 자료가 필요하다. 생성한 파일이 공개 해시와 다르면 공개 원본으로 재생하고 수치 차이를 따로 확인한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_alarm_causes.py "$QWEN_08"
python research/evaluations/rtm_carry_online_current_alarm_value.py "$QWEN_08" 6fcadc87701d6f703abd93ac78b6d9d8f4644743b72404b24ba2d0340817c4d3
python research/evaluations/rtm_carry_online_current_alarm_training.py "$QWEN_08"
```

## 원인을 구별하는 정보와 복원할 규칙을 찾는 정보

원본을 확인했을 때 네 원인 중 어느 것이 더 유력해질지 [방향을 계산](experience-trust-followup.md#r23632364-확인-결과에-따라-달라질-가설의-방향)했다. [Qwen 0.8B의 내부 보정](experience-trust-followup.md#r23672368-방향을-보존한-판독의-개발-결과)은 관계 기억을 끈 대조보다 전체 Brier가 0.000103, 규칙 복귀 Brier가 0.000134 높았다.

[과거 규칙 후보 99개](experience-trust-followup.md#r23692371-기록-확인으로-알-수-있는-원래-규칙의-정보량)를 따로 추적하면 원인은 이미 명확하고 규칙만 불명확한 상황도 표현할 수 있다. [이 정보로 학습](experience-trust-followup.md#r23742375-복원할-규칙의-정보량으로-확인을-고른-결과)하자 같은 개발 24,576건에서 직전 후보보다 전체 Brier가 0.000085, 복귀 Brier가 0.000134 낮아졌다. 관계 기억을 끄면 전체 Brier가 다시 0.000018 낮아져 새 후보를 채택하지 않았다.

공개된 R2364와 R2371은 두고 R2366과 R2373의 출력 경로가 비어 있는 별도 복제본에서 다음과 같이 훈련한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_alarm_signed.py "$QWEN_08"
python research/evaluations/rtm_carry_online_current_alarm_rule_fit.py "$QWEN_08" 493a37d2033e2074dc6e7f9c00f332575d3ecedd8a0338c110dd1af51bee43b3
```

## 언제 이전 기록을 다시 확인할까

[이미 받은 기록의 오류 확률을 갱신](experience-trust-followup.md#r23762378-지난-기록을-다시-확인하기-위한-확률과-지연-검산)하고 과거 원본 하나를 골라 볼 수 있게 했다. 첫 네 번 중 한 번만 확인한다. 세 번째 시점에서 첫 기록을 다시 확인해도 결과는 세 번째 시점에서 두 요청이 지나야 쓴다.

[개발 이력에서 확인 시점을 고정한 비교](experience-trust-followup.md#r23792381-확인-시점을-고정하고-과거-기록을-고른-결과)에서 Qwen 경보가 울릴 때 수신 당시의 오류 확률보다 이후 관측까지 반영한 확률을 쓰면 전체 Brier가 0.000017, 복귀 구간은 0.000045 줄었다. 하지만 최신 기록을 확인하는 대조보다 복귀 오차가 컸다. 넷째에서만 조회하면 내부 보정을 더한 방식이 갱신한 확률만 쓸 때보다 전체 오차를 0.000015 줄였고 복귀 평균은 나빠졌다. 두 일정 모두 채택 기준에 미달했다. 이 두 부분 결과에 대한 [별도의 독립 반증 시험](experience-trust-followup.md#r23822397-이전-기록-선택의-독립-반증-시험)을 등록했다.

## 확인할 과거 기록을 고른 독립 시험

[새 요청 16,384건에서](experience-trust-followup.md#r23962399-지난-기록-선택의-독립-시험-결과) 넷째에 원본을 한 번 확인할 때 갱신한 오류 확률에 내부 보정을 더했다. 전체 Brier가 통상 일정에서 0.00003554 낮아지고 변화 시점이 달라지면 0.00000838 높아졌다. 두 경우 모두 95% 구간이 0을 포함했다. Qwen 경보가 정한 시점에서도 갱신한 확률이 수신 때의 확률보다 두 환경에서 모두 앞서지 못했다. 내부 판독과 같은 쓰기의 쌍선형 근사 사이에도 일관된 우위가 없었다. 이 실험은 기록 선택의 효과를 비교했다. 원본 확인 자체의 이득이나 모든 내부 기억의 효용에 대한 결론으로 확대할 수 없다.

[시험 등록](experience-trust-followup.md#r23822397-이전-기록-선택의-독립-반증-시험) · [쌍선형 비교 등록](experience-trust-followup.md#r23982399-같은-쓰기-가중치의-쌍선형-근사와-독립-비교-등록) · [정답 전 예측 공개](https://github.com/JDeun/relational-tool-memory/commit/ecf07b7f7da8ca186ac6485c60fc42194cc89e09) · [채점과 독립 검산](experience-trust-followup.md#r23962399-지난-기록-선택의-독립-시험-결과)

보관된 관측, 네 번째까지의 내부 판독, 고정한 예측, 서명 응답으로 재현한다. 아래 채점은 새 요청을 보내지 않는다. 공개 커밋의 파일 대조에는 해당 커밋을 포함하는 Git 이력이 필요하다. 독립 시험용 입력과 판독을 다시 계산하려면 별도 복제본에서 R2390을 보존하고 R2391·R2392·R2394의 출력 경로를 비워 다음을 실행한다. 실행 시간은 환경에 따라 변하므로 공개 해시 검산은 원래 파일을 둔 복제본에서 한다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=research/evaluations/rtm_carry_online_current_recall
python "${d}_inputs.py"
python "${d}_read.py" "$QWEN_08" 0b4e74df177bbb2fb9477aad03d8b749a0fa8904b848718d78b41f990e1ba895
python "${d}_frozen.py" 348df09e22ee51bb8f6777f99c62f205228ba9395a0f39e4612489835f5c0013
```

## 지금까지의 단서로 어떤 기록을 확인할지 다시 배운다면

[개발 이력 384개의 결과](experience-trust-followup.md#r24072408-지금-다시-읽어서-고른-결과)에서 과거의 경험은 유지하고 지금까지 관측한 변화와 고장, 복귀 가능성을 다시 읽었다. 확인할 기록에 따라 두 요청 뒤부터 예측 오차가 얼마나 달라지는지 학습했다. 갱신한 오류 확률에 Qwen 내부 보정을 더하면 두 일정에서 선택은 23.47%, 34.10% 바뀌었지만 전체 오차가 각각 0.000023, 0.000018 커졌다. 새 후보를 채택하지 않았다.

훈련 재현에는 R2406 출력이 없는 별도 복제본에서 QWEN_08에 같은 Qwen3.5-0.8B-Base 경로를 지정한다. 다른 기기에서 다시 만든 가중치의 해시가 다르면 차이를 별도 검토한다. 아래 저장 자료 채점에는 공개 원본을 쓴다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python research/evaluations/rtm_carry_online_current_rank_data.py
python research/evaluations/rtm_carry_online_current_rank_fit.py "$QWEN_08" 2cc1bb2572cf875584fcf2e613dfa2910c8923042d8c053de7fcc7275854e646
```

## 확인할 기록을 바꾸는 보정을 약하게 한다면

[보정의 강도를 0부터 1까지 조사한 결과](experience-trust-followup.md#r24092411-고정-강도의-한계)에서 어느 한 강도로도 전체와 복귀 오차를 모두 가장 좋은 대조보다 낮출 수 없었다. 이 결론은 개발 자료와 이번 가중치에 한정된다. 다음 비교에서는 같은 기록을 골라 같은 응답을 받은 뒤 예측에 반영할 비중을 학습한다.

## 같은 기록을 확인했다면 얼마나 반영해야 할까

[개발 요청 24,576건](experience-trust-followup.md#r24172418-원본-확인이-같은-경우의-결과)에서 같은 원본을 한 번 확인해 같은 시점에 받았다. Qwen 내부 RTM은 그 확인으로 생긴 예측 변화의 평균 약 59%를 반영했다. 두 일정에서 관계 쓰기를 끄고 절반만 반영할 때보다 전체 오차가 줄었다. 하지만 직접 계산과 전부 반영이 모두 더 정확했다. 넷째 확인에서는 세 묶음 모두 규칙 변경, 검사기 고장과 규칙 복귀에서 미반영보다 평균 오차가 작았다.

훈련 재현은 R2415 출력이 없는 별도 복제본과 같은 Qwen3.5-0.8B-Base 경로를 쓴다. 저장한 결과를 대조할 때는 아래 공개 원본을 사용한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
python research/evaluations/rtm_carry_online_current_trust_data.py
python research/evaluations/rtm_carry_online_current_trust_fit.py "$QWEN_08" 81123ce1a680121c7e26a32f890744a5281becc10dfc07ed66eca166fcbd6d9a
```

## 같은 가중치로 확인 결과를 얼마나 믿을까

[세 모델의 전이 결과](experience-trust-followup.md#r24232425-같은-비중-조절-가중치를-옮긴-결과)에서 같은 확인에 따른 예측 변화를 Qwen 2B는 약 59%, OLMo는 47%, Gemma는 84~85% 반영했다. Gemma의 경보 시점에서는 모델 내부 판독이 같은 가중치의 쌍선형 근사보다 정확했다. 별도 학습한 직접 계산에는 뒤졌다. 백본 셋과 두 일정을 조합한 여섯 경우에서 공통 직접 계산의 전체 평균 오차가 모두 낮았다. 모델별 재학습은 하지 않았다.

[Qwen 0.8B에서 반영 비중을 보정](experience-trust-followup.md#r24312432-순서를-유지하고-반영-비중을-보정한-결과)하면 원래 내부 방식보다 두 일정의 전체 오차가 0.000047, 0.000025 줄었다. 같은 보정을 적용한 직접 계산과 차이는 불확실했다. 모두 기존 개발 이력 384개를 사용한 결과다.

원점수 생성은 R2297·R2300과 같은 모델 경로 및 연구 환경에서 다음과 같이 실행한다. 실행 시간이 원본에 들어가므로 다시 생성한 파일은 별도 디렉터리에 둔다. 저장 원본으로 채점할 때는 아래의 `check_result` 명령과 공개 해시를 사용한다. 0.8B 훈련 점수와 보정 함수 재생성은 해당 출력이 없는 별도 복제본에서 한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
work=$(mktemp -d)
s=research/evaluations/rtm_carry_online_current_trust
python "${s}_port.py" "$QWEN_2B" 2B "$work/2b.npz"
python "${s}_port.py" "$OLMO_1" olmo-1b "$work/olmo.npz"
python "${s}_port.py" "$GEMMA_E2B" gemma-e2b "$work/gemma.npz"
python "${s}_train.py" "$QWEN_08"
python "${s}_isotonic.py" 427de9a177e187381175414ab8662404334c1503d399789d5ee5204220be8dad
```

## 각 경험을 구분해서 믿는 데서 이득이 나왔을까

[같은 확인 순번과 원본 일치 여부 안에서 비교](experience-trust-followup.md#r24332436-같은-시점과-확인-결과-안에서-비중을-다르게-주는-효과)했다. Gemma의 경보 시점 이득은 같은 집단에 평균적으로 더 높은 비중을 준 효과로 설명할 수 있었다. 집단 안에서 사례별로 비중을 다르게 준 이득은 네 백본 모두 두 일정에서 불확실했다. 다른 개발 사례로 집단 평균을 구한 분석이라 새 사례에 바로 쓰는 예측 규칙으로 볼 수 없다.

## 비슷한 경험 사이의 차이만 학습한다면

[두 이력을 짝지은 개발 실험](experience-trust-followup.md#r24432444-사례별-편차에-집중한-개발-결과)에서 집단 평균을 훈련 중 고정하고 각 사례에 비중을 조금씩 다르게 주도록 학습했다. 두 일정 모두 약 32%에서 비중을 0.01 이상 바꿨다. 집단 평균 대비 전체 Brier 감소는 각각 0.00000034, 0.00000042로 불확실했고 같은 가중치의 쌍선형 근사와도 거의 같았다.

훈련은 R2441 출력이 없는 별도 복제본에서 R2412의 자료와 Qwen3.5-0.8B-Base를 사용한다. 연구용 환경에서 `python research/evaluations/rtm_carry_online_current_trust_centered.py "$QWEN_08"`을 실행한다. 아래 채점은 저장된 가중치를 사용한다.

## 확인한 경험의 비중을 네 모델에서 독립 시험하면

[새 요청 16,384건의 독립 시험](experience-trust-followup.md#r24652466-독립-시험-판정과-검산)에서 Qwen 0.8B와 2B, OLMo 1B, Gemma E2B를 비교했다. 확인한 내용을 쓸 때 오차가 줄어드는 경우가 있었지만, 같은 내용으로 직접 계산한 방식보다 내부 기억이 일관되게 앞서지 못했다. 특히 시점 이동 환경에서는 확인 결과 전부 반영이 전체에서 가장 좋았고, 출처가 맞고 규칙이 복귀한 구간에서는 확인 미반영이 가장 좋았다. [정답을 알고 계산한 상한](experience-trust-followup.md#r24672470-비중-조절의-사후-상한)에서는 확인 당시 한 번 정한 비중을 유지할 때보다 요청별로 바꿀 때 개선 여지가 더 컸다.

재현에는 저장소 루트의 연구용 Python 환경을 쓴다. 공개한 입력과 모델 판독을 재사용하는 경우 아래 `check_result`와 검산만 실행한다. 판독 원본을 다시 만들려면 해당 출력이 없는 별도 복제본에서 연구 환경과 같은 체크포인트 경로를 지정한다. 모델별 판독 시간도 원본 파일에 들어가므로 다른 실행에서 나온 파일 전체의 해시가 달라질 수 있다. 이 경우 점수 배열과 검사 오차를 비교한다. 아래 명령은 서명된 목표 응답을 새로 요청하지 않는다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=research/evaluations/rtm_carry_online_current_trust
r=research/results/rtm-autoresearch
python "${s}_inputs.py"
python "${s}_responses.py"
hash=$(shasum -a 256 "$r-2455-responses.npz" | cut -c1-64)
python "${s}_read.py" "$QWEN_08" "$hash"
python "${s}_transferred.py" "$QWEN_2B" 2B "$r-2457-response-2b.npz" "$hash"
python "${s}_transferred.py" "$OLMO_1" olmo-1b "$r-2458-response-olmo.npz" "$hash"
python "${s}_transferred.py" "$GEMMA_E2B" gemma-e2b "$r-2459-response-gemma.npz" "$hash"
python "${s}_frozen.py" $(shasum -a 256 "$r-2456-response-08.npz" "$r-2457-response-2b.npz" "$r-2458-response-olmo.npz" "$r-2459-response-gemma.npz" | cut -c1-64)
```

## 원본을 확인한 뒤 요청마다 비중을 바꾸면

[Qwen 0.8B 개발 비교](experience-trust-followup.md#r24712477-확인한-사실의-비중을-매번-다시-계산한-결과)에서는 같은 원본을 한 번 확인하고 이후 요청마다 현재 예측과 경과 시간을 보고 비중을 다시 정했다. 원래 규칙이 돌아온 구간에서 두 일정 모두 MLP보다 평균 오차가 줄었다. 경보 일정에서는 전체 오차가 커졌다. 같은 방식에서 내부 관계 쓰기를 제거한 대조와 비교한 차이도 불확실했다. 이 후보는 채택하지 않았다.

## 이력 하나가 복귀 구간의 이득을 설명할까

[이력 384개를 하나씩 제외](experience-trust-followup.md#r24782480-이력-제외와-동시-하한)해도 규칙 복귀 구간에서 내부 갱신이 MLP보다 평균 오차가 낮았다. 두 일정과 전체·복귀 구간, 여덟 대조를 함께 고려한 95% 하한은 모두 0 이하였다. 이 신호만으로는 후보를 채택할 수 없다.

## 과거 경험의 영향이 지속되는지 추적하면

[시간에 따른 차이를 사용한 개발 비교](experience-trust-followup.md#r24812486-두-예측의-차이가-지속되는-정도를-사용한-결과)에서는 확인 사실을 쓸 때와 쓰지 않을 때의 예측 차이가 얼마나 지속됐는지 기록했다. 기존 내부 후보보다 전체와 규칙 복귀 평균 오차가 두 일정에서 조금 줄었다. 전체 오차는 시간 정보를 동일하게 쓴 MLP와 같은 쓰기의 쌍선형 근사보다 컸다. 미리 정한 32개 비교 중 동시 하한이 양수인 경우는 없었다.

## 내부 쓰기와 확인 결과의 반영 비중을 함께 학습하면

[Qwen3.5-0.8B의 네 출력으로 학습](experience-trust-followup.md#r24872494-네-출력으로-내부-쓰기와-신뢰도를-함께-학습한-결과)하자 두 일정 모두에서 관계 쓰기를 끌 때보다 평균 오차가 작았다. 다만 직접 계산을 포함한 48개 비교 중 동시 하한이 양수인 경우가 없었다. 이전 내부 후보보다 규칙 복귀 오차도 커져 채택하지 않았다.

아래 명령으로 가중치를 다시 만들 수 있다. 모델 경로에는 앞선 0.8B와 같은 체크포인트를 쓴다. 저장된 판독만 재사용할 때는 아래 재현 절차의 채점 명령만 실행한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_trust_joint.py "$QWEN_08"
```

## 입력 문장이 고정된 내부 판독을 줄일 수 있을까

[수식과 검산](experience-trust-followup.md#r24952500-미리-계산한-투영으로-같은-판독을-얻은-결과)에서 Qwen3.5-0.8B의 마지막 질의가 쓰는 두 위치를 고정했다. 입력 문장이 같으면 주의 점수에 따른 마지막 블록 잔차의 변화는 16개 방향에 머문다. 이 방향과 기준점 하나에 필요한 두 투영을 한 번만 계산해 쓴다. 같은 개발 입력 13,824개에서 판독 중앙 시간은 6.26초에서 2.86초로 줄었다. 최종 예측 확률의 최대 차이는 2.27×10⁻¹³ 이하였다. 채점 결과와 정확도 판정은 유지됐다.

아래는 시간 측정을 포함한 재실행 명령이다. 새 실행은 시간과 파일 해시가 달라질 수 있으므로 새 출력 파일이 없는 복제본에서 실행한다. 기존 측정의 재채점은 아래 재현 절차에 별도로 수록했다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_trust_folded.py "$QWEN_08"
```

## 내부 점수가 경험마다 달라야 도움이 될까

[개발 자료 세 묶음을 번갈아 제외](experience-trust-followup.md#r25012505-공동-학습에서-경험마다-판독을-달리한-효과)하고 다른 두 묶음의 평균 점수와 비교했다. 전체 이득은 상당 부분 공통 점수로도 얻었다. 출처가 맞고 규칙이 원래대로 돌아온 구간에서는 공통 점수가 오차를 키웠고 개별 점수가 평균적으로 오차를 줄였다. 개별 점수의 추가 이득은 불확실했다.

## 복귀할 가능성이 높을 때 개별 경험을 더 믿으면

[관측에서 추정한 복귀 가능성](experience-trust-followup.md#r25062512-추정한-복귀-가능성에-따라-개별-경험을-반영한-결과)으로 훈련 이력의 평균과 현재 경험의 판독을 섞었다. 개발 이력에서 개별 경험의 판독을 그대로 쓸 때보다 규칙 복귀 오차가 두 일정 모두 커졌다. 반대로 섞는 경우와의 차이도 불확실해 채택하지 않았다.

훈련 이력의 기준 벡터를 다시 만들 때 다음 명령을 쓴다. 보관된 벡터를 쓰면 재현 절차의 채점 명령만 실행한다.

```sh
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/evaluations/rtm_carry_online_current_trust_centers.py "$QWEN_08"
```

## 공통 점수와 개별 점수를 섞는 것만으로 충분할까

[복귀 가능성을 열 구간으로 나누어 최적화](experience-trust-followup.md#r25132518-복귀-가능성을-열-구간으로-나눈-비중의-상한)했다. 정답을 알고 구간별 비중을 자유롭게 정하더라도 경보 일정의 규칙 복귀 구간에서 확인 미반영보다 평균 오차가 최소 약 0.00004216 컸다. 이 계산은 현재 개발 표본과 동결한 두 점수를 섞는 범위에만 적용된다.

## 확인을 완전히 무시할 수 있다면 무엇을 구분해야 할까

[최종 예측의 비중을 0에서 1까지 허용](experience-trust-followup.md#r25192524-최종-예측의-반영-범위를-넓힌-사후-상한)해도 복귀 가능성만 구분하면 네 기준을 동시에 넘을 수 없었다. 원본 일치 여부까지 구분하자 이 개발 표본에서 네 기준을 모두 넘는 비중이 존재했다. 정답을 보고 계산한 결과여서 새 요청에서 그런 비중을 찾을 수 있는지는 따로 검증해야 한다.

## 집단 비중과 개별 경험의 효과를 따로 학습하면

[훈련 이력 128개로 추정한 비중](experience-trust-followup.md#r25252531-훈련-이력에서-집단-비중과-개별-조정을-분리한-결과)을 개발 이력 384개에 적용했다. 집단 비중에 내부 판독을 더하면 규칙 복귀 구간에서 두 일정 모두 평균 오차가 작아졌지만 경보 일정의 전체 오차가 커졌다. 48개 동시 하한 중 양수인 경우가 없어 채택하지 않았다.

## 같은 상황에서도 경험마다 비중을 조절하면 더 정확할까

[새 요청 16,384건](experience-trust-followup.md#r25492551-독립-복귀-시험과-검산)에서 Qwen 두 크기, OLMo, Gemma를 비교했다. 확인 시점과 정보가 같을 때 네 모델 모두 확인 결과를 무시하는 것보다 전체 평균 오차가 작았다. 상황별 공통 비중만 적용하거나 확인 결과를 전부 쓰는 쪽이 네 모델 모두보다 정확했다. 규칙 복귀 후의 개별 조정은 16개 중 10개에서 평균상 앞섰지만 동시 하한은 모두 0 이하였다. [조정 강도를 줄이는 계산](experience-trust-followup.md#r25522554-개별-조정을-약화하면-해결될까)에서도 전체와 복귀의 모든 조건을 함께 개선하는 공통 강도는 없었다.

재현에는 저장소 루트의 연구용 Python 환경을 쓴다. 공개한 입력과 모델 판독을 재사용하는 경우 아래 `check_result`와 검산만 실행한다. 판독 원본을 다시 만들려면 해당 출력이 없는 별도 복제본에서 연구 환경과 같은 체크포인트 경로를 지정한다. 모델별 판독 시간도 원본 파일에 들어가므로 다른 실행에서 나온 파일 전체의 해시가 달라질 수 있다. 이 경우 점수 배열과 검사 오차를 비교한다. 아래 명령은 서명된 목표 응답을 새로 요청하지 않는다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=research/evaluations/rtm_carry_online_current_pool
r=research/results/rtm-autoresearch
python "${s}_inputs.py"
python "${s}_responses.py"
hash=$(shasum -a 256 "$r-2542-responses.npz" | cut -c1-64)
python "${s}_read.py" "$QWEN_08" "$hash"
python "${s}_transfer.py" "$QWEN_2B" 2B "$r-2544-response-2b.npz" "$hash"
python "${s}_transfer.py" "$OLMO_1" olmo-1b "$r-2545-response-olmo.npz" "$hash"
python "${s}_transfer.py" "$GEMMA_E2B" gemma-e2b "$r-2546-response-gemma.npz" "$hash"
python "${s}_frozen.py" $(shasum -a 256 "$r-2543-response-08.npz" "$r-2544-response-2b.npz" "$r-2545-response-olmo.npz" "$r-2546-response-gemma.npz" | cut -c1-64)
```

## 새 관측을 받을 때 관계를 다시 읽으면 좋을까

[훈련 이력을 바꿔 가며 여덟 번 계산](experience-trust-followup.md#r25552560-여덟-번의-방향-일치-검사-결과)하고 모두 같은 방향일 때만 조정했다. 경보 일정에서 전체 평균 오차가 줄었지만 원래 규칙으로 돌아온 뒤에는 두 일정 모두 이전 방식보다 오차가 커졌다.

[확인한 경험을 유지하면서 관계를 갱신](experience-trust-followup.md#r25612568-같은-경험에-새-관계를-쓴-결과)하면 두 일정 모두 복귀 평균 오차는 줄고 전체 평균 오차는 늘었다. 도구 확인은 한 번으로 같았지만 내부 판독은 4.4~5.5배로 늘었다. 두 개발 실험 각각 48개 비교에서 양수인 동시 하한이 없어 채택하지 않았다.

아래 재현 목록은 저장된 판독을 사용한다. 비중의 처리 시간과 모델 원본 판독을 다시 측정하려면 연구용 Python 환경을 쓰고 R2564 출력 파일이 없는 별도 복제본에서 실행한다. 측정 시간이 바뀌므로 전체 파일 해시 대신 점수와 입력 배열을 비교한다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=research/evaluations/rtm_carry_online_current_pool
python "${s}_stability_time.py" 946486b03712e34bf98ef4909c938ee82c1516782fd3c3ccd12bdead7921084f
python "${s}_refresh.py" "$QWEN_08"
hash=$(shasum -a 256 research/results/rtm-autoresearch-2564-refresh.npz | cut -c1-64)
python "${s}_refresh_score.py" "$hash"
```

## 한 번 더 읽을 시점을 바꾸면 해결될까

[우세한 원인 추정이 바뀌는 순간](experience-trust-followup.md#r25692572-한-번만-관계를-갱신한-결과)에 한 번 더 읽는 방식은 바로 다음 관측에서 다시 읽는 방식보다 개발 지표 네 개 모두 평균 오차가 컸다. [정답을 알고 최적의 시점을 골라도](experience-trust-followup.md#r25732576-판독-시점만-바꾸는-방법의-한계) 두 일정 모두 가장 좋은 대조의 전체 평균 오차에 도달할 수 없었다. 동결한 쓰기와 비중 계산을 유지하며 한 번 더 읽는 경우에 해당한다.

## 직접 계산에 없는 내부 출력이 예측을 개선할까

[직접 계산으로 설명되는 부분을 뺀 실험](experience-trust-followup.md#r25772583-직접-계산에-내부-출력을-추가한-결과)에서 Qwen3.5-0.8B의 보정은 두 일정 모두 규칙 복귀 후 평균 오차를 줄였지만 전체 평균 오차는 늘렸다. [비중을 올리거나 내린 효과를 분리](experience-trust-followup.md#r25842587-신뢰도-조정을-방향별로-분리한-결과)하자 낮추는 쪽에서 이 차이가 나타났다. [상향만 적용한 개발 비교](experience-trust-followup.md#r25882592-개별-상향과-일괄-상향의-비교-결과)에서 네 평균이 공통 직접 계산보다 좋았지만 훈련에서 상향 폭을 맞춘 일괄 조정에는 세 지표만 앞섰다. 동시 하한은 모두 0 이하였다.

## 원본을 확인한 뒤 새로 얻은 정보가 도움이 될까

[Qwen3.5-0.8B에서 두 응답을 가정한 실험](experience-trust-followup.md#r25932600-원본을-확인한-뒤-새로-알게-된-값의-효과)에서 원본을 확인하기 전의 예상과 실제 응답의 차이만 따로 반영했다. 도구 원본은 한 번만 확인했다. 기존 내부 보정보다 개발 이력 384개의 전체 평균 오차는 두 일정에서 각각 0.00001766, 0.00000530 낮았고, 출처가 맞고 규칙이 돌아온 구간에서는 0.00003473, 0.00005232 높았다. 같은 두 입력을 쓰는 직접 계산과 비교하면 전체 오차는 조금 높고 복귀 구간의 오차는 낮았다. 60개 비교에서 동시 하한이 양수인 경우가 없어 채택하지 않았다.

아래 재현 목록의 `check_result`는 저장된 두 응답의 판독을 쓴다. 판독 자체를 다시 만들려면 연구용 환경에서 R2595와 R2598 출력이 없는 별도 복제본과 Qwen3.5-0.8B 체크포인트를 사용한다. 시간 측정 때문에 파일 해시는 달라질 수 있어 입력·점수·검사 오차를 대조한다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=research/evaluations/rtm_carry_online_current_pool
r=research/results/rtm-autoresearch
python "${s}_replies.py" "$QWEN_08"
reads=$(shasum -a 256 "$r-2595-replies.npz" | cut -c1-64)
python "${s}_reply_fit.py" "$reads" > "$r-2598-replies.json"
trained=$(shasum -a 256 "$r-2598-replies.json" | cut -c1-64)
python "${s}_reply_score.py" "$trained"
```

## 원본 확인 전의 예상과 새 사실을 따로 학습하면

[두 항의 가중치를 분리한 개발 비교](experience-trust-followup.md#r26012607-예상과-새-정보를-따로-학습한-결과)에서 새 정보만 쓸 때보다 규칙 복귀 구간의 평균 오차가 두 일정에서 각각 0.00003451, 0.00005844 줄었다. 전체 평균 오차는 0.00001666, 0.00000852 늘었다. 두 항을 분리한 직접 결합과 비교해도 같은 방향이었다. 두 신호를 따로 학습하는 방식은 채택하지 않았다.

## 기존 내부 후보들을 섞으면 전체와 복귀 오차를 함께 줄일 수 있을까

[정답까지 이용한 개발 이력의 상한](experience-trust-followup.md#r26082611-기존-후보를-섞을-때의-상한)에서 여섯 내부 후보의 예측을 어떤 고정 비율로 섞어도 두 일정 모두 지표별 최선의 대조를 함께 넘지 못했다. 원본 일치, 두 예측의 충돌, 확인 후 경과 시간에 따라 여덟 조합으로 나누어도 마찬가지였다. 확인 무시·전부 반영과 직접 계산 두 가지까지 추가하면 두 일정에 동시 개선 예가 있었다. 정답을 보고 고른 예여서 실제 성능을 나타내지 않는다.

## 확인한 뒤 비중을 정할 때 내부 판독이 꼭 필요했을까

[내부 후보를 빼고 다시 계산한 상한](experience-trust-followup.md#r26122615-내부-후보를-뺀-사후-비교)에서 같은 확인 시점과 대상을 유지하면 내부 후보 없이도 두 일정에서 전체와 복귀 오차를 함께 줄이는 예가 있었다. 원본 일치, 예측 충돌, 확인 후 경과 시간에 따라 조합을 바꿀 수 있을 때, 내부 여섯 후보를 더해 높일 수 있는 최적값의 차이는 경보 약 0.000000088, 넷째 약 0.000002207이었다. 두 최적값 모두 정답으로 계산했다. 학습된 정책의 효과나 다른 구조의 한계로 해석하지 않는다.

## 이후 관측으로 이미 확인한 경험의 가치를 다시 계산하면

[확인 당시와 이후의 오류 확률을 비교](experience-trust-followup.md#r26162623-확인-당시와-이후의-오류-확률로-새-정보의-비중을-바꾼-결과)했다. 원본 응답은 유지한 채 이후 관측에서 같은 사실을 얼마나 예상할 수 있는지 다시 계산했다. 확인 여부에 따라 예측이 달라지는 요청 중 오류 확률이 1%포인트 넘게 변한 가중 비율은 경보 65.83%, 넷째 52.81%였다. 확인 당시 확률을 고정한 R2600보다 네 지표의 평균 오차가 모두 조금 늘었다. 60개 동시 하한 중 양수가 없어 채택하지 않았다.

아래 재현 목록은 R2618의 저장된 확률을 사용한다. 확률을 처음부터 만들려면 R2618 출력이 없는 별도 복제본에서 같은 환경으로 `python research/evaluations/rtm_carry_online_current_pool_posterior.py`를 실행한다.

## 기록의 오류 확률을 언제 갱신하면 손해가 생겼을까

[학습과 추론의 입력을 교차](experience-trust-followup.md#r26242627-갱신-효과를-학습과-추론으로-나눈-결과)했다. Qwen3.5-0.8B에서 추론 시 갱신의 평균 효과는 네 지표 모두 손해였다. 학습 시 갱신의 평균 효과는 전체에서는 손해, 규칙 복귀 구간에서는 이득이었다. 직접 계산을 포함한 32개 양측 동시 구간이 모두 0을 포함해 어느 쪽이 손해의 원인인지는 확정하지 못했다.

## 확인한 사실을 다른 기록에 얼마나 넓게 적용할까

[원본을 확인한 기록을 보존하는 세 방식](experience-trust-followup.md#r26282635-확인한-사실을-다른-기록에-전파하는-범위를-학습한-결과)을 Qwen3.5-0.8B에서 비교했다. 확인한 기록만 고치는 방식보다 RTM이 개발 이력의 전체 평균 Brier를 경보 0.00007117, 넷째 0.00003478 낮췄다. 두 차이는 60개 비교의 동시 하한이 양수였다. 공동 갱신을 그대로 적용하면 두 일정 모두 평균 오차가 더 낮았다. 규칙 복귀 구간의 보호 조건에도 미달해 채택하지 않았다.

재현 목록은 세 예측이 담긴 R2630을 읽는다. 원본에서 확률을 다시 계산해 검산하려면 같은 환경으로 `python research/evaluations/rtm_carry_online_current_pool_propagate.py`를 실행한다.

## 확인한 기록에서 다른 기록으로 전파하는 효과가 네 모델에서 재현됐을까

[새 로컬 HTTP·MCP 요청 16,384건](experience-trust-followup.md#r26532655-네-모델에서-확인한-사실의-전파-효과를-검증한-결과)에서 네 모델은 같은 방식으로 학습한 직접 결합보다 16개 조건 모두 전체 평균 Brier가 작았다. 인접한 오류까지 반영한 공동 갱신 f와 비교하면 2개 조건에서만 평균상 앞섰고 규칙 복귀에서는 0개였다. 136개 동시 하한 중 양수는 없었다. 네 모델 모두 시점 이동과 넷째 확인이 겹친 조건에서 규칙 복귀 보호 기준에 미달했다.

저장한 자료로 재채점할 때는 아래 재현 목록의 `check_result`와 검산을 사용한다. 원본 관측에서 모델 판독을 다시 만들 때는 측정 결과 파일이 없는 별도 복제본과 같은 체크포인트를 쓴다. 시간 정보가 달라질 수 있으므로 판독 점수와 오차를 비교한다. 아래 절차는 새 목표 응답을 조회하지 않는다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=research/evaluations/rtm_carry_online_current_spread
r=research/results/rtm-autoresearch
python "${s}_inputs.py"
python "${s}_responses.py"
python "${s}_laws.py"
hash=$(shasum -a 256 "$r-2646-responses.npz" | cut -c1-64)
python "${s}_read.py" "$QWEN_08" "$hash"
python "${s}_transfer.py" "$QWEN_2B" 2B "$r-2648-response-2b.npz" "$hash"
python "${s}_transfer.py" "$OLMO_1" olmo-1b "$r-2649-response-olmo.npz" "$hash"
python "${s}_transfer.py" "$GEMMA_E2B" gemma-e2b "$r-2650-response-gemma.npz" "$hash"
python "${s}_frozen.py" $(shasum -a 256 "$r-2647-response-08.npz" "$r-2648-response-2b.npz" "$r-2649-response-olmo.npz" "$r-2650-response-gemma.npz" | cut -c1-64)
```

## 직접 결합의 조정 폭을 줄이면 내부 판독의 이득이 남을까

[같은 시험에서 예측의 폭을 맞춘 사후 진단](experience-trust-followup.md#r26562659-직접-결합의-조정-폭을-줄인-비교)에서는 네 모델 모두 내부 후보의 전체 평균 이득이 사라졌다. 네 모델에 걸쳐 원래 직접 결합보다 내부 후보가 평균 Brier를 0.00000524 낮췄고, 직접 결합을 상수 비중 쪽으로 당긴 방식은 0.00000658 낮췄다. 후자는 시험 입력에서 내부 모델의 예측을 사용해 조정 폭을 정했다. 독립적으로 검증한 직접 계산 정책은 아니다.

## 훈련 이력만으로 정하면 경험마다 갱신 범위를 다르게 할까

[마지막 계수를 여덟 번 나누어 학습한 결과](experience-trust-followup.md#r26602666-훈련-이력으로-결정한-조정-폭과-개발-결과), Qwen3.5-0.8B의 내부 판독에 따라 갱신 범위를 조절하는 비중은 0이었다. 확인한 원본은 유지했다. 개발 이력 384개에서 두 일정 모두 이전보다 평균 오차가 줄었지만 이 단계의 관계 판독을 끈 경우와 예측이 같았다. 관련 기록의 오류 가능성을 함께 계산하는 방식보다 전체와 규칙 복귀 오차가 컸다.

## 조정 폭만 바꾸면 공동 갱신을 따라갈 수 있을까

[개발 정답을 본 뒤 가장 유리한 폭을 계산해도](experience-trust-followup.md#r26672670-네-조정-방향에서-가능한-최저-오차), 두 일정에서 전체와 규칙 복귀의 최선은 경험별 조정을 끈 지점이었다. 내부 판독을 포함한 네 방식 모두 그 지점에서도 공동 갱신보다 오차가 컸다. 반대로 검사 장치 고장 중에는 내부 조정을 가장 크게 할 때 그 구간의 오차가 가장 작았다. 실제 고장을 미리 알 수 있는지는 별도 문제다.

## 검사 장치가 고장 난 동안에는 경험별 판단이 도움이 됐을까

[기존 네 모델 시험의 원인별 재분석](experience-trust-followup.md#r26712674-검사-장치-고장과-규칙-변경에서-반대로-나타난-평균-차이)에서 검사 장치 고장 중에는 네 모델 모두 공동 갱신보다 평균 오차가 작았다. 실제 규칙 변경과 복귀에서는 모두 컸다. 고장 중에도 확인 시점이 달라진 환경에서 넷째 기록을 확인하면 네 모델 모두 뒤졌다. 48개 동시 구간이 모두 0을 포함했고, 실제 고장 여부는 채점에만 썼다.

## 확인한 기록과 관련 기록의 영향이 충돌하면 어떻게 할까

[개발 이력 384개에서 확인한 결과](experience-trust-followup.md#r26752680-충돌할-때만-갱신-범위를-조절한-결과), 충돌할 때만 RTM의 전파 비율을 쓰면 항상 쓸 때보다 오차가 줄었다. 하지만 규칙 복귀 때는 고장 때보다 두 배 이상 자주 충돌했다. 두 일정의 전체 및 복귀에서 관련 기록을 항상 함께 갱신하는 직접 계산의 평균 오차가 더 작았다.

## 변화나 고장이 진행 중일 가능성이 낮으면 어떻게 할까

[훈련 이력에서 반영 비중을 학습](experience-trust-followup.md#r26812688-추정한-변화와-고장-확률에-따라-전파-범위를-조절한-결과)하자 이전에 충돌할 때마다 썼던 내부 조정을 전체 요청의 1.81%와 1.34%에서만 사용했다. 두 일정에서 공동 갱신보다 규칙 복귀 오차가 소폭 작고 전체 오차는 컸다. 관계 제거와의 차이는 불확실했고, 경보로 확인하면 복귀 구간에서 추가 확인을 무시할 때보다 손해가 남았다.

## 네 모델의 차이는 판독과 외부 비중 중 어디서 생겼을까

[기존 네 모델 시험에서 반영 비중을 맞춰 다시 비교](experience-trust-followup.md#r26892693-반영-비중과-내부-판독을-나눠서-비교한-결과)했다. 네 모델 모두 이전 내부 방식보다 전체 오차가 줄었지만 공동 갱신보다 전체와 복귀 오차가 컸다. 직접 결합에 같은 비중을 적용하면 전체의 평균 이득은 모델에 따라 부호가 달랐다. 40개 동시 구간은 모두 0을 포함했다.

## 과거와 지금의 규칙이 다를 때 확인한 사실을 어디까지 적용할까

[두 시점의 규칙이 다를 가능성을 함께 계산한 결과](experience-trust-followup.md#r26942703-규칙이-다른-경우에만-확인-효과를-제한한-결과), 다른 규칙일 때의 조건부 예측을 유지하면 공동 갱신보다 규칙 복귀 오차가 두 일정에서 소폭 줄었다. 전체 오차는 한 일정에서만 줄었다. 현재까지는 직접 계산의 효과다.

## 세 가지 신뢰 비중을 모델 내부의 두 쓰기와 함께 학습하면?

[Qwen3.5-0.8B에 학습한 338개 매개변수](experience-trust-followup.md#r27042712-규칙-차이와-두-조건부-예측의-반영-비중을-분리해-학습한-결과)는 규칙 차이의 확률, 다른 규칙일 때의 예측, 같은 규칙일 때의 예측을 각각 조절한다. 한 비중을 쓰는 내부 대조보다 규칙 복귀 평균 오차가 두 일정 모두 줄었다. 공동 갱신과 같은 크기의 직접 결합보다 전체 평균 오차가 두 일정 모두 컸다. 관계 쓰기를 제거해도 효과가 거의 같았다.

저장한 가중치와 점수로 아래 목록에서 채점을 재현할 수 있다. 가중치를 다시 학습할 때는 Qwen3.5-0.8B의 기존 체크포인트 경로를 `QWEN_08`로 두고 아래 명령을 쓴다. 입력·가중치·출력 배열을 기존 파일과 비교한다. 시간은 장비에 따라 달라진다.

```sh
python research/evaluations/rtm_carry_online_current_pool_conditional_fit.py "$QWEN_08"
```

## 다른 규칙의 경험을 약하게 반영하는 방향을 스스로 배울까

[초기값만 바꾼 개발 시험](experience-trust-followup.md#r27132720-중립과-반대-초기값으로-학습한-결과)에서 중립으로 출발한 RTM은 같은 규칙의 경험을 더 강하게 반영했다. 직접 결합과 시간 특징만 쓰는 대조도 같은 방향을 배웠다. 반대 초기값의 내부 후보는 평균에서 이 방향을 회복하지 못했다. 두 초기화 모두 경보에서 관계 제거보다 전체 오차가 작고 복귀 오차는 컸다. 재학습에는 `python research/evaluations/rtm_carry_online_current_pool_intercepts_fit.py "$QWEN_08"`를 쓴다.

## 변화 시점이 달라져도 기존 경험을 믿어야 할까?

[독립 시험 등록](https://github.com/JDeun/relational-tool-memory/commit/bc558582) · [예측 고정](https://github.com/JDeun/relational-tool-memory/commit/0bc73750) · [결과](../research/results/rtm-autoresearch-2739-boundary.json) · [관계 쓰기의 영향 범위](../research/results/rtm-autoresearch-2743-limits.json)

기존 네 계열의 새 HTTP·MCP 요청 16,384건에서 한 번 확인한 기록을 반영하는 내부 RTM과 무시하는 방식을 비교했다. 통상 시점에서는 네 모델 모두 두 일정에서 전체 평균 오차가 작았다. 변화 시점을 옮긴 환경에서는 네 모델 모두 두 일정에서 오차가 커졌다. 두 환경은 별도 이력을 사용했다. 시점만 바꾼 동일 요청의 인과 비교로 해석하지 않는다.

관련 기록의 오류까지 함께 갱신하는 직접 계산보다 RTM의 평균 오차가 작은 조건은 전체에서 12/16, 원래 규칙이 돌아온 뒤에는 4/16이었다. 주 비교 136개와 중립 초기화 보조 비교 32개에서 각각 동시 하한이 양수인 경우가 없었다. 주 후보에서 관계 쓰기 자체가 바꿀 수 있는 Brier 차이의 최대 절댓값은 모든 조건에서 확인 반영과 무시 사이의 기준 폭의 0.14% 미만이었다. 중립 초기화는 영향력을 키웠으나 규칙 복귀 평균 오차가 네 조건에서 모두 관계 제거보다 컸다. 네 모델 모두 미채택이다.

## 경험마다 계산한 값을 훈련 평균으로 바꾸면?

[개발 진단 등록](https://github.com/JDeun/relational-tool-memory/commit/a20976f9) · [훈련 판독](../research/results/rtm-autoresearch-2747-training-readouts.npz) · [개발 결과](../research/results/rtm-autoresearch-2750-average.json)

Qwen3.5-0.8B의 중립 초기화에서 관계 쓰기를 끌 때 사라지는 전체 평균 이득의 98.65%와 97.69%가 각각 경보와 넷째 일정에서 훈련 평균만으로도 남았다. 네 내부 상호작용 출력을 고정해도 시간과 확인 결과를 처리하는 다른 계산은 유지했다. 개별 경험에 맞춰 내부 출력을 달리한 이득은 48개 비교에서 입증되지 않았다. 개발 이력 384개에서 얻은 진단으로, 이 비율은 모델 전체의 정확도가 아니다.

## 환경이 바뀔 때 생기는 손해도 공통 보정으로 설명될까?

[사후 진단 등록](https://github.com/JDeun/relational-tool-memory/commit/bdf6cc0d) · [재분석](../research/results/rtm-autoresearch-2755-average.json)

이미 채점한 16,384건에 훈련 평균 대체를 적용했다. Qwen 0.8B 중립 후보가 변화 시점을 옮긴 환경에서 관계 제거보다 보인 전체 평균 손해의 99.50%, 100.10%가 개별 판독을 고정해도 남았다. 통상 환경에서 이득이 남은 비율은 96.71%, 39.90%였다. 개별 조정의 이득을 공통 보정과 분리할 필요가 있다. 새 독립 시험으로 세지 않는다.

## 변화 시점을 옮기면 확인 결과를 무시해야 할까?

[다섯 시험의 공통 계산](../research/results/rtm-autoresearch-2769-verification.json) · [공통 보정 고정 실험](../research/results/rtm-autoresearch-2764-reference.json)

R2739에서 변화 시점을 옮겼을 때 확인을 무시하는 편이 나았던 현상은 앞선 네 시험에서는 나타나지 않았다. 총 1,280개 이력과 81,920건의 요청에 같은 직접 계산을 대조했다. 경보 일정에서는 두 환경 모두 원본 확인을 반영하면 전체 평균 오차가 줄었고 동시 95% 구간도 양수였다. 규칙 복귀만 보면 두 일정, 두 환경 모두 차이가 불확실했다. 여러 시험의 어댑터 점수를 합치지 않았다.

개발 이력에서 공통 계산을 고정하고 각 경험과 대표 입력의 차이를 학습한 Qwen3.5-0.8B는 같은 절차로 학습한 직접 결합보다 네 평균 오차가 작았다. 직접 결합과 관계 제거에 대한 동시 우위가 없고 경보 일정의 복귀 보호 기준에 미달했다.

## 같은 가중치를 다섯 시험에 적용하면 내부 기억의 이득이 남을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/ab06ae8e) · [전체 결과](../research/results/rtm-autoresearch-2779-verification.json)

다섯 시험의 관측으로 Qwen3.5-0.8B와 대조군을 다시 계산했다. R2760의 내부 어댑터는 두 환경과 두 일정 네 조건 모두에서 관계 쓰기를 끌 때보다 전체 평균 오차가 컸다. 원래 규칙이 돌아온 뒤에는 공동 갱신보다 네 조건 모두에서 평균 오차가 작았다. 어느 쪽도 32개 동시 구간에서 통계적으로 입증되지 않았다. 같은 절차로 학습한 직접 결합에 비해서는 전체 3/4, 복귀 1/4에서 내부 평균 오차가 작았다. 기존 자료를 이용한 사후 진단이다.

## 임시 규칙에서 얻은 경험만 복귀 뒤에 약하게 쓰면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/25f6670a) · [계산과 채점](../research/evaluations/rtm_carry_online_current_pool_regime_paths_score.py) · [결과](../research/results/rtm-autoresearch-2788-direction.json)

원래 규칙으로 돌아왔을 가능성에 따라 임시 규칙 때 만든 기록의 영향을 줄였다. 개발 이력 384개에서 모든 관련 기록을 함께 갱신할 때와 비교해 전체 평균 오차는 두 일정 모두 소폭 줄었다. 복귀 구간은 경보 때 확인하면 개선되고 넷째 기회에 확인하면 악화됐다. 공동 갱신에 대한 네 차이 모두 동시 신뢰하한이 0 이하였다. 직접 계산의 진단이다.

## 복귀 뒤 임시 경험의 영향을 얼마나 줄일지 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/cdaf6a7d) · [학습 중단과 수정](https://github.com/JDeun/relational-tool-memory/commit/34323336) · [채점](../research/evaluations/rtm_carry_online_current_pool_reversion_score.py) · [결과](../research/results/rtm-autoresearch-2796-reversion.json)

Qwen3.5-0.8B의 새 내부 어댑터는 이전 R2760보다 두 일정에서 전체 평균 오차가 줄고 규칙 복귀 오차가 늘었다. 관계 기억을 끄거나 직접 계산으로 대체했을 때보다 두 일정 모두 전체 평균 오차가 약간 컸다. 이 차이들은 통계적으로 확실하지 않았다. 경보 일정에서 확인을 무시할 때보다 복귀 오차가 커 채택하지 않았다.

## 조정 폭을 아무리 잘 골라도 복귀 손해가 남을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/52d27a0c) · [하한 계산](../research/evaluations/rtm_carry_online_current_pool_reversion_limit.py) · [결과](../research/results/rtm-autoresearch-2800-limit.json)

개발 이력의 경보 일정에서 원래 규칙이 돌아온 뒤의 요청 1,423개를 따로 봤다. 정답을 미리 알고 매번 가장 좋은 비중을 골라도 임시 규칙에 해당하는 조건부 예측만 되돌리는 방법은 확인을 무시할 때보다 평균 오차가 컸다. 반대 방향까지 조절해도 같았다. 이 표본과 일정에서 해당 조정 범위가 좁다는 증거다. RTM 전체의 한계로 확대하지 않는다.

## 확인 결과를 이번 요청에서만 빼고 다시 쓸 수 있게 하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/bfd417da) · [판독](../research/results/rtm-autoresearch-2804-withhold.npz) · [결과](../research/results/rtm-autoresearch-2808-withhold.json)

개발 이력 384개에서 Qwen3.5-0.8B의 내부 RTM이 직접 결합과 관계 제거보다 두 일정의 전체와 규칙 복귀 네 지표 모두 평균 오차가 작았다. 공동 갱신보다 앞선 지표는 하나였다. 이 차이들은 통계적으로 확실하지 않았다. 확인 결과를 완전히 보류한 비율은 약 0.30%였다. 경보 뒤 규칙 복귀를 보호하지 못해 채택하지 않았다.

## 한번 낮춘 신뢰를 회복할 수 있게 하면 예측이 좋아질까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/e6ee7209) · [계산](../research/evaluations/rtm_carry_online_current_pool_withhold_resume.py) · [결과](../research/results/rtm-autoresearch-2812-resume.json)

같은 가중치로 한 번 낮춘 신뢰를 다시 높이지 못하게 했을 때와 비교했다. 부분 보류도 포함하면 유효 요청의 약 22~23%에서 내부 RTM의 예측이 달라졌다. 경보 일정은 전체 평균 오차가 줄고 규칙 복귀 평균 오차가 커졌다. 넷째 일정은 반대 방향이었다. 스무 개 동시 구간 모두 0을 포함했다.

## 새 관측이 들어올 때까지만 기다리면 어떨까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/0cff0766) · [계산](../research/evaluations/rtm_carry_online_current_pool_withhold_release.py) · [결과](../research/results/rtm-autoresearch-2816-release.json)

새 관측이 있을 때만 보류를 풀 수 있게 하자 매 요청 재사용 대비 두 일정에서 전체와 규칙 복귀 오차가 모두 커졌다. 네 차이의 동시 구간 모두 0을 포함했다. 경보 때 규칙 복귀를 보호하지 못했다. 검사 응답의 내용이 기존 경험을 지지하는지는 별도로 살펴야 한다.

## 새 응답이 과거 경험의 재사용을 지지할 때만 보류를 풀면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/085b201d) · [가린 응답 복원](../research/evaluations/rtm_carry_online_current_pool_withhold_evidence.py) · [결과](../research/results/rtm-autoresearch-2824-evidence.json)

개발 이력 384개에서 새 응답이 과거 기록의 만료 가능성을 낮출 때만 신뢰를 다시 높였다. 새 응답이 올 때마다 해제하는 경우보다 경보 일정의 규칙 복귀 평균 오차가 작았고 넷째 일정에서는 컸다. 두 차이 모두 불확실했고 확인을 무시한 경우보다 두 일정 모두 복귀 평균 오차가 컸다.

## 첫 후속 응답의 증거 강도를 관계 기억에 직접 쓰면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/a62e62ca) · [학습](../research/evaluations/rtm_carry_online_current_pool_response_write_fit.py) · [결과](../research/results/rtm-autoresearch-2834-response-write.json)

Qwen3.5-0.8B의 개발 이력 384개에서 첫 후속 응답의 증거 강도를 관계 쓰기에 넣었다. 두 일정의 전체와 규칙 복귀 네 지표 모두에서 관계 제거, 직접 결합, 공동 갱신과 부호 반전 대조보다 평균 오차가 컸다. 이 차이들은 통계적으로 확실하지 않았다. 두 일정 모두 복귀 보호에 실패해 채택하지 않았다.

## 실제 응답을 넣어야 두 번 읽는 비용만큼 나아질까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/7fab197a) · [같은 횟수로 판독](../research/evaluations/rtm_carry_online_current_pool_response_write_slopes.py) · [결과](../research/results/rtm-autoresearch-2840-slopes.json)

같은 모델에서 실제 응답을 넣어 두 번 읽는 방식과 미리 정한 두 값을 읽고 나중에 응답에 따라 선형으로 계산하는 방식을 비교했다. 실제 응답을 넣었을 때 두 일정 모두 전체 평균 오차가 컸고 복귀 오차는 작았다. 외부 대조 다섯 가지의 평균에는 네 지표 모두 뒤졌다. 16개 차이의 동시 구간이 모두 0을 포함했다.

## 후속 응답의 증거 방향을 뒤집는 편이 나을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/06aeea80) · [저장한 판독](../research/results/rtm-autoresearch-2848-response-read.npz) · [결과](../research/results/rtm-autoresearch-2853-response-panel.json)

기존 다섯 시험의 81,920개 요청에서 부호 반전은 변화 시점을 옮긴 두 일정에서만 전체 평균 오차가 작았다. 원래 부호로 쓴 내부 RTM은 규칙 복귀에서 관계 제거와 직접 결합보다 네 조건 모두 평균 오차가 작았다. 전체에서는 관계 제거보다 한 조건에서만 앞섰다. 이 차이들은 통계적으로 확실하지 않았고 시점을 옮긴 넷째 일정에서 검사 장치 고장 중 보호에 실패했다. 기존 자료를 다시 분석한 결과다.

## 규칙 복귀 이득은 일부 이력에 집중됐을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/1b8e2573) · [계산](../research/evaluations/rtm_carry_online_current_pool_response_panel_influence.py) · [결과](../research/results/rtm-autoresearch-2858-influence.json)

R2853에서 내부 RTM이 두 대조보다 규칙 복귀 평균 오차가 작았던 여덟 비교 중 두 개는 시험 하나를 제외하면 방향이 바뀌었다. 각 비교에서 양의 기여가 큰 다섯 이력이 양의 기여 합의 70.3~99.4%를 차지했다. 변화 시점을 옮긴 환경에서는 확인한 기록에 오류가 있을 때만 내부 방식의 복귀 평균 오차가 작았다. 조건별 32개 동시 구간 모두 0을 포함했다.

## 확인한 기록이 틀렸을 때만 후속 관계 쓰기를 켜면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/590b3b46) · [계산](../research/evaluations/rtm_carry_online_current_pool_response_panel_confirmed.py) · [결과](../research/results/rtm-autoresearch-2862-confirmed.json)

다섯 시험 재생에서 후속 내부 판독이 필요한 경로의 가중 비중이 18.83~19.58%였다. 변화 시점을 옮긴 환경에선 두 일정 모두 전체와 복귀 평균 오차가 항상 켜거나 끈 경우보다 작았다. 통상 환경에서는 방향이 엇갈렸고 이 차이는 통계적으로 불확실했다. 시점 이동 넷째 일정의 검사 장치 고장 중에는 확인 무시보다 오차가 여전히 컸다.

## 오류가 없는 경로의 후속 판독을 실제로 생략하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/e2f2618f) · [시간 원본](../research/results/rtm-autoresearch-2866-skip.json) · [검산](../research/results/rtm-autoresearch-2868-skip.json)

오류 경로를 실험 확률에 맞춰 펼쳐 실행했다. Qwen3.5-0.8B의 후속 판독 구간에서 항상 내부 36.58초, 조건부 내부 7.43초, 같은 조건의 직접 결합 0.00350초였다. 세 번 측정한 중앙값이다. 모든 계산 뒤에 선택한 R2862와 같은 예측을 유지하면서 조건부 내부의 판독 시간을 79.7% 줄였다. 전체 모델의 응답 시간은 측정하지 않았다.

## 오류를 확인한 뒤에만 관계를 쓰면 다른 모델에도 도움이 될까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/5e2b2c37) · [네 모델 비교](../research/results/rtm-autoresearch-2878-transfer.json) · [모델별 표와 재현](experience-trust-followup.md#r28692878-오류-확인-후-쓰기의-네-모델-비교-결과)

같은 다섯 시험의 81,920개 요청에서 네 모델 모두 통상 조건의 전체 오차가 확인을 무시했을 때보다 작았다. 같은 조건의 직접 계산과 관계 제거 대비 유의한 개선은 없었다. 시점 이동 때 두 일정의 전체와 복귀에서 두 대조 모두보다 평균 오차가 작았던 모델은 Qwen3.5-0.8B 하나였다. 넷째 기회에 확인하면 이 환경의 검사 장치 고장 구간에서 네 모델 모두 보호 기준을 통과하지 못했다.

## 손해를 피하려면 반드시 조절 시점을 앞당겨야 할까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/b9ec2d53) · [상한과 기여도](../research/results/rtm-autoresearch-2902-limits.json)

기존 다섯 시험에서 변화 시점을 옮기고 넷째 기회에 확인했을 때, 고장 중 실제 이득은 미확인 대비 −30.237이었다. 정답을 미리 알고 고르면 현재 허용한 순간에만 비중을 바꿔도 상한이 +446.837이었다. 단위는 Brier 차이의 백만 배다. 이 결과만으로 조절 시점이 너무 늦다고 결론낼 수 없다. 정답을 쓰는 상한은 실현 가능한 개선량을 의미하지 않는다.

## 오류 후에 확인의 영향을 일괄적으로 줄이면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/4b951ab2) · [이차식과 구간](../research/results/rtm-autoresearch-2907-shrink.json)

기존 다섯 시험에서 오류를 확인하고 후속 증거를 받으면 확인의 영향을 20% 줄였다. 고장 중의 손해는 사라졌지만 통상 넷째에서 규칙 복귀 손해가 새로 생겼다. 모든 보호 조건을 평균으로 만족하는 완화율은 내부 10.75~17.29%, 직접 결합 10.77~11.90%, 관계 제거 10.48~13.84%였다. 이 구간은 기존 자료에 맞춘 결과다.

## 오류를 확인한 때만 관계를 쓰는 효과가 새 시험에서 반복됐을까?

[주 등록](https://github.com/JDeun/relational-tool-memory/commit/b688e8f2) · [보조 등록](https://github.com/JDeun/relational-tool-memory/commit/6b13637f) · [예측 고정](https://github.com/JDeun/relational-tool-memory/commit/09e6541f) · [주 결과](../research/results/rtm-autoresearch-2898-confirmed.json) · [보조 결과](../research/results/rtm-autoresearch-2912-attenuation.json)

기존 422,144개와 ID가 겹치지 않는 새 로컬 요청 16,384개를 사용했다. 확인을 무시했을 때보다 네 모델의 전체 평균 오차는 네 조건 모두 0.040~0.071% 작았다. 160개 주 비교에서 양수인 동시 하한은 없었다. 규칙 복귀에서 Gemma가 같은 조건의 직접 결합보다 앞서던 이전 방향은 네 조건 모두 뒤집혔다. 완화 비율을 조절한 두 보조 후보도 각각 보호 조건 20개 중 여섯 개에서 평균 손해가 있었다. [독립 시험과 같은 자료의 보조 분석](experience-trust-followup.md#r2898r2912-오류-확인-후-쓰기와-완화의-독립-시험-결과)

## 신뢰 비중을 고장과 규칙 변경에 따로 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/dd1f8a2d) · [학습한 계수와 평가](../research/results/rtm-autoresearch-2919-causes.json)

기존 다섯 시험 중 네 개로 학습하고 하나로 평가하는 과정을 다섯 번 반복했다. 이동 넷째의 고장 중 단일 비율의 손해는 7.720, 원인별 비율의 손해는 1.110이었다. 같은 조건의 규칙 복귀는 이득 4.417에서 손해 3.037로 바뀌었다. 단위는 미확인 대비 Brier 차이의 백만 배다. 학습된 세 비율 가운데 고장에 대한 완화 계수는 다섯 번 모두 0이었다.

## 오류가 확인된 뒤에만 조절하는 구조로 피할 수 없는 손해가 있을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/7628d0f3) · [구간별 계산](../research/results/rtm-autoresearch-2924-limits.json)

새 시험에서 변화 시점을 옮기고 경보 때 확인한 뒤 검사 장치가 복구된 865개 요청을 분석했다. 전달 오류가 발견되고 후속 증거까지 온 경우만 조절하면 정답을 미리 알고도 네 모델 모두 미확인보다 Brier가 최소 0.00000878 컸다. 현재 정책에서 바꿀 수 없는 경로의 손해 때문이다. 이 결과는 해당 표본과 조절 범위에 한정된다.

## 전달이 정확한 기록의 영향도 복구 추정치에 따라 줄이면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/463e581a) · [여섯 시험의 사후 분석](../research/results/rtm-autoresearch-2930-agreement.json)

확인한 과거 기록 때보다 지금의 복구 추정치가 높아지면 그 차이만큼 확인의 영향을 줄였다. 정작 바꾸려던 고장 복구 구간에서 미확인 대비 손해가 352.376에서 373.632로 늘었다. 단위는 Brier 차이의 백만 배다. 이전 다섯 시험과 새 시험 각각에서 네 조건의 전체 오차도 모두 커져 이 규칙을 채택하지 않았다.

## 원본과 일치하는 경로만 별도로 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/27bb473e) · [교차 학습한 계수와 결과](../research/results/rtm-autoresearch-2938-agreement-fit.json)

기존 다섯 시험에서 한 시험씩 제외하고, 기록이 맞아도 후속 증거에 따라 확인 결과의 영향을 다시 학습했다. 내부 RTM에서 이를 끈 경우보다 전체 평균 오차가 감소한 곳은 네 조건 중 한 곳이고 복귀에서는 두 곳이었다. 고장 중 손해도 남아 미채택했다. [학습 방법과 대조별 차이](experience-trust-followup.md#r29312938-원본과-일치한-경험에-대한-별도-판독-학습-결과)

## 기존 비중이 0이나 1이면 추가 학습으로 바꿀 수 있을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/e6d0924b) · [계산](../research/results/rtm-autoresearch-2944-capacity.json)

기존 다섯 시험에서 일치 경로의 추가 판독 대상 중 82.0~90.6%는 R2938이 보류 비중을 바꿀 수 없었다. 시점 이동 넷째의 고장 구간에서는 정답을 알아도 미확인보다 Brier가 최소 0.00002850가량 컸다. 기존 계수만 더 학습해서 이 구간의 손해를 없앨 수 없다.

## 한 번 전부 믿거나 무시한 경험도 다시 판단하게 하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/59034df2) · [학습과 결과](../research/results/rtm-autoresearch-2950-reconsider.json)

기존 신뢰 결정이 0이나 1일 때도 후속 관측에 따라 바꿀 수 있게 했다. 기존 다섯 시험에서 Qwen3.5-0.8B의 이동 넷째 고장 중 손해는 기존 학습 30.259, 양 끝에서만 수정 35.696, 모든 비중에서 수정 33.094였다. 단위는 미확인 대비 Brier 차이의 백만 배다. 두 수정안 모두 기존 학습보다 전체에서 네 조건 중 한 곳만 유리했다. [구간별 비교](experience-trust-followup.md#r29452950-포화된-경험의-재검토와-두-학습-규칙-비교)

## 새 결정의 폭만 줄이면 해결될까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/d6b9aeb4) · [상태별 결과](../research/results/rtm-autoresearch-2955-parts.json)

기존 다섯 시험의 통상 경보에서 추가 학습 전보다 늘어난 오차의 약 93%는 확인 결과를 전부 반영하던 경로에서 나왔다. 이동 넷째 고장 중에는 정답을 보고 원래 보류 수준별로 가장 좋은 축소율을 골라도 내부 방식의 미확인 대비 손해가 30.036 남았다. 단위는 Brier 차이의 백만 배다.

## 과거 경험의 비중을 늘리거나 줄일 때의 손익을 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/9c223215) · [계수와 결과](../research/results/rtm-autoresearch-2962-signed.json)

Qwen3.5-0.8B에서 전달 내용이 원본과 일치할 때도 경험의 비중을 양쪽으로 조절하도록 학습했다. 기존 다섯 시험의 이동 경보에서 규칙 복귀 예측은 개선됐지만, 전체 오차는 네 조건 모두 추가 학습 전보다 커졌다. 통상 넷째 기회에 확인하면 복귀 때 확인을 무시한 경우에도 밀렸다. 이 변경은 채택하지 않았다.

## 같은 요청에서 기억이 다르게 전달되면 판단도 흔들릴까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/d6575f7a) · [경로별 분산과 평균 오차](../research/results/rtm-autoresearch-2968-dispersion.json)

과거 경험의 비중을 양방향으로 조절하자 네 조건 모두 전달 방식에 따른 예측 차이가 줄었지만 평균 예측이 정답에서 더 멀어졌다. 반대로 변화 시점을 옮기고 넷째 기회에 확인한 경우, 기존 방식이 고장 중에 손해를 본 이유는 경로에 따라 예측이 크게 달라졌기 때문이다. 같은 요청의 여러 경로를 비교한 사후 분석이며 실제 예측에는 한 경로만 쓴다.

## 학습할 때만 전달 경로 차이에 벌점을 주면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/15fa3262) · [계수와 시험별 결과](../research/results/rtm-autoresearch-2975-paired-cost.json)

분산 벌점을 두 배로 높이자 변화 시점을 옮긴 두 일정에서는 전체와 규칙 복귀 모두 내부 방식이 같은 학습을 한 직접 결합과 관계 제거보다 평균적으로 앞섰다. 그러나 넷째 기회에 확인하면 고장 중의 손해가 더 커졌고 통상 조건에서는 기존 판독을 이기지 못했다. 개발 자료에서 나온 차이로 두 후보 모두 채택하지 않았다.

## 요청마다 가장 유리한 신뢰 판단을 골라도 손해가 남을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/9b5bf2df) · [구간별 상한](../research/results/rtm-autoresearch-2980-routing-bound.json)

변화 시점을 옮기고 넷째 기회에 확인한 고장 구간에서, 정답을 보고 다섯 내부 방식의 예측을 요청마다 자유롭게 섞어도 확인 무시보다 오차가 컸다. 다섯 예측이 같은 경로의 손해 262.190을 나머지 경로에서 얻을 수 있는 최대 이득 257.175로 상쇄할 수 없었다. 단위는 Brier 차이의 백만 배다. 이 결과는 다섯 예측 사이에서만 고르는 방법에 한정된다.

## 확인 결과를 다음 관측 전까지 보류하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/fdbd9453) · [구간별 손익과 기여](../research/results/rtm-autoresearch-2986-deferral.json)

Qwen3.5-0.8B의 기존 다섯 시험에서 다음 관측 전까지 확인의 영향을 빼자 규칙 복귀 오차가 네 조건 모두 줄었다. 변화 시점을 옮겨 넷째 기회에 확인한 고장 구간에서도 확인 무시 대비 손해 30.237이 이득 22.965로 바뀌었다. 그러나 전체 오차는 기존 방식보다 네 조건 모두 늘었다. 단위는 Brier 차이의 백만 배다.

## 다음 관측 전까지 몇 퍼센트를 믿어야 할까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/3ed9c647) · [반영 가능 범위](../research/results/rtm-autoresearch-2992-partial.json)

기존 다섯 시험에서 모든 확인 결과를 절반만 반영하면 네 복귀에서 모두 개선됐다. 그러나 통상 경보의 전체 성능을 유지하려면 100%를 반영해야 하고, 이동 넷째 고장에서 확인 무시보다 나빠지지 않으려면 최대 48.73%까지만 반영할 수 있었다. 이 두 기준을 동시에 만족하는 하나의 고정 비율은 없었다.

## 확인 직후 관계 기억을 읽어 기록마다 반영 비율을 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/3d3f7b94) · [학습 계수와 비교](../research/results/rtm-autoresearch-3000-neutral.json)

기존 다섯 시험에서 일치와 오류에 서로 다른 고정 비율을 써도 전체 성능과 고장 보호를 함께 달성할 수 없었다. 기록별로 학습하니 내부 방식이 기존보다 네 복귀에서 나아졌지만 전체 세 곳에서 밀렸다. 같은 계수에서 관계를 끈 대조보다는 네 전체에서 앞섰고 네 복귀에서는 뒤졌다. 공통 입력만 따로 학습한 대조와 비교하면 전체 두 곳에서 앞섰다.

## 확인 직후에 개별 기록의 신호가 꼭 필요할까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/bb5d9b4d) · [평균과 시험별 결과](../research/results/rtm-autoresearch-3007-neutral-cells.json)

첫 후속 관측 이후의 판독을 같게 두고 확인 직후의 내부 신호만 바꿨다. 신호를 0으로 바꾸면 네 조건 모두 전체 성능이 떨어졌지만, 일치 여부와 확인 순번별 평균으로 바꾸면 경보 일정 두 곳의 전체 오차가 오히려 줄었다. 관계 신호가 0보다 좋다는 사실만으로 개별 기록이 유용하다고 볼 수 없다.

## 공통 판단을 고정하고 기록별 차이만 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/d2c22258) · [계수와 시험별 결과](../research/results/rtm-autoresearch-3015-centered.json)

기존 다섯 시험에서 Qwen3.5-0.8B의 내부 판독이 네 전체에서 기존 판독, 직접 결합과 관계 제거보다 평균 오차가 작았다. 첫 후속 관측 이후를 동일하게 맞춰도 직접 결합보다 앞섰다. 그러나 작은 MLP가 네 전체에서 내부 판독을 이겼다. 이동 넷째의 고장 구간에서는 확인 무시보다 손해가 남았다. 독립 시험 후보 기준에 미달했다.

## 작은 신경망이 판단한 뒤 내부 관계 기억을 더하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/655cebb9) · [시험별 계수와 결과](../research/results/rtm-autoresearch-3022-extra.json)

Qwen3.5-0.8B의 기존 다섯 시험에서 첫 후속 관측 전까지만 작은 MLP 판단에 내부 기억을 더했다. 규칙 복귀 네 조건 중 세 곳에서 평균 오차가 줄었지만 전체 오차는 네 곳 모두 커졌다. 같은 MLP에 두 번째 판독을 더하는 대조도 전체 네 곳 중 세 곳에서 내부 판독을 앞섰다.

## 첫 판독이 보지 못한 기록으로 두 번째 판독을 훈련하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/c16216f4) · [20개 조합과 결과](../research/results/rtm-autoresearch-3030-nested.json)

첫 단계에서 본 기록을 다시 채점하는 영향을 없애기 위해 학습 자료를 한 번 더 나눴다. 기존 다섯 시험에서 내부 판독을 추가한 조합은 이전 학습법보다 전체 네 조건 중 세 곳에서 개선됐지만, 작은 MLP 하나만 쓸 때보다 전체 네 곳에서 모두 오차가 컸다. 복귀에서는 세 곳이 나아졌다.

## 작은 신경망과 겹치는 정보를 빼면 어떤 효과가 남을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/caad189a) · [신호별 잔여량과 결과](../research/results/rtm-autoresearch-3037-projection.json)

작은 MLP의 신호로 선형 예측되는 부분을 빼니 내부 신호의 가중 제곱합은 약 23~25% 남았다. 그 차이를 학습해 MLP에 더하면 네 조건 모두에서 규칙 복귀 오차는 줄고 전체 오차는 커졌다. 복귀의 평균 개선이 다섯 시험에 일관되게 나타나지는 않았다.

## 복귀 가능성이 높을 때만 내부 기억을 더 믿으면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/c7ce6c1d) · [추정치와 시험별 결과](../research/results/rtm-autoresearch-3043-return-weight.json)

실제 복귀 여부를 알려주지 않고 그 시점에 추정한 복귀 확률만큼 내부 신호를 더했다. 기존 다섯 시험에서 작은 MLP 단독보다 규칙 복귀는 네 조건 모두, 전체는 두 조건에서 평균 오차가 줄었다. 경보 일정의 전체 오차는 두 조건 모두 소폭 늘었다. 차이는 작고 동일 자료에서 반복 탐색해 얻은 결과다.

## 규칙이 복귀했을 때의 이득은 언제 확인한 기록에서 나왔을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/988e33a0) · [순번별 기여](../research/results/rtm-autoresearch-3050-opportunity.json)

경보 일정에서 규칙 복귀의 평균 개선은 두 환경 모두 넷째 기회에 확인한 경로에서 나왔다. 첫 세 기회에 확인한 경로는 오히려 평균 손해가 있었다. 넷째 기회에만 추가 판독을 쓰면 통상 경보의 전체 오차가 줄었지만 이동 경보의 전체 오차가 늘었다. 확인 시점과 이력의 차이가 함께 반영돼 있다.

## 같은 판단 방식을 다른 모델의 관계 신호로 바꾸면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/0e3d439b) · [네 모델의 시험별 비교](../research/results/rtm-autoresearch-3058-early-score.json)

Qwen3.5-0.8B의 계수를 고정하고 확인 직후에 읽는 내부 신호만 바꿨다. 기존 다섯 시험에서 OLMo 2 1B 신호는 네 전체와 네 복귀에서 모두 작은 신경망 단독보다 평균 오차가 작았다. 같은 모델의 두 쓰기를 직접 계산한 쌍선형 근사보다 나은 곳은 여덟 곳 중 네 곳이었다. 실제 내부 계산의 고유한 이득은 아직 불확실하다.

## 내부 판독과 수식 근사 양쪽을 모델마다 따로 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/ccab8232) · [계수와 시험별 결과](../research/results/rtm-autoresearch-3066-early-refit.json)

기존 다섯 시험에서 각 모델의 내부 신호와 그 신호의 쌍선형 근사에 같은 방식으로 별도 계수를 학습했다. 내부가 근사보다 평균 오차가 작았던 조건은 네 모델 합계 32개 중 30개였다. 그러나 MLP6 단독과 다른 대조까지 모두 이긴 조건은 11개였다. 네 모델은 같은 요청을 사용하고 전체와 복귀 구간이 겹친다. 이 개수는 독립적인 성공 횟수가 아니다.

## 새 요청에서도 내부 판독이 같은 모델의 수식 근사보다 나았을까?

[사전 등록](https://github.com/JDeun/relational-tool-memory/commit/892f5c1d) · [예측 공개](https://github.com/JDeun/relational-tool-memory/commit/71fc647d) · [독립 시험 결과](../research/results/rtm-autoresearch-3086-increment.json)

새 요청 16,384건에서 내부 판독이 같은 모델의 근사보다 평균 오차가 작았던 조건은 32개 중 24개였다. Qwen 2B가 8개 중 8개로 가장 많았고 다섯 대조를 모두 이긴 조건은 6개였다. 이 모델이 전체 요청에서 근사보다 줄인 Brier 오차는 약 0.00000010~0.00000045였다. 160개 비교의 동시 95% 하한은 하나도 양수가 아니었다.

네 모델 모두 확인을 무시할 때보다 전체 평균 오차는 줄었다. 그러나 변화 시점을 옮기고 넷째 기회에 확인하면 검사 장치 고장 구간과 미경험 이력 구간에서 오차가 늘었다. 경보에 맞춰 확인했을 때는 이 두 구간에서도 평균 오차가 줄었다. 기존 경험을 확인하고 쓰는 시점과 모델 내부 계산의 추가 이득을 구별해야 한다.

## 다섯 번의 학습에서 내부 판독이 매번 앞섰을까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/ba41f91f) · [분할별 결과](../research/results/rtm-autoresearch-3092-variance.json)

R3086과 같은 요청에서 내부 판독이 자기 수식 근사를 앞선 조건은 평균 예측 기준 24/32였지만, 다섯 학습 결과에서 매번 앞선 조건은 13/32였다. Qwen 2B에서는 각각 8/8과 4/8이었다. 학습 결과에 따라 승패가 바뀐 조건이 17개였다. 다섯 오차의 평균을 비교해도 다섯 확률을 먼저 평균해 비교해도 승패는 같았다.

## 과거 경험을 잠시 보류하면 두 종류의 손해가 모두 사라질까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/80ebc23b) · [시점별 기여량](../research/results/rtm-autoresearch-3098-timing.json)

변화 시점을 옮기고 넷째 기회에 확인했을 때 두 손해가 생긴 시점은 달랐다. 원본과 일치한 기록의 반영을 다음 관측까지 보류하면 네 모델 모두 미경험 이력의 평균 손해가 사라졌다. 검사 장치 고장 중에는 손해의 약 85%가 다음 관측부터 발생해 이 방식으로 해결되지 않았다. R3086의 같은 자료를 다시 분석했으며, 다른 구간에서는 보류하면 이득이 줄기도 했다.

## 추가 관측을 몇 번 기다린 뒤에 정정된 기억을 다시 쓸까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/8766763b) · [정책별 결과](../research/results/rtm-autoresearch-3104-delay.json)

잘못 전달된 기록을 정정한 뒤 첫 관측에서 다시 쓰던 것을 둘째 관측까지 미루면, 변화 시점을 옮기고 넷째 기회에 확인한 경우 고장 구간의 평균 손해가 네 모델에서 약 33% 줄었다. 셋째까지 미루면 약 53% 줄었지만 두 정책 모두 다른 세 조건에서 전체 오차가 늘었다. 세 가지 보류 대상과 세 가지 재사용 시점을 조합한 아홉 정책 모두 기존 전체 성능과 보호 기준을 함께 충족하지 못했다.

## 관측 횟수에 따라 반영 비율을 자유롭게 정하면 될까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/f351f666) · [계수와 상하한](../research/results/rtm-autoresearch-3110-bounds.json)

R3086 자료에서 기존 예측과 확인 미반영 예측을 섞는 비율을 0부터 1까지 허용했다. 관측 횟수, 원본 일치 여부, 이후 예측의 움직임이 정정을 지지하는지까지 구분해도 네 모델과 MLP6 단독 모두 기존 전체 성능과 보호 기준을 함께 만족할 수 없었다. 정답을 보고 비율을 정해도 성립하는 한계다. 이 계산은 여기서 구분한 정보와 기존 두 예측의 조합에만 적용된다.

## 증거가 움직인 크기까지 구분하면 가능해질까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/1ceaa7da) · [계수와 예시](../research/results/rtm-autoresearch-3116-strength.json)

같은 시험에서 원본 확인의 영향과 이후 예측 변화의 크기를 구분하면, 정답을 아는 경우 네 모델 모두에서 전체와 보호 구간 24개를 동시에 개선할 수 있었다. MLP6 단독도 가능했다. 크기를 둘 다 구분한 표에는 실제 자료가 들어간 칸이 434개였다. 이처럼 세분화하면 특정 이력에 맞출 수 있으므로 다른 이력만 보고 비율을 학습하는 검증이 필요하다.

## 정답을 모를 때도 증거의 크기를 활용할 수 있을까?

[등록](https://github.com/JDeun/relational-tool-memory/commit/7b03b43b) · [학습 결과](../research/results/rtm-autoresearch-3121-table.json) · [적용 결과](../research/results/rtm-autoresearch-3124-table-score.json)

기존 다섯 시험의 요청 81,920건에서 배운 비율을 R3086의 16,384건에 적용했다. 두 크기를 함께 쓴 경우 Qwen 2B에서 변화 시점을 옮기고 넷째에 확인할 때의 고장 손해는 약 6.4% 줄었다. 다른 세 조건의 전체 오차가 커졌고 네 모델 모두 고장과 미경험 이력에서 손해가 남았다. 내부 판독이 자기 수식 근사를 앞선 조건 수도 24/32 그대로였다. 이번 변경은 채택하지 않았다.

## 가장 불리한 구간을 먼저 개선하도록 학습하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/52c57ba1) · [학습](../research/results/rtm-autoresearch-3129-robust.json) · [적용과 상하한](../research/results/rtm-autoresearch-3132-robust-score.json)

두 크기를 함께 쓰면 학습 자료에서 가장 불리한 기준의 이득은 0.00000979에서 0.00001646으로 늘었다. R3086에서 네 모델 모두 세 조건의 전체 오차가 늘고 보호 구간 두 곳에 손해가 남았다. 이 변경은 채택하지 않았다.

정답을 본 MLP6 단독의 사후 분석에서는 두 크기를 함께 쓰는 비율표 하나로 개발 자료와 R3086의 48개 기준을 동시에 개선할 수 있었다. 한쪽 크기만 쓰면 수학적으로 불가능했다. 다른 이력에서 얻은 비율표가 실제로 그런 성능을 낼 수 있다는 뜻은 아니다.

## 정정 직후에 읽은 관계를 후속 관측 뒤에도 계속 쓰면?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/5e901395) · [학습된 계수](../research/results/rtm-autoresearch-3137-retain.json) · [결과](../research/results/rtm-autoresearch-3140-retain-score.json)

R3086 자료에서 네 모델 모두 변화 시점을 옮긴 두 조건에서는 전체 오차가 줄었고, 통상 시점의 두 조건에서는 늘었다. 기준은 같은 MLP6 예측에서 출발해 후속 관측 뒤에 추가 조정을 하지 않는 경우다. 내부 판독이 자기 수식 근사보다 나았던 조건은 19/32, 계수를 고정하고 해당 판독만 제거한 경우보다 나았던 조건은 15/32였다. 판독을 유지하는 방법의 일관된 우위를 확인하지 못했다.

## 변화 시점이 달라질 때의 이득은 다른 시험에서도 반복됐을까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/22626e2d) · [시험별 재학습과 결과](../research/results/rtm-autoresearch-3146-retain-folds.json)

이전 다섯 시험에서 한 시험씩 제외하고 다시 학습했다. R3140에서 나타난 통상 두 조건의 손해와 시점 이동 두 조건의 이득이 함께 반복된 경우는 모델과 시험 20개 조합 중 한 번이었다. 다섯 시험을 합치면 네 모델 모두 네 조건의 전체 오차가 커졌다. 같은 모델의 수식 근사와 관계 판독을 제거한 대조를 함께 앞선 조건은 10/32였다. 이 조정은 채택하지 않았다.

## 정정된 기억을 더 믿는 방향도 허용하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/8ca1b22d) · [다섯 시험 재학습](../research/results/rtm-autoresearch-3151-signed.json) · [R3086 적용](../research/results/rtm-autoresearch-3154-signed-score.json)

정정의 영향을 늘리거나 줄이는 방식은 기존 다섯 시험에서 약화만 허용했던 R3146보다 16개 전체 비교 모두 나았다. 하지만 조정을 추가하기 전보다 나은 경우는 한 건도 없었다. R3086에서도 네 모델 전부 통상 두 조건에서 손해를 봤다. 두 자료에서 모두 변화 시점을 옮기고 넷째 기회에 확인한 고장 구간은 같은 계수에서 추가 관계 신호를 지웠을 때 오차가 더 작았다. 양방향 변경은 채택하지 않았다.

## 학습할 때마다 정정 방향이 달라지는 경우에만 보류하면?

[등록](https://github.com/JDeun/relational-tool-memory/commit/d4a7a874) · [결과와 학습 계수](../research/results/rtm-autoresearch-3162-agree.json)

학습 결과들이 모두 같은 방향을 가리킬 때만 추가 조정을 적용했다. 단순 평균보다 전체 오차가 작은 경우는 다섯 시험 합계에서 13/16, R3086에서 10/16이었다. 추가 조정을 하지 않은 시작점보다 나은 경우는 각각 1/16과 7/16이었다. 변화 시점을 옮기고 넷째 기회에 확인한 고장 구간은 두 평가의 여덟 비교 모두 추가 관계 신호를 끈 쪽이 우세했다. 채택하지 않았다.

## 다른 원본을 한 번 더 확인하면 첫 확인의 손해가 줄어들까?

[분석 등록](https://github.com/JDeun/relational-tool-memory/commit/ce36719e) · [확인 후보별 예측](../research/results/rtm-autoresearch-3167-second.npz) · [비교](../research/results/rtm-autoresearch-3170-second-score.json)

R3086 자료에서 여섯째 검사 때 예측의 불확실성을 가장 줄일 것으로 기대되는 다른 기록을 골랐다. 첫 원본만 쓸 때보다 네 조건 모두 전체 평균 오차가 줄었다. 네 차이의 개별 95% 구간은 모두 0을 포함했다. 변화 시점을 옮기고 넷째 기회에 처음 확인한 경우 고장 구간의 평균 손해가 사라졌지만 규칙 복귀 구간은 손해로 바뀌었다. 같은 예산에서 가장 최근 기록을 고르는 방법도 경쟁력이 있었다. 이전 응답을 재생한 직접 계산이며 RTM 고유의 이득으로 세지 않는다.

## 두 번째 확인은 언제 도움이 됐나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/1b909647) · [시험별 결과](../research/results/rtm-autoresearch-3178-second-replication.json) · [별도 이력](../research/results/rtm-autoresearch-3170-second-score.json)

기존 다섯 시험에서 두 번째 확인으로 현재 예측의 분산을 가장 많이 줄일 기록을 골랐다. 한 번만 확인할 때보다 다섯 시험 각각의 네 조건에서 평균 오차가 작았다. 같은 이력을 공유하는 16개 비교를 함께 보정하면 통상 환경 두 조건에서만 한 번 대비 이득이 뚜렷했다. 두 번 확인할 때 가장 최근 기록을 고르는 방법은 네 조건 모두에서 평균 오차가 더 작았다. 두 선택법의 차이는 불확실하다. 확인이 추가로 주는 정보와 내부 기억의 성능을 구분해야 한다.

## 첫 확인용 RTM으로 두 번째 기록까지 잘 고를 수 있나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/aa769ab5) · [결과](../research/results/rtm-autoresearch-3186-second-transfer.json) · [계산 시간](../research/results/rtm-autoresearch-3182-second-rank.json)

첫 확인 대상을 고르도록 학습한 Qwen 0.8B 내부 판독을 두 번째 확인에 적용했다. 오류 확률만 쓸 때와 30~39%의 선택이 달랐다. 다섯 시험을 묶은 네 조건과 별도 R3086의 네 조건에서 최근 기록을 확인할 때의 평균 오차가 모두 더 작았다. 32개 비교에서 내부 판독 우위를 확인한 경우는 없었다. 기존 이력을 재사용한 이 결과로 첫 확인 방식이나 RTM 전체의 실패를 판정할 수 없다.

## 두 번째 확인의 이득을 직접 학습하면 선택이 나아지나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/77ae4f8b) · [전체 결과](../research/results/rtm-autoresearch-3194-second-refit.json) · [계산 시간](../research/results/rtm-autoresearch-3191-second-fit.json)

첫 답을 이미 알고 있을 때 다른 원본을 확인하면 이후 오차가 얼마나 줄어드는지 학습했다. 다섯 시험에서 이전 내부 판독보다 좋아진 두 조건이 별도 R3086에서는 나빠졌다. 양쪽 모두 최근 기록 확인을 이긴 조건은 없었다. 36개 비교에서 내부 경로의 이득을 입증하지 못했다. 이 방식은 채택하지 않는다.

## 추가 확인 한 번을 어느 쪽에 써야 하나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/66953036) · [결과](../research/results/rtm-autoresearch-3202-second-allocation.json)

두 이력에서 한쪽의 최근 기록만 더 확인했다. 분산 감소에 R3191의 내부 점수를 더하면 두 자료의 네 조건씩 총 여덟 곳에서 무작위 배정보다 평균 오차가 작았다. 오류 확률이 더 높은 쪽을 고르는 규칙이 여덟 곳 중 여섯 곳에서 내부 방식보다 앞섰다. 다섯 시험의 32개 동시 하한은 모두 0 이하였다. 이득은 두 이력 모두에서 한 번 확인한 경우를 기준으로 한다.

## 오류 확률에 내부 점수를 더하면 배정이 더 정확해지나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/e9c6ebcd) · [결과](../research/results/rtm-autoresearch-3210-second-competition.json)

오류 확률을 기준으로 삼고 두 이력의 우선순위를 보정하도록 훈련했다. 다섯 시험의 36개 비교 중 35개에서 평균 이득이 양수였다. 동시 95% 하한이 양수인 경우는 없었다. 별도 자료의 네 조건에서는 직접 학습이 모두 내부 방식보다 앞섰다. 내부 보정이 오류 확률 기준을 바꾼 비율은 0.05~0.31%에 그쳤다.

## 누구와 짝을 이루는지에 따라 우위가 달라지나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/7c58fabb) · [결과](../research/results/rtm-autoresearch-3218-second-exhaustive.json)

각 이력을 같은 묶음의 다른 31개와 모두 짝지었다. 오류 확률 기준에서 내부 보정이 바꾼 배정은 0.23~0.29%였다. 다섯 시험에서 36개 중 34개 비교의 평균은 내부가 앞섰지만 근사 동시 하한이 양수인 것은 통상 경보의 무작위 대조 하나였다. 별도 자료에서는 직접 학습과 MLP가 각각 네 곳 모두 앞섰다. 새로운 이력을 확보한 시험은 아니다.

## 두 이력의 우선순위가 비슷할 때만 모델을 실행해도 되나?

[등록](https://github.com/JDeun/relational-tool-memory/commit/cbb906a7) · [전체 결과](../research/results/rtm-autoresearch-3226-second-bounded.json) · [실측](../research/results/rtm-autoresearch-3222-second-skip.json)

새 보정의 크기를 0.08 이하로 제한했다. 기본 점수 차이가 이 한도를 넘는 경우에는 내부 판독 없이 같은 결과를 보장한다. 실제 Qwen 0.8B로 재생한 1,536쌍 중 98쌍만 판독해도 배정이 같았다. 판독 시간 중앙값은 1.379초에서 0.110초로 줄었으나 같은 절차의 직접 학습은 0.000083초였다. 예측 성능에서 강한 대조를 일관되게 앞서지 못했다.

## 새 이력을 예측하기 전에 확인한 항목

[등록](https://github.com/JDeun/relational-tool-memory/commit/32080974) · [관측 수집](../research/evaluations/rtm_carry_online_current_second_domains.py) · [예측](../research/evaluations/rtm_carry_online_current_second_prospective.py) · [채점 코드](../research/evaluations/rtm_carry_online_current_second_trial.py)

이전 이력으로 새 예측 코드를 시험했다. Qwen 0.8B의 경보 시점, 첫 확인 기록, 조건부 예측과 모든 쌍의 배정을 재현했다. 새 이력의 예측과 정답은 분리한다. 정답을 요청하려면 먼저 관측과 후보 예측, 비교 규칙과 코드를 연구 브랜치에 고정한다.

## 정답을 요청하기 전에 무엇을 고정했나?

[주 시험 등록](https://github.com/JDeun/relational-tool-memory/commit/32080974) · [백본 전이 등록](https://github.com/JDeun/relational-tool-memory/commit/9fa666c3) · [주 시험 고정 내역](../research/results/rtm-autoresearch-3244-second-commitment.json) · [별도 검산 코드](../research/evaluations/rtm_carry_online_budget_audit.py)

이전 요청 454,912개와 식별자가 겹치지 않는 로컬 시험 요청 16,384개를 수집했다. 새 이력 256개로 두 번째 확인 대상을 고르는 방법을 비교한다. 보정한 선택을 쓰려면 약 4.0~4.7%의 경우에 내부 판독이 필요했다. 이 값은 판독 비율이고 예측 정확도는 정답과 대조해야 알 수 있다.

## 네 백본에 같은 확인 판단을 맡겼을 때의 검산

[비교 등록](https://github.com/JDeun/relational-tool-memory/commit/9fa666c3) · [판독 고정 내역](../research/results/rtm-autoresearch-3251-budget-lock.json) · [척도 점검](../research/results/rtm-autoresearch-3252-budget-precision.json)

공통 Qwen 0.8B가 처음 확인할 기록을 정하고 두 번째 확인을 맡는 내부 경로만 바꿨다. Qwen 2B, OLMo 2 1B, Gemma 4 E2B에서 관계 경로를 끄면 보정이 0이었다. 세 모델의 기존 척도와 선형 근사를 다시 대입해도 각 모델의 642,816개 쌍·일정·경로 조합에서 배정이 같았다. 이 검산은 채점 전 절차다.

## 새 이력에서 어떤 기록을 한 번 더 확인하는 게 좋았을까

[주 결과 R3246](../research/results/rtm-autoresearch-3246-second-trial.json) · [네 모델 R3254](../research/results/rtm-autoresearch-3254-budget-comparison.json) · [예측을 고정한 커밋](https://github.com/JDeun/relational-tool-memory/commit/45eb64b6)

두 이력 중 한쪽 기록만 한 번 더 확인할 수 있게 했다. 첫 확인까지는 모두 같은 Qwen 0.8B를 사용했다. 새 요청 16,384건에서 두 번째 확인을 Qwen 0.8B의 내부 기억으로 배정하면 네 조건 모두 무작위 배정보다 평균 오차가 작았다. 확인으로 줄어들 분산을 직접 계산해 배정하면 네 조건 모두 내부 기억을 사용한 네 모델 각각보다 평균 오차가 더 작았다.

| 두 번째 확인에 쓴 모델 | 관계를 끈 경우보다 앞선 조건 | 직접 학습보다 앞선 조건 | 같은 모델의 선형 근사보다 앞선 조건 | 한 번 확인보다 손해가 없는 구간 |
|---|---:|---:|---:|---:|
| Qwen 0.8B | 2/4 | 0/4 | 0/4 | 16/20 |
| Qwen 2B | 2/4 | 0/4 | 0/4 | 16/20 |
| OLMo 2 1B | 0/4 | 0/4 | 2/4 | 16/20 |
| Gemma 4 E2B | 4/4 | 2/4 | 2/4 | 16/20 |

표는 평균의 방향이다. 동시 95% 하한이 양수인 비교는 주 시험 36개와 전이 시험 80개에서 각각 0개였다. 네 모델의 공통 손해는 규칙 복귀와 고장 종료 뒤에 나타났다. 분산 감소로 배정해도 세 구간에서 손해가 났다. 배정과 답을 반영하는 비율을 분리해 조사한다. 두 시험은 같은 요청을 썼고, 기존 네 도구 계열의 통제 시험이다.

## 확인한 내용을 나중에도 같은 비중으로 믿어야 할까

[탐색 R3262](../research/results/rtm-autoresearch-3262-reliance.json)는 R3246에서 이미 채점한 자료를 사용했다. 전달된 기록에 오류가 없었다면 다음 관측부터는 두 번째 확인의 추가 영향을 없애고, 오류를 바로잡았다면 다음 관측부터는 추가 영향의 75%를 유지하는 조합이 네 배정 방식 모두에서 가장 불리한 조건을 가장 많이 개선했다. 그 전에는 두 경우 모두 전부 반영했다. 원본 기록과 첫 확인은 그대로 보존했다.

Qwen 0.8B 내부 배정에서 보호한 구간은 16/20에서 20/20으로 늘었다. 분산 감소를 직접 계산한 배정도 같은 조절로 20/20을 지켰고 전체 평균은 네 조건 모두 더 좋았다. 같은 자료에서 625개 조합을 비교해 선택한 결과라 다른 이력에서 재현되는지 확인해야 한다.

## 같은 신뢰 비율을 과거 여섯 시험에 적용하면

[후향 검증 R3268](../research/results/rtm-autoresearch-3268-history.json)에서 위 비율을 그대로 적용하자 Qwen 0.8B 내부 배정에서 전부 반영하는 것보다 오차가 작은 조건이 24개 중 8개였다. 한 번만 확인했을 때보다 손해를 본 구간은 120개 중 30개에서 37개로 늘었다. 항상 20%만 반영하면 손해 구간이 19개로 줄었지만 전부 반영할 때의 평균 이득 중 약 34%만 남았다.

어떤 기록을 재확인할지와 그 답을 얼마나 믿을지는 따로 판단해야 한다. 이 여섯 시험에서 고정 비율을 적용한 내부 배정은 분산 감소 배정을 24개 중 13개 조건에서 앞섰다. 시험별로는 4개 조건을 모두 앞선 경우와 모두 뒤진 경우가 있었다. 고정 비율은 채택하지 않았다.

## 새 증거와 이전 정정의 방향을 비교하면

[일곱 시험 교차 검증 R3276](../research/results/rtm-autoresearch-3276-direction.json)에서 두 번째 확인 결과를 받은 뒤 예측이 정정과 반대 방향으로 움직였는지 구분했다. 한 시험을 빼고 반영 비율을 학습한 뒤 그 시험에서만 평가했다. Qwen 0.8B 내부 배정에서 방향까지 구분한 방식은 구분하지 않은 방식보다 28개 조건 중 6개에서만 오차가 작았다. 전부 반영보다 개선된 조건도 4개뿐이었다. 140개 보호 구간 중 손해가 난 구간은 전부 반영 34개, 방향 구분 35개, 공통 20% 반영 19개였다.

이력 1,792개 중 1,050개에서 다음 관측이 확인 응답보다 먼저 또는 동시에 도착했다. 답을 받은 직후의 예측을 기준으로 삼으면 이미 들어온 증거의 방향이 묻힌다. 시간 순서가 실패의 원인인지는 별도로 검증한다.

## 확인을 기다리는 동안 들어온 증거도 반영하면

[요청 당시 예상 효과와 현재 효과를 비교한 R3284](../research/results/rtm-autoresearch-3284-request.json)에서 Qwen 0.8B 내부 배정은 답 도착 이후의 방향만 구분한 경우보다 28개 중 17개 조건에서 나았다. 하지만 개선 폭보다 손해 폭이 컸다. 다음 관측이 답보다 늦지 않았던 이력에서는 평균 오차가 줄었고, 더 늦었던 이력에서는 늘었다. 전체 평균 이득은 38.370에서 37.918로 줄었다. 단위는 첫 확인 대비 Brier 감소량의 10⁶배다. 손해 구간도 35개에서 37개로 늘어 채택하지 않았다.

## 확인한 내용을 얼마나 반영할지 Qwen이 직접 학습하면

[두 번째 답이 도착할 때 신뢰도를 한 번 정한 실험 R3296](../research/results/rtm-autoresearch-3296-trust-score.json)에서 어느 쪽을 확인할지는 모든 방식이 똑같이 정했다. Qwen 내부 RTM은 전달된 기록이 맞았을 때 추가 예측 변화의 98.23%, 틀렸을 때 99.33%를 평균적으로 유지했다. 정정 여부에 따른 조절 폭이 작았다.

관계 쓰기를 끄면 반영 비율이 80%로 고정된다. 이 대조보다는 8개 조건 중 6개에서 평균 오차가 작았지만, 전부 반영과 작은 신경망에 대해서는 각각 2개 조건만 앞섰다. 첫 확인만 했을 때보다 손해가 난 구간은 관계 쓰기를 끄면 7개, 켜면 10개였다. 내부 판독의 고유 이득은 아직 확인되지 않았다. 다섯 시험으로 학습하고 나머지 두 시험에서 채점했으며, 모두 과거에 분석한 개발 자료다.

## 기록별로 신뢰도를 달리한 효과가 남았을까

[평균 비율을 맞춘 R3304](../research/results/rtm-autoresearch-3304-individual.json)에서 Qwen 내부 판독은 각 조건의 평균 비율을 일괄 적용하는 경우보다 8개 중 6개 조건에서 오차가 작았다. 하지만 나머지 두 조건의 손해가 더 커서 전체 평균은 나빠졌다. 전부 반영을 기준으로 시점을 나누면 일곱째 관측 전에는 이득이 있었고 이후에는 손해가 더 컸다. 일곱째 관측이 답보다 앞선 이력도 포함하므로 처음 정한 비율을 오래 유지한 탓이라고 단정할 수 없다.

작은 신경망만 평균 비율과 집단별 비율 대조를 모두 통과했다. 평균 이득 차이가 작고 앞선 실험에서 전부 반영보다 전체 평균이 낮았다. 이 결과만으로 작은 신경망을 채택하지 않았다.

## 다음 관측이 오면 신뢰도를 다시 계산하는 게 나았을까

[Qwen 0.8B 재판독 실험 R3312](../research/results/rtm-autoresearch-3312-refresh.json)에서는 답을 받은 뒤 다음 관측이 새로 들어온 203개 이력에서만 같은 가중치로 반영 비율을 갱신했다. 309개 이력은 그대로였다. 추가 도구 호출은 없었다. 처음 정한 비율을 유지할 때보다 8개 조건 중 6개에서 평균 오차가 줄었다.

| 재판독 대조 | 내부 판독이 우세한 조건 | 첫 확인 대비 평균 Brier 감소량 × 10⁶ |
|---|---:|---:|
| 내부 Qwen | — | 41.751 |
| 직접 학습 | 6/8 | 41.691 |
| 별도 쌍선형 | 6/8 | 41.678 |
| 작은 신경망 | 8/8 | 41.545 |
| 내부 선형 근사 | 6/8 | 41.414 |
| 관계 쓰기 제거 | 8/8 | 38.413 |
| 처음부터 전부 반영 | 4/8 | 41.586 |

내부 방식이 직접 학습보다 평균적으로 줄인 Brier는 약 0.000000059다. 전부 반영에 대한 우세 조건 수가 기준에 미달했다. 40개 보호 구간 중 손해가 난 곳도 내부 방식 10개, 관계 쓰기 제거 7개, 공통 20% 반영 4개였다. 두 개발 시험의 평균만으로 우위를 확정할 수 없다.

## 학습 순서를 바꿔도 재판독의 이득이 남았을까

[다섯 순서를 새로 고정한 R3324](../research/results/rtm-autoresearch-3324-orders.json)에서 Qwen 내부 재판독은 같은 가중치로 첫 비율을 유지한 경우보다 다섯 순서 모두 평균 오차가 작았다. 그러나 직접 학습보다 평균적으로 우세한 순서는 2개, 작은 신경망과 선형 근사보다 우세한 순서는 각각 3개였다. 다섯 순서를 조건별로 평균하면 내부 방식은 직접 학습을 8개 중 한 조건에서도 앞서지 못했고 작은 신경망보다 2개에서만 앞섰다.

[R3312의 우세](#다음-관측이-오면-신뢰도를-다시-계산하는-게-나았을까)는 훈련 순서에 민감했다. 두 시험의 기존 평가 이력으로 반복한 결과다. 이 비교에서 재판독 자체는 추적할 가치가 있지만, 비용이 높은 모델 내부 경로를 우선할 근거는 부족하다.

## 재판독할 때까지의 결과만 첫 판단에 반영해 학습하면

[사용 기간을 나눈 R3336](../research/results/rtm-autoresearch-3336-interval-score.json)에서는 첫 판단을 유지하는 동안의 결과로 첫 반영 비율을 학습했다. 새 관측이 들어와 다시 판단하면 그 뒤의 결과는 두 번째 판단에 반영했다. 기존 학습과 순서를 맞춰 비교한 결과 8개 중 4개 조건에서만 개선됐다. 첫 확인 대비 평균 Brier 감소량은 10⁶배 단위로 41.751에서 41.607로 줄었다. 손해 구간은 40개 중 10개로 같았다. 이 변경은 채택하지 않았다.

## 네 집단별로 신뢰도를 낮추면 전체 이득과 보호를 함께 얻을까

[두 시험의 탐색 R3344](../research/results/rtm-autoresearch-3344-frontier.json)는 가장 좋은 대조의 평균 이득과 가장 적은 손해 구간 수를 동시에 달성할 수 있는지 살폈다. 첫 확인 대비 평균 Brier 감소량이 10⁶배 단위로 41.691 이상이고 40개 중 손해가 난 구간이 4개 이하여야 한다. 이는 두 대조에서 각각 가져온 조건이다.

R3312의 내부 반영률을 모두 같은 배율로 줄이면 보호 조건에서 최선의 이득은 16.910이었다. 기록 정정 여부와 다음 관측 전후로 나눠 194,481개 배율 조합을 비교하면 38.929였다. 직접 전부 반영의 비율을 같은 방식으로 나누면 38.834였다. 세 방식 모두 격자에서 두 요구를 함께 만족하지 못했다. 평가 정답을 이용한 진단이어서 실제로 사용할 배율을 결정하는 실험은 아니다.

## 네 집단의 비율을 더 세밀하게 고르면 달라질까

[연속 범위 검증 R3352](../research/results/rtm-autoresearch-3352-certificate.json)에서 앞선 격자 사이의 값까지 검사했다. R3312와 R3336의 두 내부 후보, 전부 반영 대조에서 네 집단별로 기존 신뢰도를 0~100% 사이로 줄이는 방법은 두 요구를 함께 만족할 수 없었다. 가장 강한 직접 학습만큼 평균 오차를 낮추면서 20% 반영만큼 손해 구간 수를 줄이는 것이 두 요구다.

이 결과는 저장한 두 시험의 계수와 정해진 네 집단에 한정된다. 기록마다 다른 단서를 추가하거나 새로운 가중치를 학습할 가능성은 열려 있다. [분할 근거와 검산](experience-trust-followup.md#r3352-네-배율의-연속-범위-검증-결과)

## 복귀 가능성까지 반영하면 두 기준을 만족할 수 있을까

[복귀 가능성으로 나눈 여덟 집단 R3360](../research/results/rtm-autoresearch-3360-return.json)에서는 확인 요청 당시 추정한 복귀 확률이 진행 중인 변경과 고장 확률의 합보다 높은지도 구분했다. R3312 내부 후보에서 보호 조건을 지키는 격자 최선의 이득은 38.929에서 39.341로 늘었지만 목표 41.691에 미달했다. 두 격자의 간격이 달라 연속 최댓값의 차이로 볼 수 없다.

모든 연속 배율을 검사해도 세 후보 모두 두 기준을 동시에 만족할 수 없었다. 기존 비율을 집단별로 약화하는 방법의 한계다. 다음 검증은 변경·고장·복귀 추정치를 판독 입력으로 제공하고 모델의 쓰기 가중치부터 다시 학습한다.

## 원인 추정치를 내부 기억에 직접 쓰면

[변경·고장·복귀 확률을 함께 쓴 R3372](../research/results/rtm-autoresearch-3372-cause-score.json)에서 Qwen 내부 재판독은 기존 입력보다 다섯 학습 순서 중 네 번 개선됐다. 순서를 평균한 평가 조건으로는 8개 중 3개만 나아졌다. 첫 확인 대비 평균 Brier 감소량의 10⁶배는 내부 방식에서 41.150에서 41.209로, 같은 정보를 받은 직접 학습에서 41.648에서 41.816으로 바뀌었다.

원인 추정치를 추가한 뒤에도 내부 재판독은 첫 반영 비율을 계속 유지할 때보다 다섯 순서 모두에서 평균 오차가 작았다. 그러나 직접 학습보다 앞선 조건은 8개 중 2개였다. 앞선 두 입력 구성 모두에서 재판독의 효과와 내부 구조 자체의 이득을 구분해야 한다.

## 다섯 판독을 평균하면 순서에 따른 차이가 사라질까

[다섯 반영 비율을 먼저 평균한 R3380](../research/results/rtm-autoresearch-3380-ensemble.json)에서는 학습 순서에 따른 예측 변동만큼 평균 제곱 오차가 줄었다. 그러나 원인 확률을 사용한 경우에도 내부 방식의 첫 확인 대비 Brier 감소량은 10⁶배 단위로 41.260, 직접 학습은 41.821이었다. 내부 방식의 손해 구간은 9개로 그대로였다. 다섯 번 판독하는 비용을 들여도 이 차이가 해소되지 않았다.

## 예측을 악화시킨 변경에 벌점을 더 주면

[추가 손해를 두 배로 계산한 R3392](../research/results/rtm-autoresearch-3392-downside-score.json)에서 평균 오차와 손해 구간 수가 모두 나빠졌다. 두 번째 확인을 한 뒤 내부 RTM이 반영한 비율은 [별도 진단](../research/results/rtm-autoresearch-3392-rates.json)에서 평균 91.05%에서 0.84%로 떨어졌다. 확인이 필요한 경우까지 대부분 무시했다. 40개 중 손해를 본 구간은 9개에서 16개로 늘었다. 직접 학습과 작은 신경망의 반영률도 1% 미만이었다. 개별 요청에 손해가 나면 벌점을 두 배로 주는 방식은 채택하지 않았다.

## 재판독 효과를 이력 단위로 다시 검증하면

[세 학습 구성의 동시 비교 R3400](../research/results/rtm-autoresearch-3400-joint.json)에서 추가 벌점을 사용하지 않은 두 구성은 첫 신뢰도를 계속 유지한 경우보다 각각 8개 중 6개 조건에서 평균 오차가 줄었다. 같은 모델에서 관계 쓰기를 끈 경우와 비교하면 각각 8개 모두 개선됐다. 반면 같은 입력으로 직접 학습한 방식보다 앞선 조건은 각각 0개와 2개였다.

어떤 대조에도 통계적 우위를 확인하지 못했다. 세 구성의 144개 차이 중 단측 동시 95% 하한이 양수인 차이는 0개였다. 이는 효과가 0이라는 증명이 아니다. 같은 이력에서 여러 일정과 대조를 반복한 자료이므로 이력 단위로 불확실성을 계산했다.

## 손해에 벌점을 더 주면 정확한 새 정보도 무시할까

새 증거로 예측이 50%에서 60%로 바뀌고 실제 확률도 60%라고 가정하자. 평균 제곱 오차를 최소화하려면 60%를 써야 한다. 하지만 결과가 빗나간 요청에서 늘어난 오차를 두 배로 세면 50%를 고수하는 쪽이 최적이다.

[수식과 두 시험의 예측값으로 검산한 R3408](../research/results/rtm-autoresearch-3408-veto.json)에서 두 번째 예측이 실제 확률이라고 가정하면, 답 도착 후 예측이 바뀐 요청의 가중 비중 98.84%에서 아예 반영하지 않는 것이 벌점 기준의 최적해였다. 이 요청들은 추가 정보로 얻을 수 있는 기대 오차 감소량의 30.88%를 차지했다. 실제 확률을 알아낸 결과가 아니다. 벌점 자체가 작은 교정을 거부하도록 유도할 수 있다는 뜻이다.

## 처음 판단을 맞추고 마지막 선택만 비교하면

새 증거가 도착한 뒤 내부 RTM의 오차가 더 많이 줄어도, 처음부터 더 많이 틀렸다면 마지막 선택이 더 정확하다는 뜻은 아니다. [방식별 재판독 효과 R3428](../research/results/rtm-autoresearch-3428-increment.json)과 [마지막 선택만 바꾼 R3436](../research/results/rtm-autoresearch-3436-exchange.json)에서 이를 분리했다. 아래 수치는 8개 조건의 평균 Brier 감소량을 10⁶배 한 값이다. 양수가 개선이다.

| 학습 구성 | 내부 재판독 효과 | 직접 학습의 재판독 효과 | 직접 학습에서 마지막 판독만 내부로 교체 |
|---|---:|---:|---:|
| 기존 입력 | +0.403 | +0.841 | −0.218 |
| 원인 확률 | +1.200 | +1.059 | −0.207 |
| 요청별 손해 벌점 | −0.147 | −0.077 | −0.011 |
| 이력별 손해 벌점 | −0.094 | −0.665 | +0.744 |

원인 확률을 쓰면 내부 방식이 더 많이 만회했다. 그래도 마지막 선택의 평균 오차는 직접 학습이 더 작았다. 방식별 효과와 차이 252개, 마지막 판독을 교체한 효과 108개에서 각각 동시 95% 하한이 0보다 높은 비교는 없었다.

[이력별 손해에 벌점을 준 R3420](../research/results/rtm-autoresearch-3420-netloss-score.json)에서는 내부 방식의 첫 반영률이 요청별 벌점의 0.84%에서 50.94%로 회복됐다. 같은 벌점을 준 직접 학습을 8개 조건 모두에서 앞섰으나, 벌점 없는 기존 내부 방식과 작은 신경망 대조에는 8개 조건 모두에서 뒤졌다. 이 변경은 채택하지 않았다.

## 새 이력에서 추가 확인을 얼마나 믿어야 했을까

[새 요청 16,384건의 독립 시험 R3456](../research/results/rtm-autoresearch-3456-trust-trial.json)은 **미통과**였다. 내부 RTM은 학습한 직접 계산을 네 조건에서 모두 앞섰지만 관계 쓰기를 끈 동일 모델과 20% 고정 반영에는 모두 뒤졌다. 한 번 확인한 상태에서 추가 확인 결과를 얼마나 반영할지 비교했다. 아래 값은 한 번만 확인한 예측 대비 Brier 감소량의 10⁶배로, 양수가 개선이다.

| 환경과 첫 확인 시점 | 내부 RTM | 직접 학습 | 관계 쓰기 제거 | 20% 반영 |
|---|---:|---:|---:|---:|
| 통상·경보 | −23.501 | −27.878 | −15.548 | +1.369 |
| 통상·넷째 | +2.051 | −0.016 | +5.530 | +5.598 |
| 이동·경보 | −7.873 | −9.978 | −4.920 | +1.406 |
| 이동·넷째 | −8.358 | −10.488 | −5.352 | +1.281 |
| 평균 | −9.420 | −12.090 | −5.072 | +2.414 |

36개 동시 하한이 모두 0 이하였다. 보호 구간 20개 중 9개에서 내부 방식이 한 번만 확인했을 때보다 나빠졌다. 20% 반영도 8개 구간에서 손해를 봤다. [처음 판단을 맞춘 R3464](../research/results/rtm-autoresearch-3464-matched.json)에서 마지막 판독만 내부로 바꿀 때 평균 이득은 +1.142였지만 하한은 −1.248이었다. 내부 방식이 첫 비율을 그대로 유지했을 때보다 재판독해서 얻은 이득은 −0.307이었다. 개발 시험의 평균 개선이 반복되지 않았다.

## 내부 RTM이 직접 학습보다 앞선 이유는 무엇이었을까

[세 가지 원인 확률만 훈련 평균으로 교체한 R3472](../research/results/rtm-autoresearch-3472-centroid-score.json)에서 이력에 맞는 원인 확률을 넣은 내부 방식은 기존 두 시험에서 소폭 좋아졌지만 새 시험 R3456에서는 나빠졌다. 12개 조건 중 8개가 개선돼 사전에 정한 9개에 미달했다.

[반영률의 기여를 나눈 R3480](../research/results/rtm-autoresearch-3480-reliance-split.json)에서 새 시험의 내부 RTM과 직접 학습 사이의 이득 차이 +2.670은 평균 반영률 차이 +2.787과 이력별 추가 조절 차이 −0.117로 나뉘었다. 단위는 Brier 감소량의 10⁶배다. 새 정보가 예측을 크게 바꾼 요청에 더 큰 가중을 두면 내부는 평균 92.23%, 직접 학습은 99.09%를 반영했다. 새 시험에서 덜 반영한 것이 유리했다.

[이력 256개를 하나씩 제외해 본 R3488](../research/results/rtm-autoresearch-3488-deletion.json)에서 한 이력을 제외하면 20% 고정 반영과 전부 반영의 순위가 뒤집혔다. 정답을 보고 고른 공통 최적 비율은 전체 29.67%, 한 이력을 제외한 경우 18.00~69.16%였다. 한 비율을 모든 환경에 쓸 근거는 부족하다. 주 시험에서는 모든 이력을 유지했다.

## 한 이력이 두 고정 비율의 순위를 바꾼 이유

[영향이 가장 컸던 이력의 계산 R3496](../research/results/rtm-autoresearch-3496-impact.json)에서 확인 응답은 검사 장치가 고장 난 동안 도착했다. 이 이력에서 추가 확인을 20%만 반영하는 것이 전부 반영하는 것보다 고장 중에는 유리했고, 고장이 끝난 뒤에는 불리했다. 최초 기록이 원본과 일치한 경로와 정정된 경로에서 방향이 같았다.

두 일정 평균에서 한 이력을 제외할 때 변하는 차이는 +18.530이었다. 이 가운데 +18.418은 이력 자체에서 발생했다. 단위는 Brier 감소량의 10⁶배다. 정답으로 고른 한 사례여서 고장 중에는 항상 덜 믿어야 한다고 결론낼 수 없다.

## 고장 확률에 비례해서 덜 믿으면 나아질까

[여섯째 관측 시점의 고장 추정치로 반영률을 낮춘 R3504](../research/results/rtm-autoresearch-3504-attenuation.json)는 R3456의 네 조건에서 모두 평균 오차를 낮췄다. 하지만 앞선 두 시험의 여덟 조건에서는 모두 오차가 커졌다. R3456에서도 이력 77을 가상으로 제외하면 기존 내부 방식보다 오차가 컸다. 이 규칙은 채택하지 않았다.

## 고장 확률을 최신 관측으로 갱신하면 회복할까

[배율의 갱신 시점을 바꾼 R3512](../research/results/rtm-autoresearch-3512-alignment.json)에서 매 요청에 고장 확률을 새로 적용하자 R3456의 평균 이득이 −9.420에서 +0.272로 바뀌었다. 단위는 한 번 확인한 경우 대비 Brier 감소량의 10⁶배다. R3086과 R3246은 기존 내부 RTM보다 나빠졌고, R3456에서 이력 77을 제외해도 기존 내부보다 낮았다. 배율 갱신은 외부 계산이며 이 변경은 채택하지 않았다.

## 답이 올 때 원인 추정치를 기억에 다시 쓰면 어떨까

[Qwen3.5-0.8B의 R3524](../research/results/rtm-autoresearch-3524-rewrite-score.json)에서 도구 변경·검사 고장·복귀 확률만 최신 값으로 바꿨다. 요청 때의 값을 유지하는 방법보다 나아진 조건은 세 시험에서 각각 4/4, 2/4, 0/4였다. 같은 관측으로 직접 학습한 방법보다 앞선 시험은 하나였고, 그 시험에서는 추가 확인 결과를 일괄 80% 반영하는 쪽이 더 나았다. 이 갱신은 채택하지 않았다. 세 시험을 다시 사용했으므로 새 독립 증거로 세지 않는다.

## 정정된 정보로 무엇을 바꿔야 할까

[원인 판단과 원인별 예측을 분리한 R3552](../research/results/rtm-autoresearch-3552-factor-score.json)에서 원인의 확률을 유지하고 원인별 예측만 바꿨다. R3456에서는 전부 바꾸는 것보다 네 조건 모두에서 나았고, 이전 두 시험의 여덟 조건에서는 모두 나빴다. [R3560](../research/results/rtm-autoresearch-3560-selective.json)에서 기존 내부 신뢰도를 원인 확률에만 적용하면 기존 내부보다 4/12, 원인별 예측에만 적용하면 5/12에서 개선됐다. 두 방법 모두 채택하지 않았다. 관측 필터를 분해하는 계산은 모델 밖에서 수행했다.

## 두 변화가 충돌할 때 원인 판단을 유지하면 어떨까

[R3568](../research/results/rtm-autoresearch-3568-conflict.json)에서 원인별 결론을 바꾼 방향과 원인 확률을 추가로 갱신하는 방향이 반대일 때 원인 확률만 유지했다. 내부 RTM의 평균 오차가 이전 전체 조절보다 세 시험 모두 줄었고 12개 조건 중 8개에서 나아졌다. 같은 규칙을 적용한 직접 학습에는 세 시험 중 두 곳에서 졌다. 충돌 여부로만 두 배율을 정하는 일곱 판독은 정답을 보고 조정해도 세 시험의 사전 지정 기준을 동시에 넘을 수 없었다. 이 결론은 해당 자료와 두 배율의 범위에만 적용된다.

## 정정 여부와 새 관측의 시점까지 고려하면 가능할까

[R3576의 수학적 범위](../research/results/rtm-autoresearch-3576-partition.json)에서 충돌 여부에 정정 여부만 더하면 내부 방식은 세 시험의 기존 최고 평균을 함께 넘지 못했다. 후속 관측 도착 여부를 더하면 세 기준을 넘는 비율이 존재했다. 직접 계산도 가능했다. 정답을 보고 고른 비율이므로 실제 성능을 입증하는 결과로 쓰지 않는다.

## 앞선 시험에서 학습한 비율로도 가능할까

[다섯 시험에서 고정한 배율](../research/results/rtm-autoresearch-3582-calibration.json)을 공통으로 써서 [다른 세 시험](../research/results/rtm-autoresearch-3588-calibration-score.json)을 다시 평가했다. 후속 관측과 충돌 여부에 따라 나눈 네 배율은 1, 1, 1, 0.942였다. 내부 방식은 기존 전체 조절보다 5/12 조건에서 나아졌다. 48개 동시 하한은 모두 0 이하였다. 정답을 본 뒤 계산한 가능성이 과거 자료만으로 학습한 성능으로 이어지지는 않았다.

## 원인 확률만 조절하도록 다시 학습하면 어떨까

[R3608](../research/results/rtm-autoresearch-3608-component-score.json)에서 원인 확률을 바꿀 때의 손익을 직접 학습했다. 기존 전체 조절과 기존 원인 조절에 비해 각각 6/12 조건에서 개선됐다. 새 입력을 가려도 시험별 평균 변화는 Brier 단위로 3×10⁻⁹ 미만이었다. 48개 비교에서 양수인 동시 하한은 없었고 직접 계산보다 비용이 컸다. 이 결과에는 개발용으로 다시 본 세 시험만 들어 있다.

## 평소와 다른 근거에만 반응하도록 학습하면

[R3700의 두 번째 쓰기 변경](../research/results/rtm-autoresearch-3700-deviation-score.json)에서 첫 쓰기와 모델은 유지했다. 새 근거에서 학습 자료의 평균을 빼고 평소와 똑같을 때는 원인 확률의 변화를 80% 반영하게 했다. 반영률이 50% 미만인 입력이 많아졌지만, 이전 내부 방식보다 평균 오차가 작은 조건은 5/12였다. R3456에서는 4개 조건 모두 개선된 반면 R3246에서는 모두 악화됐다. 같은 입력의 직접 학습보다 나은 조건은 6/12, 관계 쓰기를 껐을 때보다 나은 조건은 4/12였다. 60개 비교에서 양의 동시 하한은 없었다. 세 시험을 다시 활용한 개발 결과다.

[반영률의 변화폭을 줄이는 실험](../research/results/rtm-autoresearch-3712-deviation-scale.json)으로 원인을 구분했다. R3086과 R3456에서는 변화폭을 원래의 약 65%, 50%로 줄일 때 사후 평균 오차가 가장 작았다. 반면 R3246에서는 기본값에서 조금이라도 움직이면 더 나빠졌다. 다른 두 시험으로 정한 변화폭은 어느 시험에서도 채택 기준을 통과하지 못했다.

## 다른 백본에서도 원인 추정치를 다시 쓰는 편이 나았을까

[Qwen3.5-2B, OLMo 2 1B, Gemma 4 E2B로 옮긴 결과](../research/results/rtm-autoresearch-3540-port-score.json)에서 OLMo는 12개 조건 중 9개에서 원인 추정치를 갱신할 때 처음 값을 유지하는 경우보다 평균 오차가 작았다. Qwen과 Gemma는 각각 6개였다. 세 모델 모두 같은 입력의 직접 학습보다 나은 경우는 4개였다. 관계 쓰기를 껐을 때보다 나은 조건은 Qwen 8개, OLMo와 Gemma는 0개였다. 108개 비교에서 통계적 우위를 확인한 경우는 없었다.

R3372의 Qwen3.5-0.8B 학습 가중치를 그대로 사용했고 첫 확인과 추가 확인 배정도 바꾸지 않았다. 이 결과는 추가 확인을 얼마나 반영할지 정하는 부분에 한정된다. 개별 백본을 다시 학습한 결과나 R3700의 새 쓰기를 옮긴 결과로 해석할 수 없다.

## 학습 순서를 바꿔도 비슷한 선택을 할까

[R3732의 누적 기울기 실험](../research/results/rtm-autoresearch-3732-accumulated-score.json)에서 같은 입력을 봐도 학습 순서에 따라 달라지는 반영률의 분산이 43.85% 줄었다. 서로 다른 입력에 대한 반응의 분산도 44.32% 줄었다. 순서에 덜 민감해졌지만 다른 상황에 대한 반응도 함께 작아졌다. 12개 조건 중 기존 내부 방식보다 나은 경우는 6개, 직접 학습보다 나은 경우는 4개였다. 72개 비교에서 동시 하한이 양수인 경우는 없었다.

## 첫 판단으로 돌아갈 수 없는 경우

[R3744에서 기존 세 시험의 보호 구간 60개](../research/results/rtm-autoresearch-3744-reachability.json)를 분석했다. R3456에서 변화 시점을 옮긴 환경의 규칙 변경 구간은 두 일정 모두 같은 입력에 같은 반영률을 쓰는 제약 아래에서 첫 확인보다 오차가 컸다. 정답을 알고 최선의 비율을 골라도 그랬다. 반영률을 매 요청마다 자유롭게 고르면 두 구간 모두 첫 확인보다 오차가 작아질 수 있었다. 이는 원인별 결과는 무조건 바꾸고 원인 확률만 조절하는 현재 판독의 한계다. 이 결과만으로 다른 구조까지 결론지을 수 없다.

## 같은 신뢰도를 오래 유지하는 것이 원인이었을까

[두 구간을 다시 나눠 본 R3756](../research/results/rtm-autoresearch-3756-persistence.json)에서 이력과 전달 경로마다 서로 다른 신뢰도를 주더라도 판독 사이에 한 비율을 유지하면 상한은 여전히 음수였다. 반면 판독 직후의 요청 한 건과 그 뒤의 요청을 구분할 수 있으면 두 구간 모두 양수로 바뀌었다. 정답을 알고 정한 상한이다. 정답 없이 어떤 비율을 써야 할지 배우는 문제는 남아 있다.

## 65,536개 새 요청에서 추가 확인과 내부 기억은 각각 얼마나 도움이 됐을까

**두 번째 확인을 한 번 더 받은 방식은 첫 확인만 쓸 때보다 네 조건 모두 평균 오차가 작았다.** [독립 시험 R3664](../research/results/rtm-autoresearch-3664-replication.json)의 44개 비교 중 동시 하한이 양수인 경우는 두 곳이었다. 둘 다 변화가 일어나는 시점을 옮긴 시험에서 첫 확인만 한 대조를 상대로 얻은 결과다. 두 번째 확인 자체의 이득을 포함한다.

| 네 조건에서 평균 오차를 비교한 대상 | 내부 RTM이 앞선 조건 | 단측 동시 하한이 양수인 조건 |
|---|---:|---:|
| 첫 확인만 사용 | 4/4 | 2/4 |
| 같은 관측으로 직접 학습 | 2/4 | 0/4 |
| 같은 모델의 관계 쓰기 제거 | 2/4 | 0/4 |

직접 학습을 앞선 두 조건에서 관계 쓰기 제거에는 뒤졌다. 보호 구간 20개 중 두 곳에서 첫 확인보다 오차가 커졌다. 둘 다 통상 환경에서 원래 규칙으로 돌아온 뒤였다. 추가 확인 반영 여부를 판단하는 Qwen3.5-0.8B 내부 방식의 채택 기준을 충족하지 못했다.

[정정과 재판독 R3672](../research/results/rtm-autoresearch-3672-replication-hold.json)에서 원본을 정정한 경로는 후속 관측 때 반영률을 다시 계산해도 네 조건 모두 평균 오차가 줄지 않았다. [선택적 조절 R3680](../research/results/rtm-autoresearch-3680-replication-attribution.json)에서 각 방법의 평균 반영률을 맞춰 보면 이력별 조절의 기여는 직접 학습이 네 조건 모두 더 컸다. 두 추가 시험의 통계 검정에서도 내부 우위를 입증하지 못했다.

## 모델을 한 번 읽어 두 개의 신뢰도를 내면

[R3776에서 판독 직후와 이후의 반영률을 분리](../research/results/rtm-autoresearch-3776-two-rates-score.json)하자 R3732의 한 비율보다 세 시험의 평균 오차가 각각 줄었다. 12개 조건 중 8곳에서 앞섰다. 같은 두 출력을 계산한 뒤 직후 값만 계속 사용하는 대조보다 나은 조건은 5곳이었다. 직접 학습과의 비교에서는 6곳에서 앞섰다. 개선의 원인이 두 값을 나눠 쓰는 데 있다고 단정할 수 없다. R3756에서 이론상 개선 여지가 보였던 두 구간 모두 첫 확인보다 오차가 컸다. 기존 개발 자료에서 후보를 채택하지 않았다.

## 독립 시험에서 원래 규칙으로 돌아왔을 때의 손해는 피할 수 있었을까

[R3664의 정답을 보고 수행한 추가 분석](../research/results/rtm-autoresearch-3788-recovery-bound.json)에서 통상 환경의 규칙 복귀 구간을 살펴봤다. 넷째 기록을 확인한 경우 이력과 판독 회차마다 다른 비율을 허용하더라도 한 번 정한 값을 유지하면 첫 확인보다 오차가 커졌다. 판독 직후와 그 뒤를 나누면 두 일정에서 이론적으로 손해를 피할 수 있었다. 기존 입력으로 첫 확인 예측까지 되돌릴 수 있을 때 개선 여지가 더 컸다. 이 수치는 정답이 있어야 구할 수 있는 상한이며 학습한 성능과 구분한다.

## 첫 판단까지 되돌릴 수 있게 하면 규칙이 바뀌었을 때의 손해가 줄어들까

[학습한 복귀 비율의 개발 시험](../research/results/rtm-autoresearch-3808-fallback-score.json)에서 첫 확인 이후의 변화를 통째로 줄일 수 있게 했다. R3456에서 변화 시점을 옮긴 두 규칙 변경 구간의 손해가 직전 방식보다 약 23% 줄었다. 여전히 첫 확인만 쓸 때보다 두 구간 모두 오차가 더 컸다. R3086과 R3246의 평균도 악화됐다. 앞선 내부 방식보다 나은 조건은 12개 중 4개였고, 60개 비교에서 동시 하한이 양수인 경우는 없었다. 이 후보는 채택하지 않았다.

## 지난 시간에 더해 예측이 움직인 방향도 볼 필요가 있을까

[첫 판단과 고정 갱신 사이에서 고를 수 있는 가장 유리한 비율](../research/results/rtm-autoresearch-3820-shared-fallback.json)을 계산했다. 세 시험의 평균과 두 규칙 변경 구간에 같은 규칙을 적용했다. 판독 회차와 경과 시간만 구분하면 정답을 알고 규칙을 정하더라도 다섯 목표를 동시에 만족할 수 없었다. 여기에 새 정보가 예측을 높였는지 낮췄는지를 더하자 다섯 목표를 모두 넘는 선택이 존재했다. 정답을 보지 않고 학습한 방식이 이 선택을 알아낼 수 있는지는 별도 문제다.

## 다섯 학습 순서가 같은 결론을 냈을까

[학습 순서별 복귀 비율 검산](../research/results/rtm-autoresearch-3828-fallback-orders.json)에서 R3808 내부 방식이 직접 학습을 다섯 번 모두 앞선 전체 조건은 12개 중 없었다. 첫 확인을 매번 앞선 조건은 9개였다. 문제가 된 두 규칙 변경 구간에서는 다섯 순서 모두 첫 확인에 뒤졌다. 다섯 번의 예측을 먼저 평균해도 두 구간에서 손해의 0.02% 미만만 줄었다.

## 과거 자료에서 학습한 이동 방향 규칙은 어땠을까

[이전 다섯 시험으로 학습한 외부 대조](../research/results/rtm-autoresearch-3836-direction-fit.json)에서 판독 회차와 경과 시간에 예측의 이동 방향을 추가해도 12개 중 6개 조건에서만 오차가 줄었다. 앞의 수학적 분석에서는 정답을 미리 아는 비율로 다섯 목표를 모두 달성할 수 있었다. 학습한 규칙이 달성한 목표는 두 개였다. 이 규칙은 모델 내부의 기억을 읽지 않는다.

## 학습할 때 규칙 변경과 복귀 구간의 손해부터 줄이면 될까

[취약한 구간을 따로 평가한 외부 규칙](../research/results/rtm-autoresearch-3868-protected-fit.json)은 훈련 시험 다섯 개를 합쳤을 때 규칙 변경의 두 일정에서 첫 확인보다 오차가 작았다. R3456에서는 두 일정 모두 오차가 커졌다. 다섯 목표의 최솟값을 높이도록 학습해도 이전 방향 규칙을 앞선 조건은 12개 중 7개였다. 특히 훈련 다섯 개의 평균이 이미 좋았던 두 규칙 변경 구간에는 학습 과정에서 추가 비중이 거의 배정되지 않았다.

## 예측이 높아지는 경우와 낮아지는 경우에 내부 기억을 다르게 읽으면 어떨까

[Qwen 내부의 방향별 반영률](../research/results/rtm-autoresearch-3856-direction-reader-score.json)을 학습했다. 첫 확인과 갱신 예측이 어느 방향으로 다른지에 따라 한 번의 판독에서 나오는 두 값 중 하나를 골랐다. 이전 내부 방식과 외부 방향 규칙을 각각 12개 조건 중 4개에서 앞섰다. 같은 방향을 사용하는 직접 학습을 앞선 조건은 2개였다. 두 출력을 바꿔 써도 더 나은 경우가 많아 이 배치를 채택하지 않았다.

## 훈련에서 모두 보호했던 구간이 새 자료에서도 안전했을까

[시험별로 다섯 구간을 따로 보호한 외부 규칙](../research/results/rtm-autoresearch-3880-trial-minimum.json)은 방향까지 구분할 때 25개 훈련 목표를 모두 넘었다. 개발에서는 직전 방식보다 12개 중 8개 조건에서 평균 오차가 줄었지만 다섯 목표 중 두 개만 충족했다. 특히 훈련 시험 다섯 개 모두 첫 확인보다 이득이 났던 규칙 변경 구간이 R3456에서 손해로 바뀌었다. 시험별 평균에 가려진 훈련 손해만으로 이 반전을 설명할 수 없었다.

## 한 시험을 빼고 학습했을 때도 규칙이 통했을까

[다섯 번의 교차 적합](../research/results/rtm-autoresearch-3881-cross-fit.json)에서 매번 나머지 네 시험의 20개 목표는 모두 넘었다. 빼 둔 시험에서는 다섯 번 모두 고정 반영 F보다 전체 오차가 커졌다. 이 결과는 훈련 자료에 맞춘 방향 규칙의 성능이 다른 이력으로 쉽게 옮겨가지 않음을 보여 준다. 같은 규칙을 교정하는 모델을 학습할 때는 각 시험을 빼고 만든 비율표로 그 시험의 오차를 계산했다.

## 외부 규칙을 내부 RTM이 교정하면 개선됐을까

[Qwen3.5-0.8B 교정 실험](../research/results/rtm-autoresearch-3904-correction-score.json)은 이전 내부 방식 R3856보다 12개 전체 조건 모두에서 평균 오차가 작았다. 같은 모델의 관계 쓰기를 끈 대조는 R3880 외부 규칙과 일치했고 12개 중 10개에서 내부 교정보다 나았다. 직접 학습보다 내부 교정이 나은 조건도 3개에 그쳤다. 두 변경 구간의 손해가 커져 이 교정은 채택하지 않았다. 이 결과는 외부의 판단을 바꾸는 단계와 내부 교정의 기여를 따로 평가해야 함을 보여 준다.

## 모든 이력에서 같은 비율로 섞는 것보다 나았을까

[세 예측을 한 비율로 결합한 대조](../research/results/rtm-autoresearch-3912-common-blend.json)는 교차 적합한 학습 자료에서 고정 갱신 F만 사용하는 해를 택했다. R3904 내부 교정이 이 대조보다 나은 조건은 8/12였지만, 세 시험 중 하나에서 평균 오차가 더 컸고 12개 비교 중 통계적으로 확실한 우위는 없었다. 이 대조를 앞선 결과에는 외부 규칙의 기여도 포함된다.

## 같은 이력에서 읽은 신호여야 더 잘 고쳤을까

[판독 결과를 이력 사이에서 교환한 검사](../research/results/rtm-autoresearch-3924-history-swap.json)에서 실제 짝이 같은 집단 안의 무작위 짝보다 평균 오차가 작은 조건은 내부 교정 기준 2/12였다. 교환에 따른 손해가 직접 학습보다 큰 조건은 1/12였다. 이 방식은 개별 경험에 맞춘 내부 신호가 유용하다는 근거를 제공하지 못했다. 교환은 신호와 추가 확인 배정 확률의 연관도 바꾸므로 원인의 범위를 이 실험으로 한정한다.

## 집단에 공통인 보상을 빼고 학습하면 자기 이력에 맞게 판단할까

[개별 이력에 맞춘 교정](../research/results/rtm-autoresearch-3944-centered-score.json)은 직전 방식보다 세 개발 시험 모두에서 평균 오차가 줄었다. 자기 이력에 맞는 신호가 교환 평균보다 유리한 조건도 12개 중 2개에서 6개로 늘었다. 같은 학습 목표를 쓴 직접 계산보다 나은 조건은 6개, 관계 쓰기를 끈 대조보다 나은 조건은 5개였다. 규칙 변경 중 두 구간은 오히려 손해가 커졌다. 60개 비교에서 양의 동시 하한이 없어 채택하지 않았다.

## 요청과 응답이 같은 이력에서 왔을 때 서로 도움이 됐을까

[두 입력을 따로 바꿔 본 R3972](../research/results/rtm-autoresearch-3972-crossed-writes.json)에서 같은 이력의 두 입력을 유지한 내부 방식은 한쪽만 유지한 두 대조를 12개 조건 중 4개에서 모두 앞섰다. 직접 계산도 4개였다. 규칙 변경 시점을 옮긴 R3456의 변경 구간에서는 요청보다 응답 쪽 입력을 바꿀 때 손해가 크게 달라졌다. 입력을 한쪽만 바꾸면 실제로 없었던 조합이 만들어질 수 있다. 이 비교는 모델의 입력 사용 방식을 진단하며 실제 도구의 인과 효과는 측정하지 않는다.

## 모델 내부의 복잡한 계산이 단순 근사보다 나았을까

[같은 가중치의 두 판독을 비교한 R3984](../research/results/rtm-autoresearch-3984-nonlinear-swap.json)에서 내부 계산 전체가 두 입력의 곱으로 근사한 방식보다 오차가 작았던 조건은 5/12였다. 두 쓰기의 상호작용이 더 큰 조건은 6/12였다. 특히 R3456에서는 원점수의 비선형 성분과 그 값을 제한하는 후처리의 영향이 서로 반대여서, 상호작용만 보고 실제 이득을 예상하기 어려웠다.

## 요청에서도 평소 수준을 빼면 관계 기억이 더 도움이 될까

[양쪽 쓰기를 표준화한 R4004](../research/results/rtm-autoresearch-4004-both-writes.json)는 같은 입력의 직접 결합보다 12개 조건 중 8개에서 오차가 작았다. 관계 기억을 끈 같은 모델에는 12개 모두 뒤졌다. 직전 내부 방식보다 나은 경우도 3개에 그쳤다. R3456에서 변화 시점을 옮긴 두 규칙 변경 구간의 손해는 약 12% 줄었지만 첫 확인보다 오차가 컸다. 이 변경은 채택하지 않았다.

## 후속 관측이 첫 판단을 지지할 때만 보정하면 나아질까

[두 시점의 부호를 확인한 R4020](../research/results/rtm-autoresearch-4020-confirm-sign.json)에서 새 입력을 쓴 R4004는 바로 보정할 때보다 12개 중 10개 조건에서 오차가 작았다. 같은 규칙을 쓴 직접 계산보다 나은 경우도 10개였지만, 관계 기억을 끄면 10개에서 오차가 더 작아졌다. 같은 묶음에서 허용 여부를 무작위로 돌려 쓴 경우를 앞선 조건은 7개였다. 두 계열 모두 사전 기준에 못 미쳤다.

## 보정을 쓸 시점을 완벽하게 골라도 손해가 남을까

[정답을 사용한 상한 R4032](../research/results/rtm-autoresearch-4032-sign-bound.json)에서 R3456의 변화 시점을 옮긴 규칙 변경 구간은 일정마다 312개 요청이 있었다. 후속 판독 이후에 보정으로 예측을 바꿀 수 있었던 요청은 두 일정 모두 0개였다. 초기 판독부터 허용해도 기존 신호의 방향을 유지하면 크기를 정답에 맞게 조절해도 손해가 남았다. 첫 확인과 고정 갱신 중 정답에 가까운 쪽을 처음부터 자유롭게 고를 때는 손해를 피할 수 있었다. 이미 학습한 두 계열에서 단순히 기다리거나 신호를 줄이는 방식의 한계다.

## 같은 교정을 Qwen 2B, OLMo, Gemma에서 읽으면

[Qwen3.5-0.8B에서 학습한 교정을 그대로 옮긴 R3960](../research/results/rtm-autoresearch-3960-centered-port.json)에서 Gemma E2B는 직접 계산보다 12개 조건 중 10개에서 오차가 작았다. 관계 쓰기를 끈 대조보다 나은 경우는 6개였다. Qwen3.5-2B는 두 대조 각각에 0개, OLMo 2 1B는 각각 2개에서 앞섰다. 세 모델 144개 비교의 동시 하한 중 양수는 없었다. 이 시험은 같은 개발 이력과 고정한 가중치를 사용했다. 백본별 재학습의 효과는 측정하지 않았다.

## 초기 보정 방향을 직접 학습하면 규칙 변경에 대응할 수 있을까

[처음부터 반영률을 높일지 낮출지 학습한 R4052](../research/results/rtm-autoresearch-4052-learn-sign.json)는 같은 입력을 쓰는 직전 R4004보다 12개 조건 중 11개에서 오차가 작았다. 같은 방식으로 학습한 직접 결합에는 8개, 관계 쓰기를 끈 대조에는 4개에서 앞섰다. 변화 시점을 옮긴 R3456의 두 규칙 변경 구간에서 손해가 커졌다. 새 신호의 부호를 고정하면 정답을 알고 크기를 조절해도 두 손해를 모두 피할 수 없었다.

## 312개 요청에서 실제로 판단이 달라지는 기회는 몇 번이었을까

[다섯 학습 시험과 세 개발 시험의 노출 진단 R4064](../research/results/rtm-autoresearch-4064-opportunity.json)에서 R3456의 변화 시점을 옮긴 규칙 변경 구간에는 32개 이력의 312개 요청이 있었다. 두 일정 모두 첫 확인과 고정 갱신이 다른 경우는 5개 이력의 21개 요청이었다. 그중 후속 판독 뒤에 바꿀 수 있었던 요청은 없었다. 하나의 이력이 경로 확률로 가중한 예측 변화량 제곱합의 약 56%를 차지했다. 드문 상황을 더 폭넓게 확인하기 위해 새 이력을 수집한다.

## 경험을 읽어도 판단이 같을 때 판독을 미루면 비용이 줄어들까

[개발 자료와 새 요청 65,536건의 판독 지연 검사](../research/results/rtm-autoresearch-4144-deferred-read.json)에서 두 예측이 같은 동안 기다려도 20개 조건 모두에서 판독 횟수는 줄지 않았다. 한 회차 안에서 나중에라도 예측이 달라지면 그때 판독해야 했다. 10⁻¹² 이하의 차이도 무시하는 경우까지 검사했지만 절감률은 같았다. 두 방식 모두 시간 시험 후보에서 제외했다.

## 예측을 실제로 바꿀 수 있는 위치에 학습 보상을 모으면

[새 학습식 R4164](../research/results/rtm-autoresearch-4164-exposure-score.json)은 개발 조건 12개 중 9개에서 이전 내부 방식 R3944보다 오차가 작았다. 같은 묶음에서 이력 신호를 교환했을 때보다 원래 이력을 사용한 경우가 나았던 조건은 6개에서 10개로 늘었다. 같은 학습식의 직접 계산을 앞선 조건은 6개, 같은 모델의 관계 쓰기를 끈 대조를 앞선 조건은 7개였다. 세 개발 시험의 평균은 각각 두 대조보다 좋았지만, 72개 비교의 동시 하한이 양수인 곳은 없었다. 규칙이 바뀌는 시점을 옮긴 두 구간에서는 첫 확인만 쓸 때보다 여전히 손해가 컸다. 채택하지 않았다.

## 어떤 학습 변경이 과거 경험을 활용하는 데 도움이 됐을까

[두 변경을 분리해 본 R4200](../research/results/rtm-autoresearch-4200-reward-factor.json)에서 예측이 움직이는 위치의 공통 보상을 다르게 뺀 효과는 내부와 직접 계산 모두 12개 조건 중 10개에서 좋은 방향이었다. [이 변경만 적용한 R4192](../research/results/rtm-autoresearch-4192-factor-01.json)는 직접 계산에 6개, 관계 쓰기 제거에 6개에서 앞섰다. [나머지 변경만 적용한 R4184](../research/results/rtm-autoresearch-4184-factor-10.json)는 각각 4개, 3개였다. 두 변경의 효과와 상호작용을 합친 108개 동시 신뢰구간 모두 0을 포함했다. 학습법이 두 방식에 공통으로 도움을 줄 가능성이 있으며 내부 기억만의 개선으로 판단할 근거는 부족하다.

## 방향마다 독립된 행렬을 쓰는 직접 계산과 비교하면

[개발 시험 R4224](../research/results/rtm-autoresearch-4224-untied.json)에서 두 방향을 따로 학습한 직접 계산은 네 학습법 모두 기존 직접 계산보다 조건별 평균에서 앞선 경우가 절반 이하였다. R4164 내부는 새 대조보다 12개 조건 중 10개에서 평균 오차가 작았다. 그러나 시점이 달라진 R3456의 두 규칙 변경 구간에서는 새 대조가 더 적게 손해를 봤다. 96개 양측 동시 신뢰구간이 모두 0을 포함했다.

## 새 요청 65,536건에서 내부 기억이 직접 계산을 앞섰을까

[독립 시험 R4124](../research/results/rtm-autoresearch-4124-frozen-trial.json)에서 R3944를 적용한 Qwen3.5-0.8B와 Gemma 4 E2B가 네 조건 모두 같은 입력의 직접 계산과 관계 쓰기 제거보다 평균 오차가 작았다. 같은 이력에 두 모델을 적용한 결과다. 두 모델 모두 네 조건에서 고정 갱신보다 오차가 컸다. 통상 환경에서 원래 규칙이 돌아온 두 구간에서는 첫 확인보다도 나빴다. 세 후보 72개 비교에서 통계적 우위가 확인된 경우는 없었다.

| 내부 후보 | 직접보다 나은 조건 | 관계 제거보다 나은 조건 | 고정 갱신보다 나은 조건 | 첫 확인에 뒤지지 않은 보호 구간 |
|---|---:|---:|---:|---:|
| Qwen R3944 | 4/4 | 4/4 | 0/4 | 18/20 |
| Gemma R3944 | 4/4 | 4/4 | 0/4 | 18/20 |
| Qwen R4052 | 2/4 | 4/4 | 0/4 | 18/20 |

[같은 시험에서 이력별 조절을 검사한 R4136](../research/results/rtm-autoresearch-4136-clock-score.json)에서는 경과 시간과 변화 방향에 맞춰 평균 반영률을 모방한 표와 비교했다. 내부가 표보다 나은 조건은 순서대로 0개, 1개, 0개였다. 추가 판독으로 각 경험을 얼마나 믿을지 더 잘 구별했다는 근거는 부족하다. 세 후보와 R3944의 백본 전이 모두 채택하지 않았다. [사전 예측](https://github.com/JDeun/relational-tool-memory/commit/e065b25d) · [원본과 검산](experience-trust-followup.md#r4124와-r4136의-독립-시험-결과)

## 확인 직후 한 번만 신뢰도를 다르게 주면

[개발 시험 R4244](../research/results/rtm-autoresearch-4244-pulse.json)에서는 같은 모델 판독의 남은 두 출력 차이를 확인 직후에만 반영했다. 이 조절을 껐을 때보다 좋은 조건은 3/12였고, 이전 내부 R4164보다 좋은 조건은 4/12였다. 첫 확인보다 손해를 본 보호 구간은 12개에서 14개로 늘었다. 96개 비교의 동시 하한에서 양수인 경우가 없어 채택하지 않았다.

## 과거와 반대로 예측이 움직일 때 어느 판단을 믿어야 할까

[고정 갱신에서 필요할 때만 물러난 R4264](../research/results/rtm-autoresearch-4264-retreat.json)는 같은 입력의 직접 계산에 12개 개발 조건 중 10개에서 앞섰다. 관계 쓰기를 끄면 고정 갱신으로 돌아간다. 이를 이긴 조건은 6개였고 전체 평균에서 미세하게 뒤졌다. 신호가 음수인 경우가 많아도 실제로 바뀐 예측의 크기는 작았다.

[현재 예측 차이가 과거 누적 차이와 반대일 때를 검사한 R4276](../research/results/rtm-autoresearch-4276-reversal-trace.json)에서 첫 확인 쪽으로 더 물러나면 내부 방식의 평균 오차가 12개 조건 모두에서 커졌다. 반대로 고정 갱신을 더 반영하면 12개 모두에서 줄었다. 기존 자료에 대한 비교이며 96개 양측 동시 신뢰구간 모두 0을 포함했다. 이 차이만으로 충돌 시점을 알아보는 능력이 생겼다고 판단할 수 없다.

## 충돌 시점에 억제를 푸는 것과 항상 조금씩 푸는 것의 차이

[개발 비교 R4308](../research/results/rtm-autoresearch-4308-trace-control.json)에서 충돌 신호를 사용한 내부 방식은 판독 회차와 방향만 구분한 대조에 8/12에서 앞섰다. 직접 계산도 같은 조절을 쓰면 10/12에서 개선됐다. 개선 폭이 직접 계산보다 큰 조건은 2개였고 96개 양측 동시 구간이 모두 0을 포함했다. 충돌 신호가 모델 내부의 관계 기억에 특별히 도움이 된다는 근거는 부족하다.

## 충돌할 때의 신뢰도를 별도로 학습하면 나아질까

[같은 내부 판독에서 평소와 충돌 시 반영률을 함께 학습한 R4296](../research/results/rtm-autoresearch-4296-trace-mixture.json)에서는 충돌 입력을 비활성화한 대조보다 12개 중 5개 조건에서만 오차가 작았다. 직접 계산과 관계 쓰기를 끈 대조보다 나은 경우는 각각 3개였다. 억제를 푼 요청의 이득보다 억제를 강화한 요청의 손해가 컸다. 108개 비교 중 동시 하한이 양수인 경우가 없어 채택하지 않았다.

## 과거와 새 예측이 충돌하면 추가 확인을 더 반영해도 될까

[충돌이 클수록 추가 확인을 고정 갱신 F만큼 반영하도록 학습한 R4328](../research/results/rtm-autoresearch-4328-trace-release.json)은 같은 가중치로 충돌을 무시했을 때보다 12개 중 8개 조건에서 오차가 작았다. 직접 계산보다 나은 경우는 7개, 이전 R4164보다 나은 경우는 3개였다. 120개 비교에서 동시 하한이 양수인 경우가 없었고 60개 보호 구간 중 16개에서 첫 확인보다 나빠 채택하지 않았다.

## 새 정보를 항상 전부 반영하면 최적일까

[연속 범위의 손실을 정확한 유리수로 검사한 R4364](../research/results/rtm-autoresearch-4364-posterior-certificate.json)에서는 다섯 훈련 시험에 공통으로 적용할 때 두 값 모두 1인 경우만 최적이었다. R2739를 제외하면 미세하게 더 좋은 조합이 있었다. 12개 개발 조건 중 8개와 60개 보호 구간 중 44개에서도 전부 반영하는 것보다 나은 조합이 있었다. 고장 후 복귀 구간에서는 12개 모두에서 반례가 있었다. 각 구간의 정답을 보고 구한 결과여서 모델이 미리 구분할 수 있는지는 별도로 검증해야 한다.

## 원인과 결과를 따로 조절하면 복귀 후 예측이 나아질까

[원인 확률과 원인별 예측의 반영률을 한 번에 학습한 R4352](../research/results/rtm-autoresearch-4352-posterior-pair.json)에서 고장 후 복귀 구간의 오차는 전부 반영하는 규칙보다 12곳 중 10곳에서 작았다. 같은 정보를 직접 계산해 두 반영률을 학습한 대조보다 나은 곳은 2곳이었다. 전체 조건에서는 직접 계산보다 6곳에서 앞섰다. 144개 비교에서 양의 동시 하한이 없었고 60개 보호 구간 중 18개에서 첫 확인에 뒤져 채택하지 않았다.

## 전부 반영하는 상태에서 필요할 때만 줄이면 나아질까

[두 반영률 모두 1에서 출발한 R4388](../research/results/rtm-autoresearch-4388-posterior-selective.json)은 고장 후 복귀 12곳 중 8곳에서 전부 반영하는 규칙을 앞섰지만, 나머지 손해가 커서 12곳 평균 오차는 오히려 늘었다. 전체 12개 조건에서는 직접 계산보다 4곳에서만 나았고 첫 확인보다 손해인 보호 구간도 18개였다. 144개 비교 중 동시 하한이 양수인 경우가 없어 채택하지 않았다.

## 적절한 이력에 반영률을 배정해서 나아졌을까

[두 반영률을 함께 교환한 R4400](../research/results/rtm-autoresearch-4400-posterior-exchange.json)에서 R4352가 고장 후 복귀 때 전면 갱신보다 나았던 이유는 집단 공통 효과로 설명됐다. 올바른 이력에 배정한 이득은 12곳 중 4곳에서만 양수였고 평균은 음수였다. R4388도 이 검사를 통과하지 못했다. 다만 규칙 변경과 출처 일치 복귀에서는 R4388의 실제 배정이 각각 10곳에서 교환보다 나았다. 새 자료에서 확인하기 전까지는 탐색 결과다.

## 집단 공통 효과를 빼고 학습하면 이력에 더 알맞은 판단을 할까

[세 가지 변화의 공통 효과를 훈련에서 제거한 R4424](../research/results/rtm-autoresearch-4424-posterior-projected.json)에서는 12개 중 8개 조건에서 실제 이력 배정이 무작위 배정보다 나았다. 고장 후 복귀에서는 4개에 그쳤다. 최종 오차는 6개 조건에서 직접 계산보다 작았지만 관계를 끄면 7개 조건에서 더 좋았다. 144개 비교에서 양의 동시 하한은 없었다.

## 배정 효과가 이력 하나에 좌우됐을까

[이력 768개를 하나씩 빼고 20,000회 순열을 비교한 R4436](../research/results/rtm-autoresearch-4436-posterior-permutation.json)에서 R4388의 규칙 변경과 출처 일치 복귀의 배정 이득은 어느 한 이력을 빼도 양수였다. 그러나 무작위 배정과 비교해 보정 기준을 통과한 구간은 세 후보 모두 없었다. R4424의 전체 배정 이득은 이력 하나를 빼는 768가지 경우 중 9가지에서 0 이하였다.

## 원인과 결과의 예측 방향이 반대일 때만 원인 반영을 줄이면 어떨까

[이미 학습한 두 반영률 중 하나를 선택한 R4452](../research/results/rtm-autoresearch-4452-posterior-route.json)는 전체 12개 개발 조건 중 9곳에서 전부 반영하는 규칙보다 나았다. 같은 선택 규칙을 쓰는 직접 계산보다 나은 곳은 5곳이었다. 168개 단측 동시 하한이 모두 0 이하고 보호 구간 19개에서 첫 확인보다 손해를 봐 채택하지 않았다.

## 충돌 여부를 훈련 때부터 반영하면 두 고정 비율을 이길까

[두 고정 비율을 기준으로 보정한 R4476](../research/results/rtm-autoresearch-4476-posterior-routed.json)은 12개 개발 조건 중 7개에서 고정 비율보다 오차가 작았지만 앞선 R4452보다 나은 곳은 4개뿐이었다. 직접 계산과 비교해도 7개에서 앞섰지만 전체 평균 오차는 더 컸다. 168개 비교 중 동시 하한이 양수인 경우는 없었다. 채택하지 않았고 사전 등록한 새 시험에서 성능을 다시 확인한다.

## 후속 증거를 완벽하게 활용하면 이전 손해까지 만회할 수 있을까

[기존 개발 자료 R3456을 다시 계산한 R4565](../research/results/rtm-autoresearch-4565-ceiling-fixture.json)에서 Qwen의 두 후보와 각각의 직접 대조는 첫 확인에 비해 20개 보호 구간 중 9개에서 손해를 봤다. 정답을 알고 후속 관측 때부터 매 요청에 첫 판독과 새 판독 중 유리한 쪽을 골라도 9개 모두 손해가 남았다. 원인과 결과의 반영률을 자유롭게 선택해도 3개 구간은 회복할 수 없었다. 이 중 2개에서는 후속 판독으로 바꿀 수 있는 손해가 아예 없었다. 확인이 들어온 직후 내린 판단도 연구할 필요가 있다. [계산과 한계](experience-trust-followup.md#r4565-기존-개발-자료에서-후속-판독의-복구-한계)

## 두 판독의 점수 차이만으로 새 확인을 얼마나 믿을지 정하면 어떨까

[점수 변화를 학습한 R4564](../research/results/rtm-autoresearch-4564-posterior-innovation.json)에서는 Qwen3.5-0.8B 내부 RTM의 전체 평균 오차가 직접 결합보다 작았지만 관계 쓰기를 끈 방식이나 첫 점수를 유지한 방식보다 컸다. 고장 후 복귀에서는 처음 정한 반영률을 그대로 둘 때, 출처가 일치한 복귀에서는 점수 차이를 쓸 때 평균 오차가 더 작았다. 144개 비교에서 동시 하한이 양수인 경우는 없었다. 기존 세 개발 시험에서 얻은 결과로, 이 변경은 채택하지 않았다.

## 첫 판단 때 과거 이력 하나의 영향이 너무 크면 신뢰를 제한할까

[훈련 이력을 하나씩 제외해 계산한 상한](../research/results/rtm-autoresearch-4577-initial-limits.json)을 [R4164에 적용한 R4592](../research/results/rtm-autoresearch-4592-initial-limit-score.json)에서 R3456의 시점 이동 규칙 변경 두 조건의 손해가 각각 약 57% 줄었다. 같은 제한을 적용한 직접 계산과 관계 제거도 비슷하게 개선됐다. 규칙 복귀에서 손해가 늘어 60개 보호 구간 중 첫 확인에 뒤진 곳은 12개에서 14개로 늘었다. 168개 동시 비교 중 유의한 우위가 없었다. 개발 시험에서 이 제한을 채택하지 않았다.

## 확인을 믿어도 될 때 내부 기억이 제한을 풀게 하면 나아질까

[제한 해제를 학습한 R4616](../research/results/rtm-autoresearch-4616-initial-release.json)은 출처 일치 복귀에서 앞선 R4592보다 12개 개발 조건 중 8개에서 오차가 작았다. 규칙 변경에서는 12개 모두 오차가 커졌다. 같은 가중치에 다시 제한을 걸면 복귀 이득과 규칙 변경 손해가 함께 작아졌다. 전체 평균 오차가 직접 계산과 관계 쓰기를 끈 경우보다 컸고, 168개 비교에서 동시 하한이 양수인 경우가 없었다. 채택하지 않았다.

## 두 백본이 같은 방향으로 예측을 고칠까

[예측으로만 계산한 R4629](../research/results/rtm-autoresearch-4629-short-joint.json)에서 관계 쓰기를 켰을 때 두 백본에서 모두 확률이 바뀐 요청 중 86.62~90.24%가 같은 방향으로 움직였다. 직접 계산에서 내부 RTM으로 바꾸면 64.10~64.80%였다. 두 백본에 같은 가상 정답을 부여해도 각각의 조건에서 두 백본이 함께 이길 가능성은 있었다. 실제 성능 판정은 별도로 한다.

## 짧게 바뀌는 규칙과 고장에서도 추가 확인을 믿어야 할까

[새 요청 65,536개의 독립 시험 R4540](../research/results/rtm-autoresearch-4540-short-trial.json)에서 Qwen R4476은 네 조건 모두 직접 계산과 관계 쓰기를 끈 경우보다 평균 오차가 작았다. 고정 갱신 F에는 한 조건에서만 앞섰고, 짧은 변화가 일어난 두 조건에서 한 번만 확인한 경우보다 오차가 컸다. Qwen R4388과 같은 가중치를 적용한 Gemma도 이 두 조건에서는 손해였다. 96개 비교 중 통계적 우위를 확인한 경우는 없었다. 세 후보 모두 20개 보호 구간 중 11개에서 손해가 나서 채택하지 않았다. [구간과 판독 효과](experience-trust-followup.md#r4540-짧은-변화에-대한-독립-시험-결과)

## 짧은 고장에서 다음 관측을 기다려도 만회할 수 있을까

[독립 시험의 복구 상한 R4576](../research/results/rtm-autoresearch-4576-short-ceiling.json)에서 후속 관측부터 매번 정답을 알고 원인과 결과의 반영률을 골라도 시점 이동의 두 고장 구간에서 첫 확인보다 손해였다. 두 Qwen 후보와 Gemma, 각각의 직접 계산에서 공통으로 나타났다. 첫 판단을 그대로 두고 이후의 두 반영률만 개선하는 것으로는 이 손해를 없앨 수 없다.

## 추가 확인을 처음부터 덜 믿으면 짧은 변화에 강해질까

[첫 판단을 제한한 R4628](../research/results/rtm-autoresearch-4628-short-limits.json)에서 짧은 규칙 변경 동안은 두 일정에서 모두 개선됐지만 원래 규칙으로 복귀한 뒤에는 손해로 바뀌었다. 네 조건 모두 내부·직접·관계 쓰기 제거의 전체 평균 오차가 늘었다. 내부의 효과를 구분하는 28개 비교에서 0을 벗어난 동시 구간은 없었다. R4540 응답을 사용한 보조 분석이다.

## 짧은 고장의 큰 손해는 몇 개 이력에 몰렸을까

[두 이력씩 제외한 R4684](../research/results/rtm-autoresearch-4684-short-rematch.json)에서 7,936개 경우 중 한 쌍을 빼면 세 후보 모두 시점 이동의 고장과 전체 평균에서 두 일정 모두 손해가 사라졌다. Qwen R4476은 어떤 쌍을 빼도 전체 평균이 고정 갱신보다 나빠서 탈락 판정은 유지했다. 정답을 본 뒤 큰 영향을 준 사례를 찾는 진단이다.

## 확인한 답변에 맞춰 내부 원인 확률을 갱신하면 나아질까

[세 입력을 같은 가중치에서 비교한 R4664](../research/results/rtm-autoresearch-4664-verified-score.json)에서 두 답변을 반영한 내부 예측은 첫 답변만 쓴 대조보다 평균 오차가 소폭 작았다. 개선은 세 개발 시험 중 하나에 집중됐다. 새로 학습한 내부는 이전 R4616보다 전체 평균 오차가 컸고 직접 계산에 앞선 조건은 12개 중 3개였다. 보호 구간 60개 중 12개에서 손해가 나서 채택하지 않았다.

## 직접 계산 15개의 평균에 내부 RTM을 더할 가치가 있을까

[같은 자료에서 비교한 R4676](../research/results/rtm-autoresearch-4676-verified-blend.json)에서 내부 RTM을 25% 반영하면 직접 계산 15개의 평균보다 나은 조건은 12개 중 4개였고 관계 쓰기를 끈 조합보다 나은 조건은 한 개였다. 20개 계산을 모두 적용한 시간도 측정한 학습·판독 구간에서 내부 한 순서보다 짧았다. 출처 일치 복귀 구간에서 나타난 개선이 전체 조건까지 이어지지 않았다.

## 기록이 정확했어도 확인을 신뢰하면 불리할까

[큰 손해를 보인 두 이력의 사후 분석 R4685](../research/results/rtm-autoresearch-4685-short-cases.json)에서 고장 중 손해 대부분이 한 이력의 마지막 고장 요청에서 발생했다. 확인과 새 관측이 동시에 들어왔고, 여섯째 기록이 원본과 일치하는 전달 경로의 손해가 컸다. 기록의 전달이 정확한 것과 도구가 정상인 것은 별도로 판단해야 한다.

## 복귀할 가능성이 높을 때만 내부 기억을 쓰면 나아질까

[복귀가 가장 유력한 경우만 반영한 R4700](../research/results/rtm-autoresearch-4700-verified-return.json)은 항상 반영한 조합보다 12개 개발 조건 모두에서 평균 오차가 작았다. 관계를 모두 끄는 것만으로도 그 이득 대부분이 나왔다. 같은 조건을 적용한 직접 계산에는 2개 조건에서만 앞섰다. 보호 구간 12개에서 첫 확인보다 손해가 나서 채택하지 않았다.

## 확인과 새 관측이 동시에 오면 한 번 기다려야 할까

[동시 도착과 원본 일치 때 한 요청 보류한 R4720](../research/results/rtm-autoresearch-4720-arrival-hold.json)은 R4685의 사례를 제외한 자료에서 이전 내부 방식보다 12개 개발 조건 중 10개에서 전체 오차가 작았다. 고장 구간은 2개 조건에서만 나아졌고 같은 규칙을 적용한 직접 계산보다 전체 평균 오차가 컸다. 손해인 보호 구간이 18개라 채택하지 않았다.

## 복귀가 유력할 때만 기억을 쓰면 손해를 어디까지 만회할 수 있을까

[정답을 미리 허용한 개발 자료 계산 R4753](../research/results/rtm-autoresearch-4753-recovery-bound.json)에서 직접 계산 평균 E를 75%로 고정했다. 복귀가 유력한 경로에서만 내부 판독을 바꿀 수 있으면 기존에 손해가 난 12개 보호 구간 모두에서 손해가 남았다. 모든 경로에서 매 요청마다 가장 좋은 값을 고르도록 해도 6개가 남았다. 이 조합은 내부 가중치만 다시 학습해서는 채택 기준에 도달할 수 없다.

## 직접 계산을 얼마나 줄일 수 있어야 할까

[요청마다 정답을 미리 아는 경우의 필요조건 R4754](../research/results/rtm-autoresearch-4754-override-range.json)에서 조절 가능한 비중이 적어도 약 70.70%여야 모든 구간에서 첫 확인과 같거나 더 좋아질 가능성이 있었다. 직접 계산을 줄이기만 하면 약 76.39%가 필요했고 늘리기만 하면 12개 구간에서 손해가 남았다. 이 수치만큼 바꾸면 실제로 개선된다는 보장은 없다.

## 내부 신호가 음수이면 추가 확인을 무시해도 될까

[철회 규칙을 적용한 개발 시험 R4768](../research/results/rtm-autoresearch-4768-signed-withdrawal.json)에서 예측이 바뀔 수 있는 경로의 배정 질량 중 49.85%가 첫 확인으로 돌아갔다. R3456 시점 이동 규칙 변경 두 구간의 손해가 줄었지만 전체 12개 조건 모두 직접 계산 평균 E를 유지하는 편이 좋았다. 내부 판독의 부호만으로 반영을 철회하는 방식은 채택하지 않았다.

## 복귀할 때 쓰는 기억을 복귀가 유력할 때만 학습하면 좋아질까

[선택 학습 R4752](../research/results/rtm-autoresearch-4752-recovery-score.json)에서 복귀 가능성이 가장 클 때만 내부 판독을 반영하면 같은 가중치를 항상 반영하는 경우보다 12개 전체 조건 모두에서 오차가 줄었다. 같은 방식으로 학습한 직접 계산에는 5개 조건에서 앞섰다. 60개 보호 구간 중 12개에서 손해가 남았고 168개 비교 모두 통계적 우위가 확인되지 않았다.

## 직접 계산과 내부 신호가 엇갈릴 때만 취소하면 나을까

[불일치에 한정한 R4784](../research/results/rtm-autoresearch-4784-disagreement.json)에서 철회 비중은 49.85%에서 25.14%로 줄었다. 전체 12개 조건 모두 이전 철회 규칙보다 나아졌으나 E를 그대로 쓰는 경우에는 2개 조건에서만 앞섰다. 60개 보호 구간 중 12개에서 손해가 남았다.

## 무시하는 대신 신호에 따라 일부만 반영하면 충분할까

[정답을 미리 허용한 R4785](../research/results/rtm-autoresearch-4785-monotone-bound.json)에서 내부 신호가 약할수록 더 많이 줄이는 모든 단조 함수를 시험 구간별로 최적화했다. R4768과 R4784에서 허용한 경로만 바꾸면 각각 60개 보호 구간 중 10개에서 여전히 손해였다. 모든 경로를 허용한 상한도 직접 신호의 상한을 앞선 전체 조건은 3개였다.

## 추가 확인이 유용하리라는 예상은 실제 이득과 맞았을까

[두 가지 답을 재구성한 R4816](../research/results/rtm-autoresearch-4816-reply-value.json)에서 필터의 전체 평균 기대 이득은 30.6540, 실제 이득은 23.5651이었다. 첫 확인 대비 Brier 감소량을 10⁶배로 표시했다. 실제 정답을 대입했을 때 60개 보호 구간 중 19개에서 오차가 커졌다. 이 중 12개는 같은 구간에서 두 번째 확인을 아무리 약하게 반영해도 양의 공통 비율로는 오차를 줄일 수 없었다. 추가 확인을 전부 반영하는 필터의 진단이며 내부 RTM의 고유 성과와 구분한다.

## 예상과 다른 답변을 더 반영하면 손해가 줄어들까

[답변의 확률로 조절한 R4832](../research/results/rtm-autoresearch-4832-reply-odds.json)에서 기존 내부 판독보다 손해인 보호 구간은 12개에서 10개로 줄었다. 손해가 사라진 두 구간은 모두 R3086에서 같은 이력에 적용한 두 일정이었다. 전체 평균 이득이 줄었고 같은 규칙으로 조절한 직접 계산에 앞선 조건은 5개였다. 채택하지 않았다.

## 확인 뒤의 원인 확률과 확인 때문에 바뀐 확률 중 무엇을 써야 할까

[원인 확률의 변화량을 새로 학습한 R4812](../research/results/rtm-autoresearch-4812-evidence-score.json)는 기존 R4664보다 전체 12개 조건 중 9개에서 오차가 작았다. 그러나 같은 내부 가중치에서 변화량 세 개를 0으로 지운 경우보다 좋은 조건은 4개였다. 직접 계산에는 3개, 관계 쓰기를 끈 대조에는 2개에서만 앞섰다. 새로 쓴 변화량의 이점이 확인되지 않아 채택하지 않았다.

## 예상한 답의 반영률을 낮추면 짧은 변화에도 도움이 될까

[기존 R4540을 다시 평가한 R4852](../research/results/rtm-autoresearch-4852-short-odds.json)에서 세 후보 모두 짧은 변화가 있는 두 조건의 평균 손해가 이득으로 바뀌었다. Qwen R4476에서 첫 확인보다 손해인 구간은 20개 중 11개에서 7개로 줄었다. 통상 환경에서는 이득이 줄었다. 같은 조절을 적용한 고정 갱신이 네 조건 모두 세 후보보다 오차가 작았다. [세부 결과](experience-trust-followup.md#r4852-기존-단기-변화-자료에서-반영률을-조절한-결과)

## 추가 확인이 도착하기 전에 정보가 섞였을까

[공개 자료 재채점](../research/results/rtm-autoresearch-4908-clock-replay.json)에서 기존 계산은 답이 도착하기 전에도 향후 배율을 읽어 혼합식의 반올림 잔차에 영향을 줬다. 새 계산은 도착 전 첫 확인과 정확히 같은 값을 유지한다. 최대 예측 차이는 2.23×10⁻¹⁶ 미만이고 채택 여부는 같았다. [시점별 검증 결과](experience-trust-followup.md#r4908-공개-시험의-도착-전-예측과-시간-순서-재검산)

## 추가 관측이 기억과 어긋날 때 반영률을 더 줄이면 나아질까

[확인을 기다리는 사이에 달라진 답의 확률을 사용한 R4936](../research/results/rtm-autoresearch-4936-corroboration.json)에서 손해 구간 수는 Gemma R4388에서 10개에서 7개로 줄고 Qwen R4476에서는 7개에서 9개로 늘었다. 같은 조절을 적용한 고정 갱신이 네 조건 모두 세 내부 후보보다 정확했다. [기존 이력의 고장과 복귀 분석](experience-trust-followup.md#r4936-추가-관측과-맞지-않는-답의-반영률을-낮춘-결과)

## 같은 시간 계산을 쓴 앞선 개발 시험도 영향이 있었을까

[R4937 재검산](../research/results/rtm-autoresearch-4937-clock-audit.json)에서 R4832의 세 개발 시험과 두 일정, 다섯 학습 순서를 다시 계산했다. 도착 전 예측은 첫 확인과 같았다. R4832와 재채점 결과 전체가 일치했다.

## 두 신뢰도 규칙을 완벽하게 섞으면 손해가 사라질까

[공개 자료에서 정답을 미리 보고 구한 상한](../research/results/rtm-autoresearch-4938-trust-envelope.json)에서 매 요청마다 유리한 규칙을 선택해도 세 후보 모두 짧은 고장의 두 일정에서 손해였다. Qwen R4476에서는 시점 이동 미경험 도구에서도 손해가 남았다. [두 규칙만 섞을 때의 한계](experience-trust-followup.md#r4938-두-규칙을-최적으로-섞어도-피할-수-없는-손해)는 다른 예측을 허용하는 구조에는 적용되지 않는다.

## 실제로 전달 오류가 확인된 경우에만 반영하면 어떨까

[R4939 개발 진단](../research/results/rtm-autoresearch-4939-rollback-window.json)에서 Qwen R4476의 손해 구간은 7개에서 4개로 줄었다. 네 조건 평균 이득은 커졌지만 여전히 같은 선택을 적용한 고정 갱신의 평균보다 작았다. [구간별 상한과 단순 대조](experience-trust-followup.md#r4939-첫-판단으로-복귀할-기회를-주는-시점과-실제-복귀-규칙)

## 전달 오류를 고친 효과와 내부 기억의 기여를 구분할 수 있을까

[공개 자료에서 주 시험과 보조 시험을 함께 재생한 결과](../research/results/rtm-autoresearch-4940-archive-comparisons.json)에서 동시 하한이 양수인 여섯 비교는 모두 첫 확인과 비교한 것이었다. 같은 방식으로 전달 오류를 고친 직접 계산, 관계 제거 또는 고정 규칙을 앞선다는 근거는 부족했다. [비교 대상과 효과 크기](experience-trust-followup.md#r4940-공개-자료에서-양수인-여섯-비교의-대상)

## 여러 예측을 섞을 때 내부 기억의 비중은 얼마나 됐을까

[기존 자료에 대한 교차 검증 R4960](../research/results/rtm-autoresearch-4960-mixture-score.json)에서 Qwen 두 후보와 Gemma 한 후보 모두 네 번의 학습에서 내부 판독에 준 가중치가 0이었다. 일곱 공통 예측에 내부 판독을 더해도 이득이 같았다. 네 조건 모두 첫 확인보다 평균 오차는 작았지만 20개 보호 구간 중 7개에서 오차가 커졌다. 한 가지 비율을 모든 이력에 공유한 실험이다. [가중치와 검산](experience-trust-followup.md#r4960-내부-판독을-선택한-조합은-없었다)

## 비율만 바꿔서 두 종류의 고장에 모두 대처할 수 있을까

[공개 자료의 고정 비율 검산 R4961](../research/results/rtm-autoresearch-4961-guard-directions.json)에서 넷째 일정의 두 고장 구간은 서로 다른 처리가 필요했다. 기존 열 예측 중 첫 확인 이외의 예측에 조금이라도 비중을 두는 모든 고정 조합에서 둘 중 적어도 하나는 손해였다. 환경을 미리 알고 각각 다른 비율을 허용하면 두 환경 모두 보호 구간을 동시에 개선하는 조합이 있었다. 이 결과는 공개한 이력과 지정한 예측에 한정된다. [계산 근거](experience-trust-followup.md#r4961-넷째-일정의-두-고장-구간이-요구하는-비율이-다르다)

## 고장 쪽으로 기우는 증거가 들어오면 무시해야 할까

[R4962의 개발 분석](../research/results/rtm-autoresearch-4962-fault-gate.json)에서 추가 확인이 규칙 변경보다 고장 가설을 더 지지할 때 첫 판단으로 돌아가면 넷째 일정에서 짧은 고장에 따른 손해가 사라졌다. 같은 세 후보 모두 통상 고장에서는 손해가 커졌다. [두 구간 비교와 주의점](experience-trust-followup.md#r4962-고장-근거가-강해지면-일단-무시한-결과)

## 특정 반복을 빼도 같은 결론이 나올까

[한 묶음씩 뺀 R4963](../research/results/rtm-autoresearch-4963-guard-repeats.json)에서 고정 비율의 한계는 네 번 중 세 번 확인됐다. 두 고장 구간만으로 같은 결론이 나온 건 두 번이었다. 전달 오류와 고장 근거를 조합한 16개 반영 정책에서 전체 성능과 구간 보호 조건을 모두 충족한 경우는 없었다. [세부 결과](experience-trust-followup.md#r4963-특정-반복을-빼도-고정-비율의-한계가-남을까)

## 짧은 고장과 긴 고장을 가정해도 같은 방향으로 바뀔 때만 믿으면 어떨까

[기존 자료를 다시 계산한 R4968](../research/results/rtm-autoresearch-4968-duration-score.json)에서 두 필터의 정정 방향이 같을 때만 새 답을 반영했다. Qwen R4476은 네 조건 모두에서 직접 계산과 관계 쓰기 제거보다 평균 오차가 작았지만 같은 제한의 고정 갱신 F에는 모두 뒤졌다. 손해 구간도 7개에서 8개로 늘었다. 전달 오류까지 확인됐을 때만 반영하면 Gemma는 두 대조를 네 조건에서 앞섰지만 고정 갱신을 앞선 조건은 두 곳이었다. [반복별 민감도와 검산](experience-trust-followup.md#r4968-두-기간-가정의-정정-방향을-비교한-결과)

## 두 가지 정정 방법 중 하나를 고르는 데 내부 기억이 도움이 됐을까

[평가할 반복을 빼고 학습한 R4973](../research/results/rtm-autoresearch-4973-clock-score.json)에서 세 후보 모두 내부 신호가 관계 쓰기 제거보다 네 조건 평균 이득이 컸다. 그러나 전달이 잘못됐는지만 보고 정정 비율을 정했을 때가 더 좋았다. 세 내부 후보 모두 짧은 변화에서 보호 구간 열 곳 전부 손해를 봤다. [방법별 결과](experience-trust-followup.md#r4973-어떤-신호로-정정-기간을-선택해야-할까)

## 새 이력에서 전달 오류가 확인된 경험만 반영하면 더 정확할까

[주 시험 R4920](../research/results/rtm-autoresearch-4920-odds-trial.json)에서 새 요청 65,536건의 평균 Brier 오차는 첫 확인만 쓴 경우 0.16933261에서 Gemma 4 E2B의 내부 RTM을 쓴 경우 0.16930475로 줄었다. 같은 확인 결과에 같은 신뢰도 조절을 적용한 고정 갱신은 0.16930420, 관계 쓰기를 끈 대조는 0.16930358이었다. 작은 차이에서 내부 기억의 우위를 확인할 수 없었다.

[같은 표본의 보조 시험 R4955](../research/results/rtm-autoresearch-4955-correction-trial.json)에서 전달 오류가 드러난 경우에만 정정을 반영하자 세 후보 모두 네 조건에서 주 시험보다 예측 오차가 커졌다. 전달이 정확했다는 확인에도 예측에 유용한 정보가 있었다. 두 시험 모두 세 후보 각각 첫 확인보다 손해인 보호 구간이 20개 중 8개였다. [조건별 판정](../research/results/rtm-autoresearch-4955-joint-check.json) · [절대 오차](../research/results/rtm-autoresearch-4955-absolute-brier.json) · [등록과 결과 비교](experience-trust-followup.md#r4920과-r4955-새-이력에서-검증한-경험의-신뢰도)

## 전달 오류 여부에 따라 반영 비율을 따로 학습하면 어떨까

[기존 이력을 네 번 나눠 평가한 R4978](../research/results/rtm-autoresearch-4978-split-score.json)에서 세 후보 모두 전달 오류 여부를 별도로 주기 전보다 평균 오차가 줄었다. 관계 쓰기를 끈 대조까지 앞선 후보는 Qwen R4388 하나였다. 이 후보도 두 필터 중 어떤 정정을 얼마나 쓸지 답의 확률로 결정한 대조에는 뒤졌다. 모든 후보에서 첫 확인보다 손해인 보호 구간이 20개 중 10개였다. [조건과 검산](experience-trust-followup.md#r4978-전달-오류-여부와-내부-기억을-함께-사용한-결과)

## 비율을 더 잘 학습하면 모든 구간에서 손해를 막을 수 있을까

[R4979의 수학 검사](../research/results/rtm-autoresearch-4979-split-bound.json)에서 R4978의 세 내부 후보 모두 짧은 고장과 통상 고장의 요구가 충돌했다. 전달 오류 여부로 나눠 비율을 다르게 학습해도 같은 판독 신호를 계속 쓰면서 정정을 반영하면 두 구간 중 한 곳에서 첫 확인보다 손해를 봤다. 답의 확률 자체를 쓴 대조만 이 검사에서 판정이 나지 않았다. [적용 범위와 검산](experience-trust-followup.md#r4979-현재-판독기로-정정을-반영할-때-피할-수-없는-손해)

## 20개 구간을 동시에 고려하면 어떤 신호가 남을까

[모든 구간을 함께 푼 R4980](../research/results/rtm-autoresearch-4980-split-game.json)에서 답의 확률 신호도 같은 한계가 있었다. 네 구간을 가중평균하면 가능한 정정 방향이 모두 불리했다. 각 반복을 한 번씩 학습에서 빼고 나머지로 안전한 비율을 학습해도 세 번은 첫 확인을 그대로 유지했고 한 번만 정정을 반영했다. 평가에서 모든 신호가 여섯 구간에서 손해를 봤다. [계산과 적용 범위](experience-trust-followup.md#r4980-보호-구간-전체를-고려한-판정)

## 두 가지 판독을 평균하면서 잃은 정보가 원인이었을까

[두 출력을 따로 사용한 R4985](../research/results/rtm-autoresearch-4985-coordinate-game.json)에서 Qwen R4476은 네 조건 평균에서 직접 계산과 관계 제거를 모두 앞섰다. 하지만 두 출력을 평균한 값을 양쪽에 넣어도 같은 비교를 이겼다. 두 방법 모두 네 평가 중 한 번만 정정했고 첫 확인보다 손해인 구간이 여섯 곳이었다. [모서리별 검산](../research/results/rtm-autoresearch-4985-coordinate-checks.json) · [한계와 조건별 결과](experience-trust-followup.md#r4985-두-출력을-따로-보존한-결과)

## 내부 기억을 여러 번 쓴 뒤 일반 문항 응답은 보존됐을까

[Qwen3.5-0.8B-Base 순차 호출 시험](../research/results/rtm-autoresearch-4853-ordinary-checks.json)에서 ARC-Challenge, MMLU, 네 언어 Belebele 표본 612개 모두 RTM을 사용하기 전후로 마지막 위치의 전체 어휘 점수와 선택지가 같았다. 정답은 두 번 모두 345개였다. 도구 검사가 일반 응답까지 바꾸지 않는지 확인한 결과다. 도구 판단과 일반 생성을 동시에 실행하는 경우나 자유 생성 성능은 확인하지 않았다. [판독 및 예외 복원](experience-trust-followup.md#r4853-일반-문항-612개와-예외-후-복원-결과)

## 새 관측의 도착에 맞춰 정정 방식을 바꾸면 어떨까

[후속 관측 전후를 구분한 R4990](../research/results/rtm-autoresearch-4990-later-game.json)에서 처음으로 이 정책군의 세 내부 후보 모두 기존 네 반복을 합쳤을 때 20개 보호 구간에서 함께 이득을 내는 비율이 존재했다. 같은 변화가 직접 계산과 관계 제거에서도 나타났다. 한 번에 한 반복을 학습에서 제외해 평가하니 두 출력을 보존한 내부 후보의 손해는 2~5개 구간에 남았다. 답의 확률만 쓴 대조의 평균 이득이 세 내부 후보 모두보다 컸다. [계산과 해석](experience-trust-followup.md#r4990-후속-관측-전후를-구분한-결과)

## 다음 관측을 기다린 뒤에만 정정하면 더 안전할까

[정정 시점별 기여와 재학습](../research/results/rtm-autoresearch-4991-later-components.json)에서 후속 관측이 들어온 뒤에만 정정을 허용하자 세 내부 후보 모두 손해 구간이 20개 중 한 곳으로 줄었다. 평균을 두 입력에 넣은 경우에만 세 후보 모두 네 조건에서 직접 계산과 관계 제거를 앞섰다. 세 후보가 공통으로 손해를 본 곳은 통상 환경의 넷째 일정 고장이었다. [평가와 한계](experience-trust-followup.md#r4991-기다린-뒤에만-정정하는-방법의-결과)

## 후속 관측을 기다리는 정책이 다른 이력에서도 통했을까

[다른 65,536건에 고정한 정책을 적용한 R5000](../research/results/rtm-autoresearch-5000-transfer-game.json)에서 세 후보의 손해 구간은 20개 중 6~10개였다. 이전 자료에서 한 곳으로 줄었던 결과가 재현되지 않았다. [같은 함수에서 기억 신호를 바꾼 R5001](../research/results/rtm-autoresearch-5001-fixed-head.json), [기준 정책을 고정한 R5002](../research/results/rtm-autoresearch-5002-anchor-score.json)와 [고정 비율 모방 R5003](../research/results/rtm-autoresearch-5003-imitation-score.json)으로 차이를 분리했다. R5002에서는 여섯 조합 모두 기억 신호를 끈 경우보다 평균 오차가 작았지만, 그중 다섯 조합은 이력에 따라 바꾸지 않는 모방 정책이 더 정확했다. [결과와 해석](experience-trust-followup.md#r5000-다른-이력에서-정정-시점을-검증한-결과)

## 같은 정정 방식으로 두 자료의 손해를 모두 피할 수 있을까

[두 자료의 구간별 한계를 계산한 R5004](../research/results/rtm-autoresearch-5004-joint-bound.json)에서 첫 자료의 20개 구간을 모두 개선하는 정정은 96개 조합 모두에서 가능했다. 두 번째 자료에서는 96개 모두 적어도 한 구간에서 손해가 불가피했다. 두 자료를 동시에 지키는 정정도 없었다. 여기서 정정은 한 번 확인한 예측을 실제로 바꾸는 경우다. 내부 기억과 직접 계산에 공통으로 적용한 두 가지 갱신 방식과 반영 함수에 한정된 결론이다. [판정 근거와 범위](experience-trust-followup.md#r5004-두-자료의-구간별-한계)

## 내부 기억과 직접 계산을 섞으면 충돌이 사라질까

[R5005의 세 구간 검사](../research/results/rtm-autoresearch-5005-shared-conflict.json)에서는 두 번째 자료의 통상 환경에서 규칙 변화와 복귀 구간을 동시에 개선할 방향이 있었다. 변화 시점을 옮기고 기간을 줄인 환경의 변화 구간까지 포함하면 여덟 신호의 정정 방향을 자유롭게 섞어도 적어도 한 구간에서 손해를 봤다. [구간별 계산과 적용 범위](experience-trust-followup.md#r5005-세-구간에서-드러난-정정-방향의-충돌)

## 두 예측의 방향이 다를 때 따로 판단하면 더 안전할까

[서로 다른 기간을 가정한 두 예측의 방향을 구분한 R5014](../research/results/rtm-autoresearch-5014-sign-bound.json)에서 이전의 세 구간 충돌을 풀 방향이 생겼다. 두 자료 40개 구간을 함께 개선할 방향은 여러 신호를 섞을 때만 찾았으며 그 해에는 내부 기억 신호가 없었다. [자료를 서로 바꿔 가며 시험한 R5015](../research/results/rtm-autoresearch-5015-agreement-transfer.json)에서는 Qwen과 Gemma 후보 여섯 조합 모두 손해 구간이 남았다. 첫 방향에서 20개 중 6~10개, 반대 방향에서 10~12개였다. [실험 설계와 비교 수치](experience-trust-followup.md#r5015-자료를-바꿔-학습한-결과)

## 두 자료에서 한 묶음씩 뺀 뒤에도 정정이 도움이 될까

[네 번에 걸쳐 일부 이력을 제외한 R5017](../research/results/rtm-autoresearch-5017-paired-guards.json)에서 Gemma R4388 평균 복제는 같은 방식으로 학습한 직접 계산보다 여덟 조건 모두 예측 오차가 작았다. 그러나 기존 고정 갱신을 확실히 앞선 조건은 두 개였고, 한 번 확인한 경우에 비해 40개 구간 중 14개에서 오차가 커졌다. 이 비교는 기존 표본에서 계산한 이득 범위에 근거한다. [평가 방법과 한계](experience-trust-followup.md#r5017-두-자료에서-한-묶음씩-뺀-결과)

## 내부 신호를 상수로 바꿔도 같은 이득이 남을까

[기존 요청을 정책별로 다시 계산한 R5018](../research/results/rtm-autoresearch-5018-paired-replay.json)에서 Gemma 평균 복제는 직접 계산과 관계를 끈 대조를 여덟 전체 조건 모두에서 앞섰다. 그러나 개별 이력의 내부 판독을 훈련 자료에서 구한 상수로 대체했을 때보다 나은 곳은 네 곳이었다. 여덟 조건 평균으로 상수 대비 Brier 오차가 약 1.18×10⁻¹¹ 줄었다. [이력별 조절의 효과](experience-trust-followup.md#r5018-같은-요청에서-내부-신호를-상수로-대체한-결과)

## 같은 정정 방식에서 비율만 바꿔 고정 갱신을 앞설 수 있을까

[성능 상한을 계산한 R5019](../research/results/rtm-autoresearch-5019-fixed-ceiling.json)에서는 첫 확인보다 40개 보호 구간 어느 곳도 나빠지지 않아야 한다는 조건을 유지했다. 각 분기에서 Qwen, Gemma와 직접 계산 등 모든 신호를 자유롭게 섞고 일정에 따라 계수를 따로 골라도 여덟 조건 중 여섯 곳은 기존 고정 갱신 F의 이득에 도달할 수 없었다. 이 제한은 두 가지 갱신량을 현재 함수로 섞는 경우에 해당한다. [계산과 적용 범위](experience-trust-followup.md#r5019-비율을-바꾸는-것만으로는-넘지-못하는-상한)

## 전체 자료를 보며 고른 비율에는 내부 신호가 꼭 필요했을까

[40개 구간에서 실제로 움직일 수 있는 범위를 계산한 R5016](../research/results/rtm-autoresearch-5016-finite-step.json)에서 추가 판독 없이 답의 확률과 전달 오류 여부만 사용해도 기존의 모든 보호 구간에서 이득이 양수가 되는 정정 비율을 찾았다. 이때 두 기간 가정과 관측 시기 구분은 모든 방법에 공통이다. 적용 가능한 최소 이득은 매우 작고, 동일 자료에 적합한 값이다. [수학적 한계와 해석](experience-trust-followup.md#r5016-공통-신호-두-개로-가능한-정정)

## 원인과 결과의 정정을 분리하면 남은 한계가 사라질까

[여섯 가지 정정을 허용한 R5028](../research/results/rtm-autoresearch-5028-causal-ceiling.json)에서 두 자료의 기존 고정 갱신을 그대로 선택할 수 있게 했다. 공통 정보에 내부 신호를 더한 세 후보 모두 통상 환경의 네 조건에서 보호 기준을 지키면서 고정 갱신에 도달할 수 없었다. 판독과 일정을 자유롭게 섞고 구분할 수 있는 가장 넓은 경우에도 한 조건은 불가능했다. 다른 일곱 조건은 미판정이다. [상한과 행동별 결과](experience-trust-followup.md#r50205028-원인과-결과를-따로-정정할-때의-한계)

## 원인과 결과의 변화 크기를 구분하면 다른 이력에도 통할까

[R5037의 상한](../research/results/rtm-autoresearch-5037-magnitude-ceiling.json)만 보면 앞서 불가능했던 조건들이 미판정으로 바뀌었다. [훈련에서 한 묶음씩 뺀 R5038](../research/results/rtm-autoresearch-5038-branch-step.json)에서 기존 두 정정만 허용하면 40개 중 16~17개 구간에서 손해가 확정됐다. 여섯 정정을 허용하면 6개로 줄었지만, 변화 크기까지 구분하면 다시 8~10개로 늘었다. 내부 기억을 허용해도 실제로 그 신호가 선택되지 않는 경우가 많았다. [계산과 평가표](experience-trust-followup.md#r5038-반영-폭을-늘려-평가한-결과)

## 요청을 하나씩 다시 계산하면 여섯 가지 정정이 얼마나 도움이 됐을까

[186개 정책을 재생한 R5039](../research/results/rtm-autoresearch-5039-branch-replay.json)에서 여섯 정정과 새 이동 폭을 쓰면 손해 구간은 40개 중 6~7개였다. 이 중 Qwen R4388과 Gemma R4388은 두 표현 모두 여덟 전체 조건에서 공통 신호만 준 경우와 동률이었다. 크기 비교를 추가하면 여섯 조합 중 다섯 조합의 평균 이득이 커졌으나 손해 구간 수는 모든 조합에서 늘었다. [결과와 검산](experience-trust-followup.md#r5039-186개-정책을-요청별로-재계산한-결과)

## 이전 기억과 새 판독의 차이를 학습하면 고정 규칙을 앞설까

[정정 비중을 학습한 R5049](../research/results/rtm-autoresearch-5049-gate-fit.json)에서 Qwen R4476은 여덟 조건 모두 직접 계산보다 오차가 작았다. 같은 가중치로 관계 쓰기를 끈 경우보다 나은 곳은 네 곳이었다. Qwen 두 후보와 Gemma 한 후보 모두 각 자료의 고정 규칙에 여덟 번 모두 뒤졌고 첫 확인보다 손해인 구간은 40개 중 17~19개였다. [학습과 비교표](experience-trust-followup.md#r5049-정정-비중을-학습한-결과) · [자료 검산](../research/results/rtm-autoresearch-5048-gate-audit.json)

## 관계 기억을 지우고 다시 쓰면 모델의 판단이 돌아올까

[Qwen3.5-0.8B-Base의 두 후보를 실행한 R5051](../research/results/rtm-autoresearch-5051-gate-live.json)에서 64개 입력 묶음을 각각 시험했다. 128회 모두 관계 쓰기를 끄면 정정 비중이 바뀌었다. 원래 입력을 다시 쓰면 모든 비중이 정확히 돌아왔다. 정답을 보지 않은 연결 검사다. [33개 비교의 요청별 검산 R5050](../research/results/rtm-autoresearch-5050-gate-replay.json)에서도 R5049의 승수와 손해 구간이 재현됐다. [검사 범위와 재현](experience-trust-followup.md#r5051-실제-qwen에서-관계를-지웠다가-복원한-결과)

## 짧은 고장의 손해는 새 근거를 다시 읽기 전에 생겼을까

[손해가 큰 구간에 비중을 둔 R5052](../research/results/rtm-autoresearch-5052-gate-worst.json)는 세 후보의 최악 구간에서 첫 확인보다 늘어난 오차를 46~48% 줄였다. 평균 이득은 13~14% 작아졌다. [시점별 분해 R5053](../research/results/rtm-autoresearch-5053-gate-phase.json)에서는 여섯 조합 모두 손해가 가장 큰 구간에서 새 관측이 오기 전에 손해를 보고 재판독 후 일부 만회했다. [시점별 정정을 고른 R5054](../research/results/rtm-autoresearch-5054-gate-switch.json)에서 손해인 구간은 12~14개로 줄었지만 고정 행동만 고른 대조는 10개였다. [훈련과 결과](experience-trust-followup.md#r5052-가장-큰-손해에-비중을-둔-결과)

## 한 번 더 관측할 때까지 기다리면 손해가 줄어들까

[대기 규칙을 고정한 R5055](../research/results/rtm-autoresearch-5055-gate-wait.json)에서 새 관측이 올 때까지 첫 판단을 유지한 R5052 세 후보 모두 40개 구간 중 손해인 곳이 17개에서 10개로 줄었다. 같은 시간까지 기다린 약화 F도 10개였다. 내부 후보는 약화 F보다 최악의 손해가 작았지만 평균 오차에서 앞선 전체 조건은 여덟 중 한 곳도 없었다. [방법과 비교표](experience-trust-followup.md#r5055-관측-또는-재판독까지-기다린-결과)

## 기다린 뒤의 판단만 학습하면 개선될까

[학습 시점도 제한한 R5056](../research/results/rtm-autoresearch-5056-gate-conditional.json)에서 세 후보 모두 R5055의 같은 대기 규칙보다 여덟 조건 평균 오차와 최대 손해가 작아졌다. 그러나 첫 확인보다 손해를 본 구간은 모두 10개로 그대로였으며, 같은 만큼 기다린 약화 F에 여덟 조건 모두 뒤졌다. [검산과 비교표](experience-trust-followup.md#r5056-대기를-학습에도-적용한-결과)

## 두 규칙을 절반씩 쓰면 내부 기억의 평균 성적을 따라잡을까

[개발 자료의 상수 비율 분석 R5125](../research/results/rtm-autoresearch-5125-gate-envelope.json)에서 원인별 결과 정정과 약화 F를 반반 섞으면 세 후보보다 여덟 전체 조건에서 오차가 작고 최대 손해도 작았다. 반면 R4540의 짧은 규칙 변화 중 경보 일정에서는 어떤 비율도 세 후보를 따라잡지 못했다. [이차식 해와 해석](experience-trust-followup.md#r5125-고정-비율이-내부-후보를-따라잡는-범위)

## 두 규칙이 놓친 구간은 내부 관계 기억 덕분에 개선됐을까

[R5126에서 요청을 다시 계산한 결과](../research/results/rtm-autoresearch-5126-gate-local.json) 세 내부 후보는 두 규칙을 가장 유리하게 섞은 경우보다 각각 5~6개 구간에서 앞섰다. 그중 다른 학습 대조 열 개도 모두 이긴 구간은 없었다. [구간별 비교](experience-trust-followup.md#r5126-고정-비율이-놓친-구간을-분리한-결과)

## 다음 관측 뒤에 두 규칙의 비율만 학습하면 충분할까

[두 정정 사이의 비율을 학습한 R5127](../research/results/rtm-autoresearch-5127-gate-mix.json) 세 후보 모두 앞선 내부 방식보다 평균 오차가 줄었지만 반반 섞은 규칙에는 뒤졌다. [훈련 결과](experience-trust-followup.md#r5127-두-정정의-비율만-학습한-결과)

## 정답을 보고 정정 비중을 정해도 손해가 남을까

[두 행동만 허용한 상한 R5128](../research/results/rtm-autoresearch-5128-gate-oracle.json)에서 R4920의 짧은 고장과 통상 변화 후 복귀 두 일정씩에 손해가 남았다. 첫 확인을 유지하는 선택지도 주면 이론상 피할 수 있었다. 정답과 평가 구간을 아는 선택자가 계산한 상한이다. [상한과 필요한 유지 횟수](experience-trust-followup.md#r5128-두-행동을-강제할-때-생기는-손해)

## 새 관측 뒤에도 처음 판단을 유지할 수 있으면 나아질까

[유지 확률을 추가한 R5129](../research/results/rtm-autoresearch-5129-gate-hold.json)에서 비율만 조절하면 손해를 피할 수 없던 네 구간의 평균 손해가 세 후보 모두 약 8% 감소했다. 네 구간 모두 첫 판단을 계속 유지한 경우보다 오차가 컸다. 여덟 조건 평균 이득은 줄었다. [훈련과 비교표](experience-trust-followup.md#r5129-확인-후에도-유지-비중을-학습한-결과)

## 자기 이력의 기억을 다른 이력의 기억으로 바꾸면 성능이 떨어질까

[기존 두 시험의 기억 교체 결과](../research/results/rtm-autoresearch-5134-gate-replacement.json)에서 Qwen R4476은 통상 환경 두 조건에서 원래 기억이 제거와 교체 양쪽보다 정확했다. 변화 시점과 기간을 바꾸면 두 조건 모두 교체와 제거가 더 정확했다. Qwen R4388은 네 조건 모두 교체가 더 정확했다. 원래 입력을 복원하면 이전 계산이 재현됐다. [교체 대상과 비교 수치](experience-trust-followup.md#r5134-다른-이력으로-두-번째-쓰기를-교체한-결과)

## 새 65536건에서 항상 기다리는 편이 나았을까

[독립 시험 결과](../research/results/rtm-autoresearch-5124-wait-trial.json)에서 Qwen과 Gemma 세 후보는 다음 관측을 기다렸을 때 즉시 반영하는 같은 후보보다 최악의 구간 손해가 49~51% 작았다. 대신 네 조건 모두에서 평균 오차가 더 컸다. 같은 시간만큼 기다린 약화 F를 네 조건 모두 이긴 점은 개발 시험과 달랐다. 직접 계산을 이긴 조건은 후보마다 두 개였고, 같은 모델의 관계 쓰기를 껐을 때보다 나은 조건은 각각 두 개, 두 개, 없었다. 통계적 우위를 확인한 비교는 204개 중 없었다. [결과 해석과 재현](experience-trust-followup.md#r5124-새-시점과-지속-기간에서-대기-정책을-검증한-결과)

## 관계를 반영한 예측을 조금만 섞으면 도움이 될까

[예측 비중의 수학적 상한](../research/results/rtm-autoresearch-5135-gate-strength.json)을 계산했다. R5124에서 Qwen 두 후보는 같은 가중치로 관계 쓰기를 끈 예측에 켠 예측을 어떤 양의 고정 비중으로 섞어도 평균 오차가 증가했다. Gemma에서는 켠 예측을 전부 쓰는 쪽의 평균 오차가 약 4.23×10⁻⁹ 작았다. [환경과 백본에 따라 달라진 방향](experience-trust-followup.md#r5135-관계-쓰기를-살린-예측의-비중과-오차-방향)

## 추가 확인을 일단 조금만 믿으면 평균과 최악의 손해를 함께 개선할까

[한 가지 고정 비율의 허용 범위](../research/results/rtm-autoresearch-5137-gate-damping.json)를 계산했다. R4388 두 후보가 즉시 반영하는 약화 F의 평균 이득을 맞추려면 새 관측 전에도 약 96~98% 이상 반영해야 했다. 최악 손해를 맞추려면 약 55% 이하여야 했다. Qwen R4476은 평균 기준을 맞출 수 없었다. [조건별 경계와 적용 범위](experience-trust-followup.md#r5137-새-관측-전까지-같은-비율을-쓰는-방식의-한계)

## 예상 밖의 답과 전달 오류를 나눠도 즉시 갱신을 앞서지 못한 이유는 무엇일까

[다섯 방식의 417,605개 조합](../research/results/rtm-autoresearch-5138-gate-conditionalgrid.json)을 평가하고 [연속 비율에서도 가능한 범위](../research/results/rtm-autoresearch-5139-gate-continuous.json)를 검증했다. R5124의 세 내부 후보 모두 이 두 단서로 새 관측 전의 반영률만 조절하면 약화 F의 평균 이득과 최악 손해를 동시에 맞출 수 없었다. [계수와 제약별 증명](experience-trust-followup.md#r5138과-r5139-네-조합별-반영률의-한계)

## 이전 세 시험을 같은 기준으로 재학습할 수 있을까

[입력 및 손실 재계산](../research/results/rtm-autoresearch-5144-gate-archive.json)에서 R5124의 4,896개 이득을 재현하고 R4540·R4920과 자료 형식을 대조했다. 세 시험은 이후 모두 개발 자료로 사용한다. [계산과 확인 범위](experience-trust-followup.md#r5144-세-시험의-판독과-손실-검산)

## 다음 관측 뒤 기억의 변화를 읽는 층은 무엇을 개선했을까

[학습한 어댑터](../research/runtime/rtm_phase_trust.py)는 관측 시점과 관계 판독의 변화에 따라 첫 확인을 유지하거나 다섯 가지 정정 중 무엇을 얼마나 쓸지 선택한다. [세 시험 중 한 시험씩 제외하고 학습한 결과](../research/results/rtm-autoresearch-5146-gate-phasefit.json)에서 세 후보가 각각 12개 전체 조건 모두 같은 가중치의 관계 제거보다 나았다. 직접 계산보다 좋은 조건은 8개, 8개, 2개였다. 최악 구간의 손해가 남아 채택하지 않았다. [비교와 재현](experience-trust-followup.md#r5145와-r5146-관측-시점별로-경험을-선택하는-층의-결과)

## 상태가 같은 다른 경험에서도 같은 이득을 얻을까

[상태별 평균과 무작위 교체에 따른 결과](../research/results/rtm-autoresearch-5147-gate-alignment.json)에서 같은 상태의 판독을 무작위로 섞었을 때의 기대 오차보다 원래 내부 판독의 오차가 작은 조건은 10개, 12개, 12개였다. 직접 계산도 세 후보에서 모두 12개였다. [선택한 이력의 기여](experience-trust-followup.md#r5147-상태별-평균과-무작위-교체-결과)

## 직접 계산을 유지하고 내부 기억을 더하면 나아질까

[두 경로를 함께 학습한 결과](../research/results/rtm-autoresearch-5149-gate-pairedfit.json)에서 내부 기억을 더하면 직접 계산만 쓴 경우보다 12개 조건 중 7개, 8개, 2개에서 오차가 작았다. 두 번째 경로에 독립 행렬을 쓴 경우보다 평균 오차가 작은 후보는 없었다. [공동 학습과 대조](experience-trust-followup.md#r5148과-r5149-직접-경로와-내부-경로의-공동-학습)

## 정답을 미리 보고 가장 유리한 행동을 고를 수 있어도 한계가 남을까

[36개 경우의 가능성 분석](../research/results/rtm-autoresearch-5150-gate-capacity.json)에서 R4540과 R5124에는 완화한 기준을 만족하는 행동 분포가 있었다. R4920에서는 단일 내부, 직접, 독립 행렬, 두 경로를 합친 방식 모두 해가 없었다. [원래 손실로 검산](../research/results/rtm-autoresearch-5151-gate-witness.json)한 뒤 [두 기간 가설의 충돌로 상태를 분리](../research/results/rtm-autoresearch-5152-gate-agreement.json)해도 세 내부 후보 모두 불가능했다. [상한 검증 방법과 범위](experience-trust-followup.md#r5150부터-r5152까지-판독-구조가-허용하는-범위)

## 두 관계 신호의 부호를 함께 보면 한계를 넘을까

[R4920에서 두 좌표를 조합한 검사](../research/results/rtm-autoresearch-5154-gate-jointsign.json)에서 내부 세 후보는 여전히 불가능했다. Qwen R4476의 직접 계산과 독립 행렬에서는 부호를 조합하면 정답을 미리 아는 조건에서 해가 있었다. [재검산한 상한과 적용 범위](experience-trust-followup.md#r5153과-r5154-두-신호의-조합을-읽은-결과)

## 약한 관계 신호를 구분하면 실제로 학습할 수 있을까

[두 좌표의 강도를 세 단계로 나눈 검사](../research/results/rtm-autoresearch-5155-gate-ternary.json)에서 R4920의 내부와 직접, 독립 행렬에는 이론상 해가 있었고 관계를 끈 경우에는 없었다. [실제 학습](../research/results/rtm-autoresearch-5156-gate-ternaryfit.json)에서는 Gemma R4388과 Qwen R4476이 12개 중 여덟 조건에서 이전 구조보다 좋아졌다. 약화 F의 평균 이득을 앞선 후보는 없었다. [경계와 비교 결과](experience-trust-followup.md#r5155와-r5156-약한-두-좌표를-구분해-학습한-결과)

## 세 환경에서 같은 기억 사용 규칙이 통할까

[공통 경계와 행동 분포를 적용한 검사](../research/results/rtm-autoresearch-5157-gate-pooled.json)에서 내부 세 후보는 각각 한 시험씩 보면 정답을 아는 경우에 해가 있었다. 세 시험의 72개 기준을 한꺼번에 만족하는 공통 규칙은 없었다. 일부 외부 계산에서는 공통 규칙이 존재했다. 이 결론은 현재 판독 값과 구간을 고정한 경우에만 적용된다. [검산과 판정 범위](experience-trust-followup.md#r5157-세-시험에-같은-기억-사용-규칙을-적용한-결과)

## 두 신호를 합과 차로 읽으면 함께 만족할 수 있을까

[같은 수의 신호 구간을 사용한 검사](../research/results/rtm-autoresearch-5158-gate-rotate.json)에서는 여덟 경로 모두 세 시험에 공통으로 쓸 규칙이 없었다. 변환 전 공통 해가 있던 두 외부 경로도 해가 사라졌다. [방법과 기각한 예측](experience-trust-followup.md#r5158-두-신호를-회전한-결과)

## 확신의 강도에 따라 기억을 다르게 쓰면 더 안전할까

[새 정정 층을 학습한 결과](../research/results/rtm-autoresearch-5159-gate-confidence.json)에서 세 후보 모두 이전 구조보다 평균 오차와 최악의 손해가 커졌다. Gemma는 같은 크기의 직접 계산과 같은 가중치의 관계 제거보다 평균 오차가 작았지만, 기존 약화 F에 뒤졌다. [비교표와 재현 방법](experience-trust-followup.md#r5159-예상한-답의-확률을-네-구간으로-나눈-결과)

## 최악의 고장 구간에서 손해가 언제 커졌을까

[두 학습 결과를 시점과 확률 구간별로 다시 계산](../research/results/rtm-autoresearch-5160-gate-timing.json)했다. 세 후보 모두 최악 구간에서 늘어난 손해 대부분이 후속 관측 전에, 확인한 답을 50% 이상 75% 미만으로 예상했던 경우에 발생했다. 전체 평균에서는 오히려 양 끝 확률 구간에서 손해가 늘었다. [시점별 분해와 한계](experience-trust-followup.md#r5160-최악-구간과-전체-평균에서-추가-손해가-생긴-시점)

## 확신이 다른 경험이 함께 학습하면 손해가 줄어들까

[두 구간의 행동 차이에 벌점을 준 학습](../research/results/rtm-autoresearch-5161-gate-coupled.json)에서는 세 후보 모두 별도로 학습한 R5159보다 평균 오차와 최악 손해가 작았다. 구간을 합친 R5156과 비교하면 평균 오차가 더 작고 최악 손해는 더 컸다. [대조군 비교와 판정](experience-trust-followup.md#r5161-두-확신-구간을-함께-학습한-결과)

## 답이 도착한 직후와 나중에 신뢰도를 달리하면 어떨까

[시점별로 손해를 다시 계산](../research/results/rtm-autoresearch-5162-gate-elapsed.json)하니 가장 취약한 한 고장 구간에서 손해의 95.9~97.8%가 답이 도착한 요청과 다음 요청에 집중됐다. [확신의 강도 대신 두 요청이 지났는지를 학습에 쓴 결과](../research/results/rtm-autoresearch-5163-gate-clockfit.json)에서는 세 후보 모두 R5161보다 평균 오차와 최악의 손해가 줄었다. 약화 F보다 평균 오차가 작은 후보는 없었다. [비교와 검산](experience-trust-followup.md#r5162와-r5163-답이-도착한-뒤의-시간을-구분한-결과)

## 경과 시간을 바꿔 넣어도 성능이 좋아질까

[가중치를 고정하고 시간 정보만 교체](../research/results/rtm-autoresearch-5164-gate-clockswap.json)하니 세 후보 모두 항상 직후라고 알려 준 경우가 실제 시간보다 평균 오차와 최악 손해가 작았다. 반대로 시간을 바꾸면 평균은 더 좋고 최악 손해는 컸다. R5163의 개선이 정확한 시간 판독에서 왔다는 해석은 지지되지 않았다. [대조별 점수](experience-trust-followup.md#r5164-학습한-시계를-고정하거나-뒤집은-결과)

## 시간 정보를 숨기고 같은 표 두 개를 학습하면 어떨까

[두 표에 같은 손실을 절반씩 배정한 대조](../research/results/rtm-autoresearch-5165-gate-notime.json)에서 세 후보 모두 실제 시간으로 학습하고 평가한 R5163보다 평균 오차는 작았고 최악 손해는 더 컸다. 두 표가 학습한 값은 초기값에서 멀어지는 벌점과 Adam의 ε을 두 배로 둔 단일 표와 정확히 같았다. [검산과 해석](experience-trust-followup.md#r5165-시간을-숨긴-두-표와-한-표의-일치)

## 두 시간대로 나누면 세 시험의 기준을 함께 만족시킬 수 있을까

[정답을 미리 보고 공통 규칙을 고른 검사](../research/results/rtm-autoresearch-5166-gate-clockbound.json)에서 이전에 불가능하던 내부 세 후보에 모두 해가 있었다. 직접 계산과 독립 행렬도 가능했고 관계 쓰기를 끄면 불가능했다. 학습이나 독립 시험에서의 우위를 보장하지 않는다. [경계와 검산](experience-trust-followup.md#r5166-두-시간대의-공통-규칙을-검산한-결과)

## 가장 많이 놓친 기준을 중심으로 학습하면 일반화될까

[목표와의 차이를 줄인 학습](../research/results/rtm-autoresearch-5167-gate-margins.json)에서 세 후보 모두 훈련 자료의 최대 미달 폭을 평균 76~79% 줄였다. 그러나 한 시험씩 제외한 평가에서는 세 후보 모두 평균 오차가 증가했다. [학습과 평가의 차이](experience-trust-followup.md#r5167-가장-많이-미달한-조건을-우선해-학습한-결과)

## 훈련에서 기준을 모두 만족시키면 다른 시험에서도 통할까

[두 시험에서 찾은 규칙을 실제 층에 넣고 남은 시험을 평가](../research/results/rtm-autoresearch-5168-gate-transferfit.json)했다. 내부 세 후보의 아홉 분할 모두 훈련 기준 48개를 만족했지만, 제외한 시험의 24개를 전부 만족한 분할은 없었다. Gemma는 직접 계산에 10/12, 관계 쓰기를 끄고 재학습한 대조에는 3/12에서 앞섰다. [분할별 실패와 해석](experience-trust-followup.md#r5168-훈련에서-찾은-해를-다른-시험으로-옮긴-결과)

## 두 환경에서 모두 도움 됐던 기억만 다시 쓰면 어떨까

[216개 상태를 훈련 중 관측 여부와 이득에 따라 분류](../research/results/rtm-autoresearch-5169-gate-support.json)했다. 약화 F 대비 R5168의 평균 순손해는 거의 전부 양쪽 훈련에서 등장한 상태에서 발생했다. 두 훈련 시험에서 모두 유리했던 상태만 학습 규칙을 적용하면 각 후보가 직전보다 11~12개 조건에서 개선됐지만 최악의 손해가 커졌다. [기여와 선택 규칙](experience-trust-followup.md#r5169-이미-겪은-상태와-낯선-상태의-손해)

## 기억을 선택하는 기록과 검증하는 기록을 분리하면 어떨까

[같은 행동 분포에서 신뢰도 검증 자료만 바꾼 실험](../research/results/rtm-autoresearch-5170-gate-crossfit.json)에서 Qwen 두 후보와 Gemma 모두 평균 오차가 줄었다. 별도 검증을 하면 기억을 적용할 상태가 줄었다. 세 후보 모두 약화 F의 평균 이득에는 미달했다. [비교와 층 검산](experience-trust-followup.md#r5170-행동-학습과-신뢰도-검증을-분리한-결과)

## 일부만 믿는 규칙이 정정 크기를 맞춘 대조를 이길까

[두 검증 시험에서 모두 허용한 만큼만 반영](../research/results/rtm-autoresearch-5171-gate-fraction.json)하면 세 후보 모두 R5170의 이진 선택보다 평균 오차가 약간 줄었다. 검증에서 정정 크기를 맞춘 균일 비율보다 평균이 좋은 내부 후보는 Qwen R4476 하나였다. [반영률 계산과 대조](experience-trust-followup.md#r5171-정정-크기를-맞춰-상태별-선택을-평가한-결과)

## 기본 판단을 이긴 경우에만 기억을 적용하면 어떨까

[관측과 시간으로 정한 기본 판단을 관계 기억이 바꾸게 한 시험](../research/results/rtm-autoresearch-5172-gate-override.json)에서 세 내부 후보가 모두 기본 판단과 세부 판단 단독보다 평균 오차가 컸다. 두 검증 시험에서 모두 유리하다고 골랐어도 제외한 시험에서 이득이 보장되지 않았다. [행동 선택과 검산](experience-trust-followup.md#r5172-기본-규칙을-관계-기억으로-교체한-결과)

## 기억을 얼마나 반영할지 정한 기록에서 바로 채택해도 될까

[반영률과 채택에 서로 다른 기록을 사용한 실험](../research/results/rtm-autoresearch-5173-gate-splitselect.json)에서 기억이 기본 판단을 바꾼 상태 수가 절반가량 줄었다. 내부 세 후보 모두 같은 기록을 쓴 경우보다 평균 오차가 줄었지만, 직접 계산과 관측·시간만 쓰는 규칙이 평균에서 앞섰다. [분할별 기여와 검산](experience-trust-followup.md#r5173-반영률과-채택-판단을-분리한-결과)

## 같은 환경에서도 경험을 골라 쓰면 손해가 생길까

[선택에 쓰지 않은 같은 환경의 기록](../research/results/rtm-autoresearch-5174-gate-repeatgap.json)에서는 세 내부 후보 모두 세부 규칙만 쓰면 기본 규칙보다 평균 오차가 작았다. 이전에 기본보다 좋았던 상태만 골라 쓰면 세 후보 모두 오차가 더 컸다. 다른 환경에서는 두 방법 모두 평균 이득이 사라졌다. 직접 계산에서도 관측된 현상이다. [비교 표와 한계](experience-trust-followup.md#r5174-같은-환경과-다른-환경에서-발생한-손해)

## 같은 수의 상태를 무작위로 남겼을 때보다 나을까

[검증 기록 두 곳이 모두 승인한 경우만 기억을 쓴 실험](../research/results/rtm-autoresearch-5175-gate-intersection.json)에서 세 후보 중 둘은 직전 분리 방식보다 평균 오차가 줄었다. 그러나 분리 방식이 승인한 상태에서 같은 수를 무작위로 남긴 기대 점수가 세 후보 모두에서 더 좋았다. [채택 수를 맞춘 비교와 한계](experience-trust-followup.md#r5175-두-번-승인한-경험과-무작위-선택의-비교)

## 새 관측과 재판독 여부에 따라 기억을 선택하면 나아질까

[세 단계에서 각각 판단한 결과](../research/results/rtm-autoresearch-5176-gate-poolphase.json)에서 Gemma만 216개 상태에서 따로 선택할 때보다 평균 오차가 작았다. 재판독한 뒤 관계 신호를 쓰기로 한 결정은 기본 규칙에 비해 내부 세 후보에서 평균 손해였고 직접 계산에서는 이득이었다. [단계별 기여와 적용 범위](experience-trust-followup.md#r5176-세-단계별로-관계-기억을-채택한-결과)

## 새 판독이 처음 신호를 강화했는지 읽으면 어떨까

[처음 신호와 변화량을 곱하는 층](../research/runtime/rtm_reinforcement_trust.py)은 재판독 이후에만 정정한다. 내부 세 후보가 모두 변화량만 읽을 때보다 평균 오차가 작았다. [Qwen R4388](../research/results/rtm-autoresearch-5177-gate-reinforcement.json)이 직접 계산보다 10/12개 조건에서 앞섰지만 같은 가중치 관계 제거와 약화 F에는 각각 6/12개였다. [시험별 이득과 검산](experience-trust-followup.md#r5177-처음-신호와-변화량을-곱한-결과)

## 재판독을 완벽하게 하면 앞선 손해까지 복구할 수 있을까

[정답을 아는 선택기의 시점별 상한](../research/results/rtm-autoresearch-5178-gate-timingbound.json)에서 재판독 전에 약화 F로 고정하면 뒤에 매번 최선의 행동을 골라도 손해가 남은 보호 구간이 여섯 곳이었다. 재판독 전까지 첫 확인을 유지하는 경우에는 같은 한계가 나타나지 않았다. [계산과 적용 범위](experience-trust-followup.md#r5178-정답을-아는-선택기로-계산한-시점별-한계)

## 과거 판독과 최근 판독 중 어느 쪽을 바꾸면 이득이 사라질까

[관측 조건이 비슷한 행에서 판독을 교체](../research/results/rtm-autoresearch-5179-gate-linkswap.json)하면 Qwen R4388의 평균 오차가 과거 판독만 바꿀 때보다 최근 판독만 바꿀 때 더 커졌다. 과거 판독만 바꾸면 세 시험 중 두 곳에서는 오히려 평균 오차가 줄었다. [교체와 복원 결과](experience-trust-followup.md#r5179-과거와-최근-판독을-따로-교체한-결과)

## 첫 판단과 재판독 후의 두 시점에서만 바꿔도 공통 규칙이 있을까

[정답으로 구한 공통 규칙](../research/results/rtm-autoresearch-5180-gate-twostage.json)에서 두 Qwen에는 처음 신호와 변화량의 곱으로 가능한 해가 있었다. 같은 구분을 쓴 Gemma는 중간에도 개입해야 가능했다. 관계 쓰기를 제거하면 세 경우 모두 불가능했지만 직접 계산과 독립 행렬에는 해가 있었다. [수치와 적용 범위](experience-trust-followup.md#r5180-두-시점과-세-시점의-공통-규칙-검사)

## 처음 판단을 보수적으로 바꾸면 손해를 막을 수 있을까

[처음에는 기존 판단에서 출발하고 재판독 뒤 다시 정정하는 층](../research/runtime/rtm_two_stage_trust.py)은 R5177 대비 최악 손해를 약 82~84% 줄였다. 처음 판단을 거의 바꾸지 않게 됐고 약화 F를 앞선 전체 조건은 세 후보 모두 없었다. [제약을 빼거나 결정을 보류한 대조](experience-trust-followup.md#r5181-처음-판단에-보호-조건을-걸고-재판독-후-다시-쓴-결과)

## 상태마다 보류하지 않고 구간의 손해를 함께 제한하면 어떨까

[검증 구간 전체의 손해만 제한](../research/results/rtm-autoresearch-5182-gate-guardpool.json)하자 세 후보 모두 12개 전체 조건에서 상태별 보호보다 평균 오차가 작았다. 같은 가중치에서 관계 쓰기를 끈 경우보다 모두 8개 조건에서 앞섰다. 강한 고정 규칙은 평균으로 이기지 못했고 손해 구간도 남았다. [학습과 대조 결과](experience-trust-followup.md#r5182-상태별-손해를-보호-구간-안에서-합산한-결과)

## 미결로 남은 두 구조도 판정할 수 있을까

[이차원뿔 최적화와 원래 행 검산](../research/results/rtm-autoresearch-5183-gate-coneverify.json)으로 R5180의 미결 두 건을 판정했다. 두 시점 차이 방식은 Qwen R4388에서 공통 규칙이 있었고 Gemma R4388에서는 불가능했다. [기존 판정 대조와 수치 범위](experience-trust-followup.md#r5183-두-미결-구조의-상한과-하한)

## 훈련에서 가장 약한 조건을 강화하면 다른 환경에도 통할까

[세 단계에서 결정하는 층](../research/runtime/rtm_three_stage_trust.py)은 곱 방식의 내부 아홉 분할에서 각각 훈련 기준 48개를 모두 만족했다. [제외한 시험](../research/results/rtm-autoresearch-5184-gate-conetransfer.json)에서는 각 분할이 24개 중 5~14개에 미달했다. 직접 계산보다 앞선 조건이 7~8개였지만 관계 쓰기를 끄고 다시 학습한 대조보다 앞선 조건은 세 후보 모두 두 개였다. [훈련과 전이 비교](experience-trust-followup.md#r5184-훈련의-가장-작은-여유를-최대화한-결과)

## 처음에는 관계 기억을 무시하고 다시 읽은 뒤에만 쓰면 어떨까

[세 단계별로 학습한 두 표를 조합한 실험](../research/results/rtm-autoresearch-5185-gate-phaseablation.json)에서 처음 단계만 관계를 쓰면 세 후보와 세 시험 모두 관계 제거 재학습보다 평균 오차가 컸다. 재판독 이후에만 쓰면 세 단계 모두 쓰는 방식보다 평균 오차가 줄었으나 관계 제거 재학습에는 미달했다. [여덟 조합과 한계](experience-trust-followup.md#r5185-단계별로-관계-신호를-제거한-결과)

## 후속 관측부터 관계를 쓰도록 함께 학습하면 나아질까

[처음 단계의 관계 신호를 막고 훈련한 R5186](../research/results/rtm-autoresearch-5186-gate-maskfit.json)에서 세 후보 중 두 후보의 평균 오차가 전 단계 사용보다 줄었다. 관계 제거 재학습을 이긴 조건은 각 후보에서 12개 중 4개였다. [단계별 비교](experience-trust-followup.md#r5186-관계를-쓸-시점을-정하고-공동-학습한-결과)

## GB10에서 계산 정밀도가 기억 선택을 바꿀까

[R5187의 CUDA 정정 층](../research/results/rtm-autoresearch-5187-gate-rescore.json)에서 FP32는 FP64와 같은 칸을 선택했다. BF16에서는 소수의 선택이 바뀌었고 일부 행동 확률이 크게 달라졌다. [원본과 재현](experience-trust-followup.md#r5187-gb10에서-정정-층의-정밀도를-바꾼-결과)

## 학습한 판단과 강한 기본 규칙을 섞으면 나아질까

[훈련 여유를 남긴 혼합과 고정 절반 혼합](../research/results/rtm-autoresearch-5188-gate-fallback.json)에서 세 후보 모두 평균 오차가 줄었지만 최악의 손해가 커졌다. 특히 Qwen R4388에서 절반 혼합은 직접 계산과 관계 제거 재학습을 평균으로 앞섰으나 약화 F에 미달했다. [비율과 손해](experience-trust-followup.md#r5188-훈련-기준을-지키며-약화-f를-섞은-결과)

## 시험마다 혼합 비율을 최적으로 고르면 해결될까

[전체 비율의 수치 상한](../research/results/rtm-autoresearch-5189-gate-raybound.json)을 구했다. 정답을 알고 시험마다 다른 비율을 허용해도 R5186 주 후보와 약화 F를 하나의 비율로 섞는 방식은 세 후보와 세 환경의 아홉 조합에서 모두 기준에 미달했다. [해당 구간과 한계](experience-trust-followup.md#r5189-공통-혼합-비율의-한계)

## 세 시점의 비율을 따로 고르면 손해를 피할 수 있을까

[시점과 구간별로 최적 비율을 허용한 계산](../research/results/rtm-autoresearch-5190-gate-phasebound.json)에서도 보호 구간 60개 중 Qwen 두 후보는 각각 12개, Gemma는 14개에서 손해를 막을 수 없었다. [남은 손해의 위치](experience-trust-followup.md#r5190-시점별로-허용한-혼합의-한계)

## 관측과 기억에 따라 섞는 비율을 학습하면 나아질까

[상황별 비율을 학습한 R5191](../research/results/rtm-autoresearch-5191-gate-cellfit.json)에서 세 후보 모두 R5188의 제약 혼합보다 평균 오차가 줄었다. Qwen R4388은 직접 계산과 동일 가중치 관계 제거에 각각 8/12로 앞섰지만 약화 F에는 2/12에 그쳤다. 세 후보 모두 최악의 손해가 증가했다. [결과와 수치 오차](experience-trust-followup.md#r5191-관측과-판독-칸에-따라-비율을-학습한-결과)

## 비슷한 상황에서 가져온 다른 기억으로 바꿔도 될까

[과거와 최근 판독을 따로 바꾼 R5192](../research/results/rtm-autoresearch-5192-gate-cellswap.json)에서 Qwen R4388은 과거만 바꾸면 세 시험 중 두 시험에서 오차가 줄었다. Gemma는 한쪽만 바꾸면 세 시험 모두 오차가 늘었으나 양쪽을 함께 바꾸면 한 시험에서 줄었다. [교체와 복구](experience-trust-followup.md#r5192-같은-관측-그룹에서-판독을-교체한-결과)

## 과거와 최근 판독이 맞는 짝이기만 하면 될까

[모든 조합으로 계산한 R5193](../research/results/rtm-autoresearch-5193-gate-pairidentity.json)에서 Gemma의 두 판독을 같은 경험에서 가져오는 이득은 한 시험에서만 양수였다. 올바른 경험을 가져오는 이득은 Gemma 두 시험, Qwen 두 후보는 각각 한 시험에서만 양수였다. [기여 분해와 반증](experience-trust-followup.md#r5193-경험-선택과-짝의-기여를-분리한-결과)

## 새 요청에서 기억을 직접 읽는 편이 훈련 평균보다 좋을까

[훈련 자료만으로 평균 행동을 만든 R5194](../research/results/rtm-autoresearch-5194-gate-cellaverage.json)에서 내부 세 후보와 세 시험의 아홉 조합 모두 요청별 관계 판독을 쓸 때 평균 오차가 더 컸다. 직접 계산도 같은 방향이었다. [단계별 대조](experience-trust-followup.md#r5194-훈련-평균과-요청별-판독을-비교한-결과)

## 실제 판독을 조금만 반영하면 평균 행동을 이길까

[10% 반영과 가능한 최댓값을 비교한 R5195](../research/results/rtm-autoresearch-5195-gate-cellslope.json)에서 내부 아홉 조합 중 세 곳은 10%만 반영하면 개선됐다. 나머지 여섯 곳은 두 단계에 같은 비율을 쓰는 한 양의 비율에서 개선할 수 없었다. [이유와 범위](experience-trust-followup.md#r5195-기억을-반영하는-방향과-크기를-분리한-결과)

## 학습 도중 기억에 따른 예측 변동을 억제하면 나아질까

[분산 벌점을 추가한 R5196](../research/results/rtm-autoresearch-5196-gate-cellvariance.json)에서 세 후보의 평균 오차가 조금 줄었다. 그러나 내부 판독은 세 시험과 세 후보 모두 훈련 평균에 뒤졌다. [훈련 검산과 독립 시험 계획](experience-trust-followup.md#r5196-예측-변동에-벌점을-준-결과)

## 새 이력에서 확인하기 전에 채점기를 검산했는가

[R5197~5264 독립 시험](experience-trust-followup.md#r51975264-시점과-지속-기간이-달라져도-요청별-관계-판독이-훈련-평균을-이길까)에 사용할 실행과 채점 경로를 기존 R5124 자료로 확인했다. 3,312개 점수의 최대 차이는 1.28×10⁻¹⁸ 미만이었다. [사전 검사](experience-trust-followup.md#r5255-채점기와-실제-정정-층의-사전-검사)

## 요청별 기억 판독의 기여를 어떻게 따로 측정하는가

[R5265의 사전 검사](experience-trust-followup.md#r5265-보조-분석의-사전-검사)에서 기존 R5124 이력으로 150개 추정치의 계산을 점검했다. 같은 이력의 두 확인 일정은 함께 재표집한다. 새 독립 시험의 판정은 R5264 기준을 따른다.

## 오류 위치를 모를 때 원인 연결을 되찾을 수 있을까

[R5269의 개발 시험](experience-trust-followup.md#r5269-원인-연결을-알려-주지-않고-판별한-결과)에서 정상 기록만 학습한 조건부 추정기는 첫 판독 때 순환 오류의 53.82%를 고쳤고 정상 연결의 0.83%를 잘못 바꿨다. 오류율 10%를 가정한 연결 정확도 이득은 4.64%포인트였다. 원시 좌표만 사용했다. 내부 관계 판독의 기여와 도구 결과의 예측 성능은 별도 검증 대상이다.

## 같은 이력의 새 판단으로 이전 판단을 교체해야 할까

[R5271의 짝지은 비교](experience-trust-followup.md#r5271-재판독이-있던-이력만-비교한-결과)에서 433개 이력의 첫 판단을 새 판단으로 교체한 순이득 차이는 −0.040%포인트였다. 두 시점의 점수를 평균하면 +0.049%포인트였다. 두 차이 모두 동시 구간에 0을 포함했다. 오류율 1%에서는 네 방식 모두 연결 정확도를 낮췄다.

## 다른 판정기가 동의해야 고치면 정상 기억을 더 잘 보존할까

[R5272의 개발 시험](experience-trust-followup.md#r5272-별도-판정기의-동의와-점수-차이를-요구한-결과)에서 재판독 때 정상 훼손율이 1.22%에서 0.51%로 줄었다. 오류 복구율도 26.17%에서 22.13%로 낮아졌다. 실제로 오류가 1%뿐이라면 이 규칙으로도 재판독에서 손해가 남는다.

## 내부 판독까지 주면 어느 연결이 잘못됐는지 더 잘 찾는가

[R5270의 개발 결과](experience-trust-followup.md#r5270-내부-판독을-추가한-원인-연결-판별-결과)에서 Qwen 두 후보 모두 직접 계산한 판독을 붙인 경우보다 평균 순이득이 컸다. 그러나 원시 좌표만 쓴 경우에 뒤졌다. 재판독 때 정상 훼손율도 두 후보 모두 평균 1%를 초과했다.

## 원인 순서에 민감한 예측만 반영하면 개선되는가

[R5267과 R5268의 개발 진단](experience-trust-followup.md#r5267-현재-쓰기만-복구한-경우와-과거까지-복구한-경우)에서 R4476은 원인 순서를 바로잡을 때 과거와 현재를 함께 복구해야 이득이 났다. 원인 순서에 따라 달라진 부분만 약화 F에 더하면 R4476은 네 전체 조건에서 약화 F를 앞섰지만 동시 하한과 보호 기준은 충족하지 못했다. R4388에서는 오히려 약화 F가 더 좋았다.

## 잘못된 연결을 알려 주지 않아도 도구 예측까지 회복되는가

[R5273의 자동 복구](experience-trust-followup.md#r5273-잘못된-연결을-스스로-고른-후-도구-결과를-예측한-결과)에서 Qwen 내부 두 후보의 평균 오차가 무수정 대비 소폭 감소했다. 네 조건에서 일관된 이득의 양의 동시 하한은 확보하지 못했다. [R5274의 점수 상한](experience-trust-followup.md#r5274-세-순서를-완벽하게-골라도-남는-손해)에서 원래 세 순서만 고르는 방식으로는 두 후보 모두 첫 확인보다 손해를 피할 수 없는 보호 구간이 남았다.

## 정상 경험을 잘못 고치는 비율을 낮출 수 있을까

[R5279 계획](experience-trust-followup.md#r5279-오류가-드문-환경에서는-정상-기록에서-관찰한-점수-차이로-수정-문턱을-정할-수-있을까)은 오류가 1%일 때를 다룬다. 정상 기록에서 보통 얼마나 큰 차이가 생기는지 먼저 재고, 그 차이를 넘을 때만 기존 연결을 바꾼다.

## 독립 시험에서도 매번 관계를 읽는 편이 나았을까

[R5264의 새 요청 65,536건](experience-trust-followup.md#r5264-독립-시험에서-요청별-관계-판독을-검증한-결과)에서 세 후보 모두 첫 확인을 유지했을 때보다 네 조건 모두에서 평균 오차가 작았다. 세 후보 모두 직접 계산과 내부 표의 훈련 평균보다 평균 오차가 컸다. 전달 고장 도중과 복구 후에 공통으로 손해를 봤다.

## 드문 오류를 고칠 때 얻은 것과 잃은 것

[R5279 판정 결과](experience-trust-followup.md#r5279-정상-경험으로-수정-문턱을-정한-결과)에서 두 내부 후보 모두 오류율 1%를 가정한 첫 판독의 평균 순이득이 양수로 바뀌었지만 직접 계산에는 미달했다. [R5280 계획](experience-trust-followup.md#r5280-직접-규칙으로-정정했을-때의-실제-오차를-경험으로-학습하면-고장에-더-잘-대응할까)은 과거의 도구 예측 오차에서 정정의 가치를 학습한다.

## 기억을 조금만 반영하면 나을까

[R5265의 요청별 기여도](experience-trust-followup.md#r5265-요청마다-관계를-다시-읽을-때-추가되는-이득)에서 내부 판독을 10% 반영한 세 후보 중 둘이 자기 훈련 평균보다 뒤졌다. 두 단계에서 쓸 비율을 정답에 맞춰 골라도 세 후보 모두 약화 F보다 평균 오차가 컸다. 표본 오차를 고려하면 우위 가능성을 배제할 수는 없다.

## 잘못된 연결이 잦아진 것을 정답 없이 알아낼 수 있을까

[R5281 계획](experience-trust-followup.md#r5281-이전-이력에서-의심스러운-경험이-얼마나-자주-나타났는지로-수정-기준을-바꿀-수-있을까)은 최근 경험에서 수정을 제안한 빈도로 다음 묶음의 기준을 정한다. 실제 오류율을 판정기에 주지 않는다.

## 수정 제안이 늘고 줄 때 기준을 바꾸면 어떨까

[R5281 결과](experience-trust-followup.md#r5281-수정-제안-빈도로-다음-행동을-고른-결과)에서 오류율이 내려간 직후 두 내부 후보 모두 정상 연결을 과하게 수정했다. 마지막 두 묶음에는 순이득이 양수로 바뀌었다. 고정 기준과 직접 계산을 모두 이기는 일정은 없었다.

## 도구 오차로 정정 반영률을 학습하면 고장에 강해질까

[R5280의 과거 정정 이득 학습](experience-trust-followup.md#r5280-도구-예측-오차에서-반영률을-학습한-결과)에서 Qwen R4476은 첫 확인보다 손해가 난 보호 구간이 없었다. 같은 가중치에서 관계를 끈 대조와 직접 계산도 손해가 없었고 네 조건에서 오차가 더 작았다.

## 원인 순서를 바꿔 얻은 차이가 다른 자료에서도 유용할까

[R5278의 Qwen과 Gemma 비교](experience-trust-followup.md#r5278-원인-순서에-민감한-보정량을-이전한-결과)에서 R4476은 같은 방식의 직접 계산을 네 조건에서 앞섰다. 다른 두 후보에서는 반복되지 않았고 세 후보 모두 동시 하한 기준에 미달했다. [R5282 계획](experience-trust-followup.md#r5282-고장에-대비한-공통-예측에-원인-순서에-민감한-성분을-더하면-이득이-남을까)은 고장에 대비한 공통 예측 위에서 추가 이득을 측정한다.

## R4476 가중치 자체를 다른 백본에 붙이면 어떨까

[R5283–5285 이전 계획](experience-trust-followup.md#r52835285-qwen-r4476에서-보인-원인-연결의-이득이-gemma에도-남을까)에서는 같은 세 순서의 입력과 같은 R4476 가중치를 Gemma에 옮긴다. 직접 계산과 R4388의 두 백본은 고정해 비교한다.

## 고장에 대비한 기준 위에서도 원인 연결이 도움이 될까

[R5282 결합 실험](experience-trust-followup.md#r5282-고장을-고려한-공통-예측에-관계-보정을-더한-결과)에서 R4476은 네 조건에서 공통 예측과 같은 보정의 직접 계산을 앞섰고 보호 구간 손해도 없었다. R5280의 직접 계산에는 두 조건에서만 앞섰고 평균에서 뒤졌다. 관계를 추가한 이득의 동시 구간은 0을 포함했다.

## 내부 판독만 같은 가중치의 쌍선형 계산으로 바꾼다면

[R5286 계획](experience-trust-followup.md#r5286-같은-가중치로-내부-판독을-쌍선형-계산으로-바꿔도-r5282의-이득이-남을까)은 학습한 가중치와 정정 표를 동일하게 고정해 모델 내부 판독이 별도로 필요한지 검사한다.

## 소수 이력 묶음에만 의존하는 이득일까

[R5287 계획](experience-trust-followup.md#r5287-r4476의-네-조건-우세가-소수-이력-묶음에-의존할까)에서 확인 배정 단위인 이력 32개 묶음을 하나씩 제외하고 직접 계산과 쌍선형 계산에 대한 우위가 유지되는지 검사한다.

## 같은 가중치의 쌍선형 대조와 이력 묶음별 점검

[R5286](experience-trust-followup.md#r5286-가중치를-유지하고-내부-판독만-쌍선형-계산으로-교체한-결과)에서 R4476이 네 조건에서 쌍선형 계산보다 오차가 작았지만 동시 구간에 0이 포함됐다. [R5287](experience-trust-followup.md#r5287-이력-묶음을-제외해-우위가-유지되는지-측정한-결과)에서 한 묶음을 제외해도 내부의 우위가 남은 조건은 같은 보정의 직접 계산 대비 4/4, 쌍선형 계산 대비 3/4였다.

## 최근 수정 제안이 적을 때도 오류율을 추정할 수 있을까

[R5288 계획](experience-trust-followup.md#r5288-오류율의-불확실성을-유지하면-정상-기억을-과하게-고치는-일을-줄일-수-있을까)은 두 수정 기준이 남긴 제안을 함께 보고 다음 묶음의 오류율 분포를 갱신한다.

## 오류율 추정이 좋아져도 변화 직후 손해를 볼까

[R5288의 확률 갱신 결과](experience-trust-followup.md#r5288-오류율-분포를-갱신해-수정-기준을-고른-결과)에서 두 후보 모두 네 일정의 평균 연결 정확도가 R5281보다 높아졌지만 오류율 하락 직후 두 묶음의 손해가 더 커졌다. [R5289 계획](experience-trust-followup.md#r5289-과거-관측만으로-선택한-수정-기준이-하락-직후-손해를-피할-수-있을까)은 두 일정의 과거 관측이 동일한 시점에서 손해를 피하기 위한 비용을 구한다.

## 드문 오류에서 손해를 막으려면 얼마나 양보해야 할까

[R5289 상한](experience-trust-followup.md#r5289-같은-과거를-본-뒤-하락-직후-손해를-피하는-데-드는-비용)에서 R4476 내부의 최대 이득은 0.305%p 줄었으나 직접 계산에서는 줄지 않았다. [R5290의 두 백본 비교 계획](experience-trust-followup.md#r5290-고장에-대비한-공통-기준-위에서-r4476의-효과가-두-백본에-모두-남을까)은 같은 이력에 대한 내부 보정 효과를 따로 측정한다.

## 같은 R4476 가중치를 Gemma에 옮겨도 좋아질까

[R5285의 이전 결과](experience-trust-followup.md#r5285-gemma에서-r4476의-세-원인-순서를-비교한-결과)에서 Qwen과 Gemma 모두 R4476이 같은 보정의 직접 계산보다 네 조건에서 앞섰다. 두 백본 모두 동시 구간이 0을 포함했고 보호 구간 네 곳에서 첫 확인보다 손해를 봤다.

## 정답을 보기 전에도 손해를 제한할 수 있을까

[R5291 계획](experience-trust-followup.md#r5291-과거-자료에서-손해를-막는-조건을-학습하면-급격한-오류율-하락에도-안전할까)은 1% 오류에서 손해를 막는 행동 조합을 과거 자료에서 고른 뒤 다음 자료로 옮긴다.

## 과거에 손해가 없던 행동이 다음 경험도 보호할까

[R5291 결과](experience-trust-followup.md#r5291-학습-자료의-손해-제한을-다음-이력으로-옮긴-결과)에서 내부 두 후보 모두 하락 직후 손해를 줄였으나 직접 계산만 두 후보에서 순이득을 냈다. [R5292 계획](experience-trust-followup.md#r5292-가장-강한-학습형-직접-계산에-내부-관계-보정이-추가-이득을-줄까)은 강한 직접 계산을 그대로 두고 내부 판독의 추가 가치를 측정한다.

## 같은 공통 예측 위에서 두 모델의 개선이 일치할까

[R5290의 짝지은 비교](experience-trust-followup.md#r5290-두-백본에서-공통-예측-위에-원인-순서의-차이를-더한-결과)에서 Qwen과 Gemma의 R4476은 같은 보정의 직접 계산에 네 조건 모두 앞섰다. 학습형 직접 계산에는 평균으로 뒤졌고 모든 평균 차이의 동시 구간에 0이 포함됐다.

## 학습형 직접 계산에 내부 기억을 추가하면 얼마나 더 좋아질까

[R5292의 추가 보정](experience-trust-followup.md#r5292-학습형-직접-계산에-내부-판독을-추가한-결과)에서 두 모델 모두 네 조건에서 공통 예측보다 오차가 작았다. 다른 가중치의 직접 보정을 한 번 더 쓰면 내부 기억의 우세가 두 조건으로 줄었다. 동시 구간으로 유의한 이득을 확인하지 못했다.

## 일반 F와 내부 보정을 고정 비율로 섞으면 충분할까

[R5293의 이차식 검증](experience-trust-followup.md#r5293-일반-f와-내부-보정의-고정-비율을-전-구간에서-검사한-결과)에서 두 모델 모두 통상 환경의 최적 비율은 일반 F 100%, 이동 환경의 최적 비율은 R5292 예측 100%였다. 모든 조건을 통과하는 고정 비율은 없었다.

## 관측의 일치 여부에 따라 믿는 정도를 바꾸면 어떨까

[R5294의 과거 자료 전이](experience-trust-followup.md#r5294-과거-관측의-일치-여부로-비율을-학습한-결과)에서 두 모델 모두 평균 오차는 줄었지만 이동 환경의 전달 고장 중과 복구 후에 첫 확인보다 오차가 컸다. 두 모델 모두 손해 구간이 4/20으로 늘었다.

## 학습을 더 하면 관측 24칸으로 충분할까

[R5295의 상한 검산](experience-trust-followup.md#r5295-관측-24칸에서-비율을-자유롭게-골라도-양립할-수-없는-두-조건)에서 정답을 보고 비율을 정해도 통상 환경에서 일반 F를 이기는 조건과 이동 환경 고장 중 첫 확인을 보호하는 조건이 충돌했다. 두 모델에서 같은 한계가 있었다.

## 연속 점수를 쓰면 오류율 하락 직후에도 정상 기억을 지킬까

[R5296의 문턱 선택](experience-trust-followup.md#r5296-연속-점수에서-과거의-훼손과-복구를-함께-고려한-결과)에서 오류율 하락 직후 두 묶음의 R4476 손해는 줄었고 R4388 손해는 늘었다. 첫 묶음에는 두 내부 후보와 두 직접 방식 모두 손해를 봤다.

## 서로 다른 두 판정이 일치해야 기억을 고치면 어떨까

[R5297의 방향 일치 시험](experience-trust-followup.md#r5297-두-판정이-같은-방향을-지지할-때만-정정한-결과)에서 R4388 내부와 R4476 직접 조합은 하락 직후 두 묶음에서 연결 정확도가 0.222%p 개선됐다. 1% 유지에서 두 직접 판정보다 좋은 결과는 통상 환경에만 남았다.

## 혼합 판정은 무엇을 더 잘했을까

[R5298의 기여 분석](experience-trust-followup.md#r5298-현재의-배정과-주입-오류를-적분해-이득을-나눈-결과)에서 통상 환경의 오류율 1% 유지 이득은 정상 기억을 덜 바꾼 덕분이었다. 이동 환경에서는 이득이 없고 두 환경에서 오류 복구 기여가 줄었다.

## 과거 추정 출처가 달라서 혼합 판정이 유리했을까

[R5299의 교차 비교](experience-trust-followup.md#r5299-과거-추정과-현재-판정을-교차한-결과)에서 과거 오류율 추정을 공통으로 써도 두 방식의 차이가 남았다. 현재 판정과 문턱 표의 영향을 분리할 필요가 있다.

## 같은 판정기에서 내부 신호를 지우면 차이가 남을까

[R5300의 판독 제거와 문턱 교환](experience-trust-followup.md#r5300-내부-판독과-수정-문턱을-분리한-결과)에서 오류율 1% 유지 시 내부 판정은 통상 환경에서 여섯 대조 모두에 앞섰다. 이동 환경에서는 하나도 앞서지 못했다. 문턱만 바꿔도 두 방식의 격차가 달라졌다.

## 정상 기록을 잘못 고치는 비율을 과거 자료에서 맞추면 어떨까

[R5301의 복구율 비교](experience-trust-followup.md#r5301-과거의-정상-훼손율을-맞춰-복구율을-비교한-결과)에서 내부 판정은 같은 계열의 직접 계산보다 네 조건 모두 복구율이 높았다. 다른 대조의 복구율은 더 높았고 새 자료에서 정상 기록의 훼손율도 달라졌다.

## 두 판정 중 약한 근거의 순위를 써도 이득이 남을까

[R5302의 순위 결합](experience-trust-followup.md#r5302-원시-조건부와-두-점수의-순위로-정정한-결과)에서 R4388 내부와 원시 조건부를 결합하면 같은 절차의 직접 조합보다 여덟 조건에서 앞섰다. 이동 환경에서는 원시 조건부 단독보다 낮았다.

## 직접 판정 대비 여덟 차이는 얼마나 안정적일까

[R5303의 도구 계열별 재표집](experience-trust-followup.md#r5303-도구-계열별-재표집과-묶음-제외-결과)에서 여덟 차이의 동시 95% 구간 모두 0을 포함했다. 수집 반복을 하나씩 빼면 여섯 조건에서 방향이 바뀔 수 있었다.

## 원인 연결을 잘 고치면 실제 예측도 좋아질까

[R5304의 도구 결과 재생](experience-trust-followup.md#r5304-연결-복구가-실제-도구-결과-예측에-미친-영향)에서 Qwen R4388의 내부 예측기에 내부 정정을 적용하면 직접 정정보다 여덟 조건 모두 오차가 컸다. 원인 연결 정확도의 이득은 이 예측기의 성능으로 이어지지 않았다.

## 정정 뒤 예측기를 바꾸면 결과가 달라질까

[R5305의 두 단계 비교](experience-trust-followup.md#r5305-r4476에서-직접-예측과-보정의-원인-순서를-함께-바꾼-결과)에서 R4476 내부 보정 예측기도 내부 정정이 직접 정정보다 여덟 조합 모두 뒤졌다. 예측기별 오류 유지 기준이 달라 예측기 사이의 절대 성능은 별도로 비교한다.

## 직접 정정 뒤 내부 판독의 이득이 남을까

[R5306의 부분 개입](experience-trust-followup.md#r5306-직접-정정-뒤-두-백본을-비교한-부분-개입-결과)에서는 두 백본 모두 학습형 직접 계산 대비 유의한 우위를 확인하지 못했다. [R5307 재검사](experience-trust-followup.md#r5307-공통-예측기의-원인-입력까지-일관되게-바꾼-재검사)는 원래 순서로 남아 있던 입력도 바꾼다.

## 원인 순서를 모두 고쳐 다시 계산하면 달라질까

[R5307 재검사 결과](experience-trust-followup.md#r5307-원인-순서를-일관되게-바꾼-뒤의-결과)에서 Qwen 내부 정정은 유지보다 여덟 조합 모두 유리했고 직접 정정보다 여덟 조합 모두 불리했다. 공통 정정 뒤 두 백본에서 내부 보정이 직접 계산보다 우수하다는 통계적 근거는 확보하지 못했다.

## 정정한 순서를 항상 믿어야 할까

[R5308 신뢰도 학습](experience-trust-followup.md#r5308-정정한-원인-순서의-신뢰도를-학습한-결과)은 두 백본 모두 여덟 조합에서 순서를 항상 유지하거나 항상 무시할 때보다 오차가 작았다. 강한 직접 계산에도 같은 학습법을 적용하면 절반에서 뒤졌고 평균 우위도 얻지 못했다.

## 정답을 알고 순서를 골라도 한계가 있을까

[R5309 상한](experience-trust-followup.md#r5309-정답을-미리-알아도-순서-신뢰도만으로-넘지-못한-한계)에서 두 백본 모두 통상 환경의 네 조합은 요청마다 정답을 보고 신뢰도를 골라도 최선의 대조에 못 미쳤다. 세 순서에 공통인 예측도 바꿀 필요가 있다.

## 새 관측까지 더 자유롭게 반영하면 개선될까

[R5310의 보정 계수 학습](experience-trust-followup.md#r5310-새-관측과-원인-순서의-기여를-분리한-결과)에서 두 백본 모두 R5308보다 여덟 조합 모두 오차가 커졌고 첫 확인보다 손해를 본 보호 구간이 0개에서 20개로 늘었다.

## 중간 예측기를 빼면 관계 기억이 유리할까

[R5311 결과](experience-trust-followup.md#r5311-제거한-중간-예측기와-남은-입력-효과)는 두 직접 보정에 여덟 조합 모두 앞섰다. 두 백본 모두 관계를 끈 대조보다 평균 오차가 컸고 208개 동시 구간이 모두 0을 포함했다.

## 보정 강도를 과거 이력에서 고르면 어떻게 될까

[R5312의 보류 묶음 검증](experience-trust-followup.md#r5312-보정-강도를-과거-묶음에서-선택한-결과)에서는 네 후보 모두 보정 없이 일반 F를 쓰는 것이 가장 유리했다. 이동 환경에서 고장과 복구 구간의 손해는 남았다.

## 직접 계산보다 앞선 이유가 내부 판독인가

[R5313의 교차 시험](experience-trust-followup.md#r5313-판독-입력과-보정-계수를-따로-교체한-결과)에서는 두 백본, 두 직접 보정 모두 마지막 보정 계수의 기여가 입력의 기여보다 컸다. 같은 계수에서 내부 입력의 우위를 확정한 비교는 0/256이었다.

## 새 관측으로 신뢰도를 조정하면 두 환경에서 모두 좋아질까

[R5314의 학습 결과](experience-trust-followup.md#r5314-관측-확률의-변화를-반영한-신뢰도-표의-결과)에서 두 백본 모두 통상 환경의 평균 오차가 줄었지만 이동 환경에서는 전달 고장 중과 복구 후 모두 손해가 났다.

## 관측 변화 자체가 이득을 주는가

[R5315 교차 시험](experience-trust-followup.md#r5315-관측-변화와-평균-쪽으로-당기는-강도를-따로-바꾼-결과)에서 학습 강도를 맞추면 변화 입력을 추가한 32개 비교 모두 점추정 오차가 커졌다. 동시 구간으로는 차이를 확정하지 못했다.

## 두 환경에서 같은 신뢰도 표를 사용할 수 있을까

[R5316의 수학적 한계](experience-trust-followup.md#r5316-환경을-구분하지-않는-신뢰도-표의-한계)에서는 72칸을 자유롭게 골라도 두 환경의 기준을 함께 달성할 수 없었다. 정답과 환경을 알고 따로 고르면 두 백본이 표를 공유하면서도 각 환경에서 기준을 넘길 수 있었다.

## 원인 후보가 비슷하게 유력하면 관계를 약하게 써야 할까

[Qwen 내부 판독](experience-trust-followup.md#r5317-내부에서-관계-쓰기의-세기를-바꾼-결과)을 바꾸자 예측도 바뀌었다. [도구 오차 비교](experience-trust-followup.md#r5318-내부-조절-뒤의-도구-예측-오차)에서 내부 조절은 같은 비율을 출력에 곱할 때보다 여덟 조합 모두 조금 뒤졌다. 차이의 동시 구간은 모두 0을 포함했다.

## 두 환경에서 모두 통하는 신뢰도 표에는 어떤 관측이 필요할까

[R5322와 R5324](experience-trust-followup.md#r5322와-r5324-경과-시간이-필요한-조합)에서 평가 정답을 보고 신뢰도를 맞추면 경과 시간과 단기 민감도 또는 경과 시간과 원인 순서의 방향을 함께 쓴 표가 96개 기준을 모두 넘었다. 시험한 분할에서 경과 시간을 빼면 불가능했다.

## 가능한 신뢰도 표를 과거 자료에서 학습할 수 있을까

[세분화한 신뢰도 학습](experience-trust-followup.md#r5323-과거-자료로-학습한-세분화된-신뢰도의-성능)에서 두 백본 모두 첫 확인보다 여덟 조합의 평균 오차가 작았다. 이동 환경에서 고장과 복구 후 손해가 남았고 학습한 두 직접 보정에 평균으로 뒤졌다.

## 과거의 최악 구간을 보호하면 새 고장까지 보호할 수 있을까

[집단별 최소 이득을 높인 학습](experience-trust-followup.md#r5325-과거의-최악-구간을-보호한-학습-결과)에서 Qwen의 복구 후 손해는 사라졌으나 두 백본 모두 이전 576칸 표보다 이동 환경의 고장 중 손해가 커졌다.

## 같은 비율을 쓰는 다섯 대조를 내부 판독이 모두 앞설 수 있을까

[평가 자료를 이용한 수학적 진단](experience-trust-followup.md#r5326-신뢰도가-같을-때-내부-보정-우위의-수학적-한계)에서는 176개 기준을 동시에 넘는 표가 있었다. 기준 전체의 최소 여유를 최대화해도 Brier 단위로 1.312×10⁻⁷ 이하였다.

## 고장 중의 손해는 언제 커졌을까

[시점과 단기 민감도에 따른 비교](experience-trust-followup.md#r5327-고장-중-손해가-늘어난-요청)에서 이전보다 오차가 늘어난 가장 큰 항은 확인 결과를 받은 뒤 여덟 간격 미만이고 단기 민감도가 높은 요청이었다.

## 내부 조절의 결과가 Gemma에서도 재현될까

[두 모델의 이전 시험](experience-trust-followup.md#r5320과-r5321-두-백본에서-관계-쓰기의-세기를-바꾼-결과)에서 Qwen과 Gemma 모두 내부에서 관계를 약하게 쓰면 출력에 같은 비율을 곱할 때보다 여덟 조합에서 오차가 조금 더 컸다. 차이의 동시 구간은 모두 0을 포함했다.

## 짧은 고장에 민감한 초기 요청에서만 순서를 참고하면 어떨까

[초기 요청의 신뢰도 표를 바꾼 시험](experience-trust-followup.md#r5328-단기-민감도가-큰-초기-요청만-바꾼-결과)에서 두 백본 모두 고장 중 손해는 줄고 복구 후 손해는 늘었다. 두 학습형 직접 보정에 평균으로 뒤졌다.

## 원인 순서의 영향만 따로 학습하면 어떨까

[보정 세기를 분리한 실험](experience-trust-followup.md#r5329-공통-예측과-원인-순서-보정의-세기를-분리한-결과)에서 보호 구간 손해가 Qwen 0개, Gemma 2개였다. 내부 후보는 같은 비율의 R4476 직접 보정에는 모든 조합에서 앞섰고 일반 F에는 평균으로 뒤졌다.

## 순서별 보정만 바꾸면 충분할까

[확률 경계를 포함한 상한 계산](experience-trust-followup.md#r5330-공통-예측을-고정한-보정으로-달성할-수-없는-조건)에서 정답을 보고 요청마다 비율을 −4에서 4까지 골라도 두 모델 모두 통상 환경의 네 조합에서 일반 F를 따라잡을 수 없었다.

## 공통 예측과 원인 순서를 함께 조절하면 환경 변화도 견딜까

[두 계수를 함께 학습한 결과](experience-trust-followup.md#r5331-공통-예측과-순서-보정을-분리해-함께-학습한-결과)에서 Qwen과 Gemma 모두 통상 환경의 네 조합에서 R5329보다 오차가 작았다. 고장 시점과 기간을 바꾼 환경의 네 조합에서는 오차가 컸다.

## 추가 확인이 단기 고장에 대한 판단을 바꿀까

[기간 가정의 사후 확률 검산](experience-trust-followup.md#r53325339-추가-확인으로-단기-고장-가중치가-달라진-결과)에서 과거와 평가 이력 2,048개 중 2,044개는 적어도 한 경로에서 판단이 달라졌다. 발생 가능성이 낮은 응답 경로도 포함하며 실제 성능은 별도 채점한다.

## 확인한 결과에 따라 고장 기간의 가중치도 바꾸면 나을까

[두 기간을 섞는 방식의 비교](experience-trust-followup.md#r5340-기간-가중치를-다시-계산한-직접-정정-결과)에서 가중치를 그대로 둔 경우와 비교하면 통상 환경은 두 일정 모두 개선됐고 이동 환경은 두 일정 모두 악화됐다. 약화 F와 비교하면 네 조건 모두 뒤졌다.

## 고장 기간을 다시 추정해 내부 기억과 결합한 결과

[Qwen과 Gemma에 같은 갱신을 넣은 결과](experience-trust-followup.md#r5341-기간-판단을-내부-보정에-반영한-결과)에서 두 모델 모두 이동 환경의 고장 중 손해는 줄고 복구 후 손해는 늘었다. 전체 오차는 R5331보다 여덟 조건 모두에서 컸다.

## 두 기간 가정에 맞춰 정정 폭을 제한하면 손해가 사라질까

[기대 오차의 구간과 실제 성능](experience-trust-followup.md#r5342-두-기간을-고려해-정정-폭을-제한한-결과)에서 이동 환경 복구 후의 손해가 사라졌고 통상 환경 고장 중에 새 손해가 생겼다. 두 백본 모두 손해 구간은 여전히 8/40이었다.

## 추가 확인과 기간 가정 변경이 각각 얼마나 기여했을까

[두 변화의 기여를 분리한 결과](experience-trust-followup.md#r5343-고장-기간-변경과-추가-확인의-기여를-분리한-결과)에서 통상 환경에서는 추가 확인의 기여가 더 컸다. 이동 환경에서는 기간 가정 변경의 평균 기여가 더 컸으나 두 기여의 차이에 대한 동시 구간은 0을 포함했다.

## 새 관측 뒤에만 정정을 제한하면 나아질까

[관측 전후를 맞바꾼 실험](experience-trust-followup.md#r5344-새-관측이-도착한-뒤에만-정정을-제한한-결과)에서 이동 환경의 복구 후 평균이 양수로 돌아섰지만 넷째 일정에서는 손해가 남았다. 두 백본 모두 첫 확인에 뒤진 구간 수가 8개에서 10개로 늘었다.

## 새 관측 전후의 선택 확률만 조절하면 충분할까

[두 정책의 무작위 선택 한계](experience-trust-followup.md#r5345-정정-제한-시점을-무작위로-선택할-때의-한계)에서 R5341과 R5342의 선택 확률을 정답에 맞춰도 두 모델 모두 전달 고장 중 손해를 피하지 못했다.

## 두 예측 사이를 연속으로 조절하면 한계가 풀릴까

[시점별 연속 혼합의 한계](experience-trust-followup.md#r5346-두-예측을-연속으로-섞는-방식의-상한)는 16개 조합 모두에서 음수였다. 매 요청의 정답을 보고 고른 상한은 16개에서 양수였다. 관측만으로 그 선택을 학습할 수 있는지는 별도의 문제다.

## 기간과 확인의 영향을 따로 학습할 수 있을까

[과거 이력에 맞춘 네 계수](experience-trust-followup.md#r5347-기간-가정과-확인-효과를-분리해-학습한-결과)에서 Qwen 내부가 학습한 288개 관측 조합 중 95개는 기간 변경량과 추가 확인 효과의 변화에 서로 다른 값을 썼다. 이는 학습 단계의 결과다.

## 분리한 두 신뢰도를 Gemma로 옮겨도 유효할까

[두 모델의 평가 결과](experience-trust-followup.md#r5348-두-기간-효과를-따로-학습한-뒤-두-모델에서-평가한-결과)에서 이동 환경은 네 조건 모두 R5341과 두 고정 규칙을 앞섰다. 통상 환경에서 오차가 커졌고 추가 관계 판독의 고유한 이득은 확인되지 않았다.

## 같은 버전에서 이미 끝난 이력은 다음 이력에도 유용할까

[이력 사이의 근거 누적](experience-trust-followup.md#r5349-이전에-끝난-이력의-기간-근거를-유지한-결과)에서 통상 환경에서는 초기화보다 나았지만 이동 환경에서는 평균 이득이 남지 않았다. 가상의 순서로 재생한 관측 예측 검사다.

## 과거 예측 성적을 보고 기억 방식을 선택하면 나을까

[예측 성적을 반영한 가중 평균](experience-trust-followup.md#r5350-과거-예측-성적으로-기억-방식을-조절한-결과)은 약화 누적에 비해 이동 환경에서 개선됐으나 통상 환경에서는 뒤졌다. 이동 환경에서 초기화보다 우수한지는 확인하지 못했다.

## 과거 이력의 도움은 도구 성공 예측에도 이어질까

[추가 확인을 쌍마다 한 번 배정한 결과](experience-trust-followup.md#r5351-이전-이력을-참고해-도구-성공을-예측한-결과) 과거 성적에 따라 기억 방식을 조절하면 통상 환경에서 초기화보다 평균 오차가 줄었다. 이동 환경에서는 늘었고 두 환경 모두 초기화 대비 동시 구간이 0을 포함했다.

## 과거 이력으로 내부 보정을 켜고 끄면 손해를 줄일 수 있을까

[두 모델의 선택 실험](experience-trust-followup.md#r5352-완료된-이력으로-내부-보정을-선택한-결과)에서 항상 R5348을 쓸 때보다 첫 확인에 뒤진 구간이 각각 12개에서 4개로 줄었다. 관계 보정을 제거해도 4개였다. 이동 환경 평균은 항상 R5348을 쓰는 편이 더 좋았다.

## 같은 도구의 경험을 써야 보정 시점을 잘 고를까

[시점과 총횟수를 맞춘 교환](experience-trust-followup.md#r5353-도구-사이에서-보정-결정을-교환한-결과)에서 같은 도구의 기록이 통상 환경 8조건에서 유리했지만 이동 환경 8조건에서는 불리했다. 관계 보정을 제거했을 때보다 같은 도구 기록의 상대 효과는 16조건 모두에서 더 좋았다. 네 반복의 방향은 일정하지 않았다.

## 과거 경험으로 추가 확인 대상을 고르면 얼마나 바뀔까

[요청 직전까지의 근거를 복원](experience-trust-followup.md#r53545357-추가-확인을-요청할-이력을-다시-선택한-결과)하니 과거 성적을 반영한 배정은 매번 초기화한 배정과 131,072쌍 중 345쌍에서 달랐다. 같은 이력을 여러 번 짝지은 모의 재생이다.

## 과거 성적으로 확인할 이력을 바꾸면 도구 예측도 나아질까

[두 이력을 모두 채점한 결과](experience-trust-followup.md#r5358-추가-확인-대상을-바꾼-뒤-쌍의-양쪽을-채점한-결과) 과거 성적을 반영해 확인 대상을 고르면 16조건 모두 표준 고정 배정보다 평균 오차가 컸다. 배정 차이의 동시 구간은 모두 0을 포함했다.

## 두 가설을 구분하는 질문을 고르면 얼마나 달라질까

[기간 가정의 예상 불확실성 감소](experience-trust-followup.md#r5359-기간-가정을-구분할-확인-대상을-고른-결과)를 최대화하면 표준 고정 오류 확률을 쓸 때와 41.34%에서 선택이 달랐다. 이 수치는 확인 대상의 변화율이다.

## 원인 가설을 구분하는 질문이 실제 성공 예측에도 도움이 될까

[여덟 배정의 비교](experience-trust-followup.md#r5360-두-기간-가정을-구분하는-배정으로-실제-예측을-채점한-결과)에서 정보 가치 기준은 기존 표준 오류 확률 기준보다 16조건 모두에서 평균 오차가 작았다. 과거 기록을 초기화하거나 두 오류 확률의 차이만 사용하면 16조건 모두에서 더 나았다. 세 비교의 동시 구간은 0을 포함했다.

## 마지막 검사 뒤에도 일반 관측이 남아 있을까

[후속 기록 검산 실패](experience-trust-followup.md#r5361-검사-시점과-일반-관측을-혼동한-검산-실패)는 여덟 번째 검사 뒤에 남은 일반 관측을 무시한 데서 발생했다. 이 실행은 성능 판정에서 제외했다.

## 추가 확인 뒤 들어오는 관측도 더 잘 예측할까

[답변이 도착한 뒤의 관측](experience-trust-followup.md#r5362-일반-관측을-포함한-후속-기록의-로그-점수)에서는 이동 환경의 두 일정 모두에서 정보 가치 배정이 무작위보다 좋았다. 통상 환경에서는 두 가정의 오류 확률 차이만 쓴 배정에 뒤졌다.

## 기존 방식을 고정 비율로 섞을 때의 한계

[144개 조합의 평균 상한](experience-trust-followup.md#r5363-하나의-보호-구간으로-구한-고정-확률-선택의-상한)을 계산했다. 이동 환경의 특정 전달 고장 구간 하나만 보호해도 고정 확률 선택으로 가장 좋은 단일 대조의 전체 평균에 도달하지 못했다. 비교 대상 자체도 이 보호 구간에 손해가 있었다.

## 고장 기간에 관한 판단이 바뀔 때 예측도 바꿀까

[현재 요청까지의 근거에 따른 전환](experience-trust-followup.md#r5364-고장-기간-가설에-따라-내부-예측을-선택한-결과)은 약화 F를 계속 쓴 경우보다 이동 환경의 전달 고장 손해를 줄이지 못했다. 반대 선택은 보호 구간에 손해가 없었지만 통상 환경 평균이 낮았다.

## 같은 비율로 사용해도 시점에 따라 달라질까

[사용량을 맞춘 대조](experience-trust-followup.md#r5365-내부-예측-사용량을-맞추고-선택-시점만-비교한-결과)에서 단기 우세 시 내부 예측을 쓰는 선택은 통상 환경 8조건에서 유리하고 이동 환경 8조건에서 불리했다. 손해 구간 수는 두 백본 모두 무작위와 같았다.

## 두 가지 사용 확률만으로 고장 구간을 보호할 수 있을까

[보호 조건을 모두 만족하는 두 확률의 상한](experience-trust-followup.md#r5366-두-가지-사용-확률로-달성할-수-있는-평균-이득)에서 하나의 확률만 쓸 때보다 평균은 개선됐다. 정답에 맞춰 조절해도 두 모델 모두 단일 대조 목표에 못 미쳤다. 예측 확률을 직접 섞는 경우는 이 상한에 포함되지 않는다.

## 기존 기억을 얼마나 반영할까

[내부 예측을 일부만 섞은 결과](experience-trust-followup.md#r5367-한-요청에서-두-예측을-섞은-결과)는 두 예측 중 하나를 무작위로 쓰는 방법보다 좋았다. 같은 혼합에서 관계 보정을 제거해도 차이가 뚜렷하지 않았다.

## 신뢰 비율만으로 해결할 수 있는 범위

[모든 비율의 상한](experience-trust-followup.md#r5368-고장-기간에-따라-두-예측을-섞을-때의-상한)을 계산했다. 두 모델 모두 보호 조건을 유지하면서 가장 높은 단일 대조 평균을 넘기려면 지금의 두 비율 외에도 바꿔야 할 것이 있다.

## 학습할 때와 평가할 때 같은 기록을 확인했을까

[과거 학습 자료의 확인 대상](experience-trust-followup.md#r53695372-과거-이력에서-두-기간-가정에-따라-확인할-기록을-고른-결과)은 두 가설이 갈리는 쪽을 우선하면 통상 환경에서 약 30%, 이동 환경에서 약 31% 달라졌다.

## 확인 대상에 맞춰 다시 학습한 효과

[같은 예측과 정답으로 신뢰도를 다시 학습](experience-trust-followup.md#r5373-확인-대상에-맞춰-학습한-신뢰도-표)했다. 내부 보정의 24칸 중 6칸에서 신뢰도가 0.01 넘게 변했고 새 배정에서 네 방식의 가중 학습 오차가 모두 커졌다.

## 학습과 평가에서 추가 확인 대상을 같은 기준으로 고른 효과

[기존 혼합을 다시 학습한 결과](experience-trust-followup.md#r5374-확인할-기록을-고르는-규칙을-학습과-평가에서-맞춘-결과)는 Qwen 8조건과 Gemma 4조건에서 나아졌다. 양쪽 모두 두 번째 직접 보정의 평균에는 뒤졌다.

## 재학습이 내부 관계에 준 이득

[같은 표로 관계 보정만 제거해 비교한 결과](experience-trust-followup.md#r5375-재학습-전후-내부-관계의-기여-변화)는 Qwen과 Gemma의 방향이 달랐고 두 모델 모두 변화의 동시 구간에 0이 포함됐다.

## 경험이 적을 때 전체 신뢰도에 의존하는 정도

[학습 기록을 네 묶음으로 나눠 검증](experience-trust-followup.md#r5376-네-묶음에서-선택한-전체-경험의-반영-강도)하니 네 방식 모두 단일 신뢰도를 골랐다. 한 묶음의 영향이 커서 나머지 세 묶음만 합치면 이득의 부호가 바뀌었다.

## 하나의 신뢰도를 두 모델에 적용한 결과

[과거 기록에서 선택한 단일 신뢰도](experience-trust-followup.md#r5377-하나의-신뢰도를-적용한-두-모델의-결과)는 이전 혼합보다 16조건 전부에서 악화됐다. 같은 단일 신뢰도를 쓴 직접 보정과 비교하면 두 백본의 평균은 소폭 앞섰다.

## 신뢰도를 바꿀 때 어느 정도의 개선이 가능할까

[두 기간 가정과 24개 상황별로 조절한 상한](experience-trust-followup.md#r5378-보호-조건을-지키며-상황별-신뢰도를-조절할-때의-상한)은 두 모델 모두에서 같은 자유도의 두 직접 보정 상한을 소폭 넘었다. 평가 정답에 맞춘 수치이며 학습으로 재현하지 못했다.

## 같은 표로 두 모델이 각각 앞설 가능성

[공통 표의 작은 쪽 이득을 최대화](experience-trust-followup.md#r5379-같은-표로-두-모델이-동시에-앞설-수-있는-여유)하면 두 모델 모두 같은 범위의 최적 직접 보정을 넘는 해가 있었다. 최대 여유는 Brier 오차 약 1.04×10⁻⁸로 작고, 평가 정답에 의존했다.

## 평가 정답을 빼고 과거 기록에서 다시 계산한 계수

[학습 자료의 두 기간 가정과 24칸별 통계](experience-trust-followup.md#r5380-과거-학습-기록으로-복원한-오차-계수)를 검산했다. 하나로 합친 신뢰도보다 24칸을 쓴 경우의 학습 오차가 네 방식 모두 작았다.

## 과거 이력으로 두 비율을 함께 학습한 결과

[네 묶음에서 보호 구간 손해를 먼저 비교](experience-trust-followup.md#r5381-공통-예측과-원인-순서의-반영률을-함께-학습한-결과)하니 모두 손해가 없어 평균 오차가 정규화 강도를 결정했다. 내부 보정은 정규화를 사용하지 않았다.

## 과거 자료에서 학습한 두 비율의 전이

[같은 PyTorch 모듈을 두 백본에 적용](experience-trust-followup.md#r5382-두-기간의-비율을-과거-이력에서-학습해-적용한-결과)하니 이전 내부 단독보다 16개 조건에서 오차가 작았지만 이전 혼합과 두 번째 직접 보정에는 전체 평균으로 뒤졌다.

## 원인 순서가 바뀔 때 예측 방향도 바뀔 수 있을까

[학습 이력에서 세 예측의 범위를 측정](experience-trust-followup.md#r5383-약화-f가-세-예측의-범위에-들어오는-비중)하니 내부 보정의 74.67%에서 약화 F가 범위 안에 있었다. 이때 순서 편차 제곱의 가중 평균은 범위 밖보다 작았다.

## 범위 안팎에 신뢰도 표를 따로 두면 어떨까

[학습 기록을 나눈 보류 평가](experience-trust-followup.md#r5384-세-예측의-범위-안팎을-나눠-학습한-결과)에서는 내부 보정의 평균 오차가 미분기와 반대 분기보다 작았다. 신뢰도를 별도 학습한 공통 예측에서는 미분기가 나았다.

## 범위별 신뢰도를 두 모델에 적용한 결과

[같은 분기 규칙으로 학습한 두 직접 보정](experience-trust-followup.md#r5385-범위에-따라-두-표를-사용한-두-모델의-결과)에는 16조건에서 앞섰지만 기존 혼합에는 평균으로 뒤졌다. 미분기에 비해 통상 환경은 개선되고 고장 양상을 바꾼 환경은 악화됐다.

## 앞선 확인에서 받은 답을 다음 쌍에 쓰는 효과

[다음 확인의 전달 오류를 예측](experience-trust-followup.md#r5386-선택된-확인의-답으로-다음-전달-오류를-예측한-결과)할 때 초기화보다 통상 환경에서 평균 오차가 작고 이동 환경에서는 컸다. 28개 동시 구간 모두 0을 포함했다.

## 앞선 답이 다음 쌍의 신뢰도를 얼마나 바꾸는가

[답을 확인한 뒤의 단기 가정 확률](experience-trust-followup.md#r5387-선택된-답에-따른-사전-확률의-변화)은 일반 관측과 첫 확인을 모두 썼을 때보다 초기값 근처에 머물렀다.

## 이전에 확인한 답의 예측 가치

[과거 확인 답을 누적한 결과](experience-trust-followup.md#r5388-확인한-답을-누적해-도구-성공을-예측한-결과)는 매번 초기화할 때와 거의 같았다. 고장 양상이 바뀌면 초기화가 8조건 모두에서 앞섰다.

## 확인 답을 사용할 수 있는 시간

[남은 요청을 고려한 배정](experience-trust-followup.md#r5389-남은-요청-수에-따라-확인-대상을-바꾼-결과)에서 답을 활용할 수 있는 요청 수가 평균 12.96에서 14.14로 늘었다. 확인 횟수는 같다.

## 확인 배정과 예측 방식을 함께 비교한 결과

[다섯 배정과 열두 예측 방식](experience-trust-followup.md#r5390-확인-대상과-예측-방식을-교차해-채점한-결과)을 비교했다. 남은 요청 수를 반영하자 기존 배정에 비해 통상 환경은 나아지고 고장 양상을 바꾼 환경은 악화됐다. 평균은 두 백본 모두 낮아졌다.

## 남은 시간과 가설 차이로 가능한 최선의 배정

[두 기준이 엇갈릴 때마다 정답을 보고 고른 상한](experience-trust-followup.md#r5391-두-기준이-모두-앞서는-이력을-우선할-때의-상한)도 두 백본 모두 목표에 미달했다. 모든 쌍의 선택을 풀면 상한이 목표를 넘는다.

## 이미 저장한 기록에 대한 의심

[오류 확률과 불확실성을 함께 고려한 상한](experience-trust-followup.md#r5392-오류-가능성과-불확실성에-따라-우선순위를-뒤집을-수-있는-경우)은 목표를 넘었다. 실제로 어느 쪽을 확인할지 결정하려면 관측만으로 이득을 예측해야 한다.

## 과거에 효과가 있었던 확인에서 배운 배정

[이력 쌍에서 확인의 가치 차이를 학습](experience-trust-followup.md#r5393-과거-이득으로-학습한-추가-확인-배정)하자 기존 배정에서 38.51%가 바뀌었다. 평가 이력의 확인 답과 성공값은 배정에 쓰지 않았다.

## 과거의 확인 이득을 학습해 두 모델에 적용한 결과

[아홉 입력의 주 후보와 세 입력의 비교 후보](experience-trust-followup.md#r5394-확인-가치를-학습해-두-모델에-적용한-결과) 중 세 입력의 평균이 높았다. 같은 배정의 강한 직접 계산 혼합이 더 높았다.

## 여섯 순위를 아무리 잘 섞어도 남는 차이

[모든 배정 규칙이 동의할 때만 순위를 지키는 상한](experience-trust-followup.md#r5395-여섯-순위가-일치할-때만-따르는-배정의-상한)도 목표에 미달했다. 이 결과는 R5385 내부 예측기를 고정한 경우에 한정된다.

## 가설 차이가 작은 두 이력에서의 선택

[남은 요청 수의 계수 부호를 바꾼 효과](experience-trust-followup.md#r5396-남은-시간을-덜-선호하는-배정의-기여)를 구분했다. 기존 배정 대비 평균 개선의 약 81%는 두 가설의 차이가 양쪽에서 모두 작을 때 나왔다. 동시 구간은 모두 0을 포함했다.

## 추가 확인의 답을 반영할지 결정하기

[두 가설이 비슷한 쌍에서 답을 무시하는 실험](experience-trust-followup.md#r5397-가설-차이가-작은-두-이력에서-추가-확인의-순이득)에서는 반영한 쪽이 평균으로 더 나았다. 기존 배정 대비 차이는 주로 손해가 줄어서 생겼다.

## 확인한 뒤 두 예측기를 나누어 쓰기

[가설 차이에 따라 내부 보정을 바꾼 결과](experience-trust-followup.md#r5398-확인한-뒤에-예측기를-나눈-두-모델의-결과)는 두 모델 모두 범위별 내부 보정만 쓰는 경우보다 평균 이득이 컸다. 강한 직접 계산 혼합에는 뒤졌다.

## 확인 배정과 내부 기억의 새 독립 시험

[사전 등록](experience-trust-followup.md#r5399-새-도구-이력에-대한-확인-배정과-내부-기억의-독립-시험-등록)에 따라 [HTTP·MCP 관측 수집과 판독](experience-trust-followup.md#r54005462-관측-수집과-모델별-판독-절차)을 준비했다. 기존 자료의 탐색과 독립 시험을 구분한다.

## 첫 독립 자료와 확인 시점 검산

[첫 16,384건과 과거 자료 재현](experience-trust-followup.md#r54635466-확인-대상-선택과-답을-받는-시점)을 기록했다. 새 자료는 정답을 요청하기 전 단계다.

## 확인한 답을 언제 무시해야 하는가

[26개 비교 방식과 사전 검산](experience-trust-followup.md#r54675473-확인한-답의-사용-여부와-내부-기억을-분리하는-검산)에서 추가 확인 횟수를 그대로 두고 답을 사용한 경우와 버린 경우를 구분한다. 과거 수치의 재현 여부와 독립 시험 성능은 따로 기록한다.

## 일부 이력에만 내부 기억을 적용하는 경우의 상한

[사전 등록](experience-trust-followup.md#r5475-직접-계산을-유지하고-일부-이력에서만-내부-판독을-쓰면-충분할까)에서 기존 자료에 한정해 계산 비용을 고려한 이력별 선택의 가능성을 점검한다.

## 같은 시간 안에 처리한 입력 수

[Qwen 판독 시간 결과](experience-trust-followup.md#r5474-같은-시간-한도에서의-판독-결과)와 [같은 내부 계산을 더 빠르게 하는 실험](experience-trust-followup.md#r5476-고정된-마지막-층의-두-선형-연산을-미리-계산하면-내부-판독이-빨라질까)을 구분해 기록했다.

## 고정된 이력별 선택의 한계와 전환 시점

[이력별 선택의 실제 상한](experience-trust-followup.md#r5475-이력마다-한-번-고른-경우의-상한)과 [이력 도중 선택 변경](experience-trust-followup.md#r5477-같은-이력-안에서-새-증거가-올-때-판단을-바꿀-수-있다면)을 구별한다.

## 추가 확인 뒤 첫 판단을 유지할 여지

[이력 도중 판독을 바꾼 경우의 상한](experience-trust-followup.md#r5477-이력-도중-재선택의-상한)에서 [실제 관측을 쓴 신뢰도 학습](experience-trust-followup.md#r5478-확인한-답을-약화하거나-무시할-시점을-실제-관측에서-학습한다)으로 이어진다.

## 경험을 약화하는 계수의 검산

[훈련과 평가의 분리](experience-trust-followup.md#r5478-신뢰도-계산과-정보-분리-검산)를 시험하고 신뢰도별 기대 이득을 직접 계산한 오차와 대조했다.

## 확인한 답을 덜 믿을 때의 손익

[관측에서 신뢰도를 학습한 결과](experience-trust-followup.md#r5478-관측만으로-답의-신뢰도를-학습한-결과)를 전체 평균과 고장 구간으로 나눴다. [변화 기간의 근거에 따른 약화](experience-trust-followup.md#r5479-짧은-변화의-근거가-있을-때만-답을-약화할까)를 후속 시험으로 등록했다.

## 내부 관계 판독의 계산 비용 절감

[Qwen의 고정 문맥에서 준비한 투영을 재사용한 결과](experience-trust-followup.md#r5476-내부-판독의-고정-투영을-재사용한-결과)에서 20개 짝의 중앙 속도 배율은 2.66배였다. 기본 판독과 개선 판독의 예측 차이를 함께 공개했다.

## 확인에 따른 갱신을 얼마나 강하게 적용할까

[짧은 변화에만 약화한 결과](experience-trust-followup.md#r5479-짧은-변화를-지지하는-경우만-약화한-결과)와 [강화까지 허용할 시험의 등록](experience-trust-followup.md#r54805481-약화로-부족하면-확인에-따른-갱신을-강화할-수-있을까)을 기록했다.

## 정정을 강화했을 때 늘어난 손해

[정정 강도를 높인 결과](experience-trust-followup.md#r54805481-정정을-강화한-결과)와 [방향이 바뀌었다가 다시 일치하는 경우의 시험](experience-trust-followup.md#r5482-정정-방향이-유지되거나-바뀔-때-기존-경험을-얼마나-신뢰할까)을 기록했다.

## 정정 방향이 뒤집히면 덜 믿어야 할까

[반전과 재일치의 결과](experience-trust-followup.md#r5482-정정-방향의-이력으로-신뢰를-조정한-결과)와 [첫 판단 방향의 영향에 대한 시험](experience-trust-followup.md#r5483-첫-판단의-방향이-달라진-경우를-구분하는-시험-등록)을 기록했다.

## 정정 방향과 첫 판단 사이의 관계

[첫 판단이 바뀐 경우를 분리한 결과](experience-trust-followup.md#r5483-첫-판단과-정정이-함께-뒤집힌-경우)와 [직접 계산 후 내부 기억 기여 시험](experience-trust-followup.md#r5484-직접-계산이-설명하고-남은-오차에-내부-기억이-도움이-될까)을 기록했다.

## 직접 계산의 오차에 내부 판독을 더하면 도움이 될까

[세 계수로 결합한 결과](experience-trust-followup.md#r5484-직접-계산과-내부-판독의-결합-결과)와 [확률 절단을 포함한 상한 계산](experience-trust-followup.md#r5485-세-계수로-가능한-평균-이득의-수치-상한-등록)을 기록했다.

## 고정 결합의 한계

[절단 후 확률의 상한](experience-trust-followup.md#r5485-세-계수의-고정-결합으로-도달할-수-있는-범위)과 [정수 산술 검산 등록](experience-trust-followup.md#r5486-고정-결합-상한을-정수-산술로-독립-검산한다)을 기록했다.

## 정수로 확인한 한계와 내부 기억의 갱신

[정수 검산](experience-trust-followup.md#r5486-정수-산술로-확인한-고정-결합의-한계)과 [원인 기억 쓰기 시험](experience-trust-followup.md#r54875489-확인한-근거로-내부-원인-기억을-얼마나-다시-쓸까)을 기록했다.

## 확인의 영향을 반영한 쓰기

[원인 후보의 확률을 부분적으로 갱신하는 모듈과 검산](experience-trust-followup.md#r5487-원본-기록을-유지하면서-확인의-영향만큼-쓰기)을 기록했다.

## 매번 쓸 기억을 바꾸면 충분할까

[다섯 쓰기와 첫 확인을 비교하는 상한 시험](experience-trust-followup.md#r5490-다섯-쓰기-중-매번-가장-좋은-쓰기를-골라도-목표에-도달할까)을 등록했다.

## 기억을 다시 쓰는 것과 답을 반영하는 선택

[Qwen 판독](experience-trust-followup.md#r5488-다시-쓴-원인-좌표를-qwen에서-판독한-결과), [실제 예측](experience-trust-followup.md#r5489-부분-갱신이-실제-예측에-미친-영향), [선택의 상한](experience-trust-followup.md#r5490-쓰기-선택에-첫-판단-유지를-더했을-때의-상한)과 [관측으로 답의 사용 여부를 학습하는 시험](experience-trust-followup.md#r5491-내부-판독으로-추가-확인을-아예-무시할-때를-배울-수-있을까)을 기록했다.

## 확인한 답을 무시하고 다시 쓸 때

[관측만 쓴 선택 결과](experience-trust-followup.md#r5491-관측만으로-반영과-무시를-결정한-결과)와 [훈련 자료에 따른 판단 차이 시험](experience-trust-followup.md#r5492-훈련-이력을-바꿔도-무시하라는-판단이-유지될-때만-답을-버릴까)을 기록했다.

## 같은 판단이 반복되면 믿어도 될까

[훈련 조합별 결정과 손해](experience-trust-followup.md#r5492-무시-판단의-일치와-손해)와 [두 가설의 기대 손실 비교](experience-trust-followup.md#r5493-두-기간-가설에서-기대-손실이-모두-줄어들-때만-기억을-믿을까)를 기록했다.

## 두 가설이 갈리는 요청에서의 신뢰

[두 기간 가설의 결과](experience-trust-followup.md#r5493-두-가설이-갈릴-때-추가-답의-가치)와 [첫 판단의 차이를 분리하는 시험](experience-trust-followup.md#r5494-첫-판단을-맞추면-두-가설이-추가-답의-가치에-동의할까)을 기록했다.

## 두 기간 가설의 첫 판단과 추가 확인

[첫 판단을 맞춘 결과](experience-trust-followup.md#r5494-첫-판단의-차이를-제거한-결과)와 [조건부 문턱 시험](experience-trust-followup.md#r5495-첫-판단의-차이-때문에-선택이-바뀌는-경우에만-기간-증거를-요구할까)을 기록했다.

## 기간 증거의 문턱과 전달 고장

[가설이 달라진 사례에 문턱을 적용한 결과](experience-trust-followup.md#r5495-기간-증거에-문턱을-둔-결과)를 기록했다.

## 새 이력에서 확인 순서와 기억을 함께 평가하기

[정답 수집 전 예측과 판정 기준 고정](experience-trust-followup.md#r5472-새-이력의-예측과-판정-기준-고정)에서 두 모델의 입력과 예측 검사를 기록했다.

## 경험을 보존한 채 정정의 영향만 읽기

[원본과 교체 상태를 함께 읽은 실험](experience-trust-followup.md#r5497-정정-전후-판독으로-직접-계산의-오차를-학습한-결과)에서 추가 확인과 기간 가정의 효과를 분리했다.

## 앞서 끝난 이력으로 새 경험의 반영률 정하기

[과거 이력의 기간 증거를 누적한 결과](experience-trust-followup.md#r5498-앞서-끝난-쌍의-증거를-누적한-결과)에서 도구 사이에 기록을 바꿔도 효과가 남는지 검사했다.

## 독립 시험에서 확인 배정과 내부 보정의 효과

[두 모델의 26가지 방식 비교](experience-trust-followup.md#r5473-새-이력에서-확인-배정과-내부-보정을-시험한-결과)와 [도구 계열별 민감도](experience-trust-followup.md#r5496-도구-계열을-하나씩-제외한-검산)를 기록했다.

## 기간 가정을 다른 이력에 적용하기

[Qwen의 과거 계수를 고정해 이전한 결과](experience-trust-followup.md#r54995502-누적-기간-증거를-새-이력에-적용한-결과)에서 평균과 보호 구간이 달라지는지 확인했다.

## 다른 도구의 기록을 빌릴 때 필요한 정보

[어떤 도구가 같은 환경인지 가린 비교](experience-trust-followup.md#r5503-환경을-가린-도구-사이의-경험-공유)에서 두 자료의 효과가 같은지 확인했다.

## 고정 반영률의 한계

[두 자료에서 보호되는 반영률 범위](experience-trust-followup.md#r5504-고정-반영률의-상한과-보호되는-범위)를 계산했다.

## 두 기간 가설에서 최악의 후회를 줄이기

[요청마다 보정을 보류하거나 다시 반영한 결과](experience-trust-followup.md#r5505-두-가설의-후회를-줄인-결과)를 기록했다.

## 두 가설에 따른 기대 오차 제한

[직접 판독을 기준으로 보정 범위를 제한한 시험](experience-trust-followup.md#r5506-두-가설로-내부-제안의-반영-범위를-제한한-결과)에서 실제 손해가 남은 구간을 구분했다.

## 내부 판독을 제거한 효과와 재학습의 효과

[같은 계수에서 신호를 제거한 결과](experience-trust-followup.md#r5507-계수-고정-후-관계-신호-제거)를 기록했다.

## 판독 폭을 맞춘 원인 정보 비교

[두 좌표에 어떤 정보를 남길지 바꾼 결과](experience-trust-followup.md#r5508-두-좌표로-원인-정보를-읽은-결과)를 기록했다.

## 같은 폭으로 비교한 마지막 층 판독

[Qwen 내부 신호와 직접 계산의 비교](experience-trust-followup.md#r55095517-마지막-층의-공동-반응을-넓게-읽은-결과)에서 경험과 관계가 함께 있을 때 나타나는 신호를 16개 좌표로 읽었다.

## 원자료와 내부 신호를 함께 유지하기

[입력 원자료에 내부 판독을 더한 결과](experience-trust-followup.md#r5518-원자료에-내부-판독을-더한-결과)를 계수 고정 대조와 비교했다.

## 예측을 고르는 규칙의 한계

[정답을 아는 경우의 상한](experience-trust-followup.md#r5519-기존-보정값을-고르는-규칙의-한계)을 첫 확인 유지와 비교했다.

## 추가 확인을 약화하고 다시 쓰기

[첫 확인으로 돌아갈 비율을 학습한 결과](experience-trust-followup.md#r5520-첫-확인으로-돌아갈-비율을-학습한-결과)에서 보류와 재사용 빈도를 정리했다.

## 첫 확인으로 돌아갈 때의 제약

[두 가설로 보류 범위를 제한한 결과](experience-trust-followup.md#r5521-첫-판단으로-돌아가는-범위를-제한한-결과)를 무제한 규칙과 비교했다.

## 두 기간 가설을 이용한 보정

[기존 예측을 강화하거나 약화한 결과](experience-trust-followup.md#r5522-공통-기준에서-보정-강도를-학습한-결과)와 최악의 기대 이득을 최대화하는 직접 계산을 비교했다.

## 기간 가정과 관측 손익 비교

[조건부 평균에 대한 점검](experience-trust-followup.md#r5523-두-기간-가설과-관측-손익의-차이)에서 관측한 점수와 두 가설로 계산한 기대 이득 범위를 분리했다.

## 기간 가설이 다를 때의 보정

[두 기간의 갱신과 기존 보정을 모두 허용한 결과](experience-trust-followup.md#r5524-기간-가설의-차이로-보정-범위를-넓힌-결과)를 이전 제한과 비교했다.

## 보호 구간에서 초과 손실을 줄이기

[학습 때 구간별 손해를 반영한 결과](experience-trust-followup.md#r55255526-보호-구간별-손해를-학습에-반영한-결과)와 가중치별 최적화 검산을 기록했다.

## 변화 시점의 이전 경험을 재평가하기

[발생 확률을 보존하고 시점 분포를 바꾸는 절차](experience-trust-followup.md#r55275535-시작-시점-분포를-바꾸는-계산과-검산-방법)를 기간별로 교차 검산한다.

## 원인 기억과 기존 판단을 함께 갱신하기

[원인 확률 복원과 신뢰 비율 학습](experience-trust-followup.md#r55365552-원인-기억-갱신과-신뢰-비율-학습-방법)에서 첫 판단, 보호 보정, 새 시작 가설의 혼합 예측 사이에 줄 가중치를 비교한다.

## 과거 가정을 다시 선택한 효과

[첫 확인과 갱신한 판단의 기여](experience-trust-followup.md#r5553-신뢰-조절의-기여-계산과-첫-자료의-원본)를 R5552에 저장한 가중치로 재현한다.

## 선호 전환에서의 이력별 영향

[선호 전환 시 내부 반응을 사용하는 정책](experience-trust-followup.md#r5554-선호가-바뀔-때만-내부-기억을-사용한-결과)을 한 이력과 한 도구 계열씩 제외해 검산한다.

## 같은 내부 기억으로 변화의 지속 기간을 재평가하기

[기간과 시작 시점의 혼합 비교](experience-trust-followup.md#r55555556-유효-기간-선택을-바꾸는-검산-절차)는 짧은 기간 대조를 먼저 계산한 다음 네 가지 가설을 쓰는 주 실험을 채점한다.

## 신뢰 가중치와 출력 확률의 관계

[학습한 이동량의 확률 구간 투영](experience-trust-followup.md#r5557-회귀-출력과의-거리를-줄인-결과)에서 학습 목표와 실제 예측 사이의 차이를 측정한다.

## 나중에 관측한 결과를 근거로 추가 답을 다시 쓰기

[추가 확인의 보류와 재개](experience-trust-followup.md#r5558-추가-확인을-잠시-보류했다가-다시-사용한-결과)를 항상 반영하거나 영구 중지하는 대조와 비교한다.

## 갱신한 기억을 얼마나 반영할지 조절하기

[가능도 검산과 판독 조절](experience-trust-followup.md#r55595560-갱신한-기억의-영향만-줄인-결과)에서 기억에 적용한 규칙을 확인할 수 있다.

## 반대 답을 가정해 원인 확률을 검산하기

[두 답에 따른 원인 확률 분해와 복원](experience-trust-followup.md#r5561-반대-답을-가정한-원인-확률의-검산)에서 관측 이력을 어떻게 고정했는지 확인할 수 있다.

## 두 답을 가정한 Qwen 내부 판독과 원본 복원

[여덟 패널의 원본과 수치 검사](experience-trust-followup.md#r55625569-두-답에-따른-qwen-내부-반응과-원본-복원)를 확인한다. 기존 판독을 사용해 점수만 재현할 때는 모델을 다시 실행할 필요가 없다.

## 순서를 숨긴 두 원인 기록의 연결 복원

[기록 연결 정답률과 확률 오차](experience-trust-followup.md#r5571-관계-기록과-연결된-원인-기록을-다시-찾은-결과)를 후속 예측의 오차와 구분한다.

## 두 답을 가정한 후속 예측을 비교하기

[반대 답과 실제 답을 함께 판독한 예측](experience-trust-followup.md#r5570-반대-답과-실제-답의-차이를-이용한-후속-예측)에서 대조 조건과 원본을 확인한다.

## 연결 복원 후의 예측 성능 비교하기

[두 순서의 예측 확률을 조합한 결과](experience-trust-followup.md#r5572-연결을-복원한-뒤-후속-예측을-다시-평가한-결과)에서 대조 조건과 원본을 확인한다.

## 도구 계열이나 패널을 뺀 평균 비교하기

[공통 입력과 내부 반응의 효과 분해](experience-trust-followup.md#r5573-내부-판독의-이득이-특정-도구-계열에-의존하는지-확인한-결과)에서 대조 조건과 원본을 확인한다.

## 관측 확률로 반대 답의 비중 바꾸기

[가중 판독의 비교 결과](experience-trust-followup.md#r5574-반대-답의-비중을-관측-확률로-조절한-결과)에서 표본과 조건을 확인한다.

## 경험 두 개와 관계 두 개를 교차해 입력 구성하기

[대응표와 관측 시점 검산](experience-trust-followup.md#r5575-같은-원인-기록을-정답과-오답에-한-번씩-사용한-시험-자료)에서 표본과 조건을 확인한다.

## Qwen 교차 판독을 재현하기

[R5576 Qwen에서 원인 두 개와 관계 두 개를 교차해 읽은 결과](experience-trust-followup.md#r5576-qwen에서-원인-두-개와-관계-두-개를-교차해-읽은-결과)에서 원본과 대조 조건을 확인한다.

## 대칭을 맞춘 연결을 채점하기

[R5578 Qwen에서 원인 기록의 연결을 대칭으로 채점한 결과](experience-trust-followup.md#r5578-qwen에서-원인-기록의-연결을-대칭으로-채점한-결과)에서 원본과 대조 조건을 확인한다.

## 같은 정규화를 두 방식에 적용하기

[R5580 Qwen 내부 반응에 방향 정보를 추가한 결과](experience-trust-followup.md#r5580-qwen-내부-반응에-방향-정보를-추가한-결과)에서 원본과 대조 조건을 확인한다.

## 원인 이름을 구분할 필요가 있었는지 검산하기

[순환에 불변인 회귀와 원인 좌표 합산](experience-trust-followup.md#r5582-원인-이름을-구별하지-않는-대조로-기존-점수를-복원한-결과)에서 원래 규제를 보존한 방법을 확인한다.

## GB10에서 Gemma의 네 가지 연결 읽기

[Gemma의 판독과 검산](experience-trust-followup.md#r5577-gemma-4-e2b에서-같은-네-조합을-판독한-결과)에서 모델 리비전과 토큰 보정을 확인한다. 원본을 재사용하면 두 판독 명령을 생략할 수 있다.

## Gemma의 연결 복원과 다른 일정으로의 전이 평가하기

[Gemma 대응과 방향 정보](experience-trust-followup.md#r5579와-r5581-gemma에서-연결-판독의-개선과-전이-실패를-확인한-결과)에서 Qwen과 같은 보정 및 대조를 적용한 결과를 확인한다.

## 한 이력에서 두 시점의 기억 교차하기

[두 시점 검산](experience-trust-followup.md#r55835584-같은-이력의-두-시점에서-원인과-관계를-교차한-결과)에서 가린 좌표와 판독 원본을 확인한다.

## 이후 요청에서 첫 확인으로 돌아갈 비율 학습하기

[복귀 실험](experience-trust-followup.md#r5585-새-증거를-본-뒤-첫-확인으로-돌아갈-비율을-학습한-결과)에서 대상과 기준 예측의 범위를 확인한다.

## 늦은 복귀로 가능한 개선량의 상한 구하기

[허용된 시점의 한계](experience-trust-followup.md#r5586-늦은-복귀만-허용하면-두-자료에서-모두-목표가-불가능하다)에서 미래 정답으로만 얻는 상한과 학습한 결과를 구분한다.

## 복귀 시점과 판단 횟수의 한계 비교하기

[결정 시점별 상한](experience-trust-followup.md#r5587-첫-쓰기와-갱신-때-한-번씩-판단하면-두-자료에서-상한이-기준을-넘는다)에서 같은 시점까지의 관측을 공유하는 경로별로 가능한 최대 개선을 확인한다.

## 첫 쓰기와 갱신 때 신뢰 비율 학습하기

[두 번 판단한 결과](experience-trust-followup.md#r5588-두-번-판단해-복귀-비율을-높였지만-기준-예측에-뒤졌다)에서 학습 목표의 범위와 갱신 여부를 구분해 비교한다.

## 동일한 평균 복귀 비중으로 추가 판독 비교하기

[단계별 평균을 맞춘 대조](experience-trust-followup.md#r5589-평균-복귀-비중을-맞추면-내부-판독의-우위가-두-자료에서-유지되지-않는다)에서 어떤 요청에 비중을 더 줬는지에 따라 예측이 개선되는지 확인한다.

## 네 가지 관계 가설을 별도 선택지로 계산하기

[여섯 예측의 사후 상한](experience-trust-followup.md#r5590-네-가설을-개별-선택지로-주면-가능한-개선의-상한이-높아진다)에서 여섯 개 중 하나를 고르는 경우와 섞는 경우의 수치 한계를 확인한다.

## 여섯 예측에 줄 신뢰도 학습하기

[가중치 학습 결과](experience-trust-followup.md#r5591-여섯-예측의-신뢰도를-학습했지만-고정-비중과-보호-기준을-넘지-못했다)에서 이전 두 예측 방식, 상수 학습과 판단 갱신을 비교한다.

## 내부 판독의 크기와 가설 선택을 구분하기

[여섯 비중을 동시에 맞춘 대조](experience-trust-followup.md#r5592-내부-판독의-방향을-단계-평균으로-바꾸면-두-자료-모두-좋아진다)에서 단계별 평균을 사용한 사후 진단의 범위를 확인한다.

## 최적화 허용오차를 줄여 두 시험 검산하기

[학습 수치 정밀도 재검증](experience-trust-followup.md#r5593-최적화-허용오차를-줄여도-주-후보의-순위와-판정은-그대로였다)에서 전체 비교 순위와 보호 구간 수의 변화를 확인한다.

## 훈련 이력으로만 비중과 방향 정하기

[평가 패널을 제외한 재검사](experience-trust-followup.md#r5594-훈련-자료에서만-방향을-정해도-내부-판독을-그대로-쓸-때보다-나았다)에서 방향 고정과 단계별 상수 학습을 비교한다.

## 입력 표현을 고정하고 계수로 가능한 상한 검산하기

[정답을 알고도 넘지 못하는 평균](experience-trust-followup.md#r5595-현재-qwen-특징과-비중-계산법에서는-계수만-바꿔도-목표에-닿지-않는다)에서 첫 자료의 패널별 계수와 두 번째 자료의 공통 계수에 각각 적용되는 범위를 확인한다.

## 단계별 행렬과 이미 관측한 확인 답에 따른 분기 검사하기

[판독 크기와 분기별 수치 상한](experience-trust-followup.md#r55965597-관측-단계와-확인-답으로-나누면-직접-계산과-내부-판독의-한계가-갈린다)에서 학습된 점수와 정답으로 가능한 최대값을 구분한다.

## 확인한 답을 반영해 두 시점의 가설 비중을 학습하기

[네 분기의 훈련과 전이](experience-trust-followup.md#r5598-확인-시점과-답에-맞춰-학습한-규칙은-두-자료에서-다른-결과를-냈다)에서 실제 학습 점수와 R5597 상한의 차이를 확인한다.

## 고정한 직접 계산에 내부 판독을 더하기

[추가 판독과 제거 시험](experience-trust-followup.md#r5599-직접-계산을-보존하고-내부-기억으로-보완해도-새-조건에서-이득이-사라졌다)에서 복원 검산과 도구 계열을 빼고 비교한 값을 확인한다.

## 과거 규칙의 유효성을 새 관측으로 다시 판단하기

[관측 신뢰도와 양방향 전환 시험](experience-trust-followup.md#r56005603-새-증거가-과거와-충돌할-때-두-모델은-믿음을-양방향으로-바꿀-수-있었다)에서 네 가지 경우와 두 모델의 원본을 확인한다. 저장된 입력과 판독을 사용할 때는 마지막 채점 명령만 실행한다.

## 판독기 규제와 작은 방향의 효과 비교하기

[규제 강도를 바꾼 판독기](experience-trust-followup.md#r5604-작은-신호를-덜-억제하자-두-모델이-직접-결합에-가까워졌다)에서 원래 확률과의 일치 및 쓰기 하나씩 제외한 결과를 확인한다.

## 추가 답의 정확도를 모르는 환경의 기준 계산하기

[시점과 출처에 따른 최적 판단](experience-trust-followup.md#r5605-과거-16번을-모두-맞혔어도-이번에는-첫-답을-유지해야-할-때가-있다)에서 정확한 분수와 과거 횟수별 기준을 확인한다.

## 출처의 정확도를 숨기고 과거 확인 횟수로 판단하기

[신뢰도 추정과 전환 결과](experience-trust-followup.md#r56065609-출처를-모르는-상태에서-과거-성공-기록을-읽힌-결과)에서 학습에 사용하지 않은 4건과 16건의 성적을 확인한다. 저장된 판독을 사용하면 마지막 평가 명령만 실행한다.

## 답을 반대로 바꿔 읽는 방법 비교하기

[출력 평균과 변환 후 학습](experience-trust-followup.md#r56105611-대칭을-맞추면-오차는-줄지만-필요한-전환도-놓친다)에서 오차 감소와 필요한 전환의 누락을 확인한다.

## 새 답이 오기 전에 출처의 정확도 학습하기

[학습 목표와 전환 회복](experience-trust-followup.md#r56125613-출처의-신뢰도를-먼저-정하면-필요한-전환을-회복할-수-있다)에서 제공한 지식과 내부 반응의 기여를 확인한다.

## 판독 횟수와 학습 표본 수 제한하기

[한 판독과 유한 표본](experience-trust-followup.md#r56145615-판독을-한-번으로-줄인-영향보다-유한한-표본에서-학습한-영향이-컸다)에서 서로 다른 두 제한을 평가한 결과를 확인한다.

## 한 사건씩 읽어 더한 결과

[성공과 실패를 각각 합산한 시험](experience-trust-followup.md#r5616-단일-경험을-더하면-두-모델의-오차가-횟수-학습에-가까워진다)에서 유한 표본에서 빠른 판단 전환이 나타난 조건을 확인한다.

## 현재 판정을 열기 전의 예측

[로컬 OpenAPI와 MCP의 관측과 예측](experience-trust-followup.md#r56175618-현재-기준-판정을-요청하기-전에-고정한-예측)에서 관측 검산 기록과 예측 원본을 확인한다. 실제 전송을 재현하려면 관측 명령에 `--collect`를 붙인다.

## 새 도구 이력에서 과거를 쓴 효과

[현재 기준 결과와의 비교](experience-trust-followup.md#r5619-새-이력에서-과거를-참고하면-예측이-개선됐고-직접-계산과의-우열은-불확실했다)에서 오차와 하한, 복원 결과를 확인한다. 로컬 전송을 재현할 때는 예측 검산 후 아래 명령에 `--collect`를 붙인다.

## 관측한 성공과 실패 빈도로 학습

[로그우도 학습 결과](experience-trust-followup.md#r5620-관측-빈도를-그대로-학습하자-너무-이른-전환이-사라졌다)에서 이른 전환이 줄어든 표본 크기를 확인한다.

## 새 학습 표본 256묶음

[훈련 표본 재현](experience-trust-followup.md#r5621-새로운-훈련-표본-256묶음에서도-전환을-재현했다)에서 표본을 바꿔도 판단 전환을 재현하는지 확인한다.

## 변화 위험을 잘못 가정한 영향

[새 길이와 전환 위험](experience-trust-followup.md#r5622-위험을-알려-주면-새-열-조건을-통과했고-잘못-알려-주면-전환을-놓쳤다)에서 가정한 위험에 따른 판단 변화를 비교한다.

## 전환 위험을 모를 때 점검 기록을 학습

[위험 학습과 최종 판단의 분리](experience-trust-followup.md#r56235625-과거-점검에서-변화-위험을-추정하면-판단-전환의-오류가-줄어든다)에서 점검 기록의 수에 따라 전환의 오류가 어떻게 바뀌는지 확인한다.

## 오래된 점검을 무시할 조건

[위험 변동과 기록 범위](experience-trust-followup.md#r5626-위험이-바뀐-뒤에는-전체-점검-기록이-없는-것보다-불리했다)에서 같은 정보에서 사용한 과거의 범위만 바꾼 결과를 확인한다.

## 변화 시점을 주지 않은 시험

[시점과 현재 위험의 예측](experience-trust-followup.md#r5627-변화-시점의-불확실성을-반영하면-현재-위험-예측은-좋아지지만-시점-판별은-어렵다)에서 시점을 하나로 맞히는 능력과 확률 예측을 구분한다.

## Qwen 마지막 블록으로 시간순 상태 갱신

[순환 판독과 정정 검사](experience-trust-followup.md#r56285629-점검-기록을-qwen-마지막-블록에-순서대로-쓴-결과)에서 훈련 자료와 Qwen 판독을 확인한다. QWEN_MODEL에는 문서의 고정 버전 가중치 경로를 지정한다.

## Gemma 순환 상태와 백본별 비교

[이전 상태를 유지한 효과](experience-trust-followup.md#r56305631-내부-상태를-초기화하면-손해가-있었지만-더-작은-재학습-대조를-넘지-못했다)에서 각 대조와 추가 확인 비용의 차이를 확인한다. GEMMA_MODEL에 문서의 고정 버전 경로를 지정한다.

## 확률을 학습한 모델의 시간순 판독

[판독 순서와 확률 학습](experience-trust-followup.md#r56325634-가설별-확률을-가르치면-상태-갱신이-관측-순서를-더-잘-반영한다)에서 두 학습 방식의 시점·등급 오차와 순서에 따른 이득을 확인한다.

## 구간 내부 또는 두 번의 변화

[새로운 전환 시점 시험](experience-trust-followup.md#r5635-시점이-달라지거나-두-번-바뀌면-더-강한-직접-계산이-앞섰다)에서 늦은 변화를 다룰 때 이전 기억의 영향을 확인한다.

## 기억에 대한 확신을 일률적으로 약화한 결과

[신뢰 강도 고정과 사후 최적값](experience-trust-followup.md#r5636-모든-과거-예측을-같은-비율로-약화하는-방법은-두-환경을-함께-개선하지-못했다)에서 두 환경에 같은 강도를 적용한 결과와 확인 비용을 비교한다.

## 확인 기록으로 정한 신뢰 강도

[기존 환경 보존과 새 환경 개선](experience-trust-followup.md#r5637-확인-기록으로-신뢰-강도를-조절하면-평균은-좋아져도-반복-기준에-미달했다)에서 과거 기록의 양과 시점에 따른 오차와 확인 비용 회수 조건을 비교한다.

## 확인 대상을 고를 때 생기는 편향

[네 건 중 한 건을 확인한 시험](experience-trust-followup.md#r5638-큰-편차를-우선-확인한-뒤-선택-편향을-보정해도-균등-확인을-일관되게-이기지-못했다)에서 같은 횟수로 큰 편차와 작은 편차를 우선할 때, 균등하게 확인할 때, 선택 확률을 보정할 때의 손실을 비교한다.

## 최근 구간의 일치도로 정한 신뢰 강도

[확인 없이 과거 기록을 재사용한 시험](experience-trust-followup.md#r5639-최근-일치도를-쓰면-두-모델이-보존과-개선-기준을-통과했으나-고유-이득은-없었다)에서 같은 표본을 쓴 선택 확인과 일치도 계산의 비용 포함 손실을 비교한다.

## 같은 관측과 반대 위험 등급

[순서가 사라지는 반례](experience-trust-followup.md#r5640-세-구간-합계가-같아도-마지막-위험-등급이-반대일-수-있다)에서 세 구간 합계와 한 번의 확인만 허용할 때 도달할 수 있는 오차 하한을 계산한다.

## 같은 관측 수에서 최근 기록을 더 자세히 보존하기

[구간 배치에 따른 정보 차이](experience-trust-followup.md#r5641-같은-48회와-합계-세-개로도-최근-구간을-나누면-평균-오차가-줄었다)에서 세 합계와 네 합계의 예측 및 확인 비용을 비교한다.

## 훈련을 고정하고 구간 길이를 바꾼 내부 순환층

[두 모델의 최근 구간 분할 시험](experience-trust-followup.md#r56425644-최근-기록을-자세히-보존해도-기존-내부-판독은-과거-무시를-넘지-못했다)에서 가중치를 그대로 두고 과거를 더 자세히 기록할 때의 이득과 손해를 비교한다.

## 저장된 상태의 판독층만 학습한 결과

[상태 판독과 집계 특징 비교](experience-trust-followup.md#r5645-판독층만-바꾸자-두-모델-모두-과거-무시를-넘었고-직접-집계에는-뒤졌다)에서 같은 아홉 계수를 다시 학습하고 각각의 환경과 두 환경 평균을 구분한다.

## 두 조건의 오차 차이를 줄이는 학습 목표

[한 번과 두 번 변경의 가중치 조정](experience-trust-followup.md#r5646-큰-손해를-우선-줄이는-훈련으로-두-번-변경-오차를-줄였지만-모든-시드를-보호하지-못했다)에서 가장 나쁜 조건과 전체 평균의 변화를 구분한다.

## 중간에 바뀌는 시점과 확인 신뢰도를 함께 바꾼 시험

[16개 분포에서의 예측](experience-trust-followup.md#r5647-새-변화와-관측-오류를-섞은-16조건에서-가장-최근-구간만-쓴-대조가-앞섰다)에서 과거를 무시하거나 최근에 집중하거나 전체 이력을 활용할 때의 이득을 비교한다.

## 오래된 기록을 섞을 때의 한계와 실측

[이론적 상한과 확인 기록으로 추정한 비중](experience-trust-followup.md#r56485649-최근-기록에-더-오래된-경험을-섞는-비율을-추정한-결과)에서 환경별로 최적인 값을 아는 경우와 과거 확인 결과만으로 비중을 추정한 경우를 비교한다.

## 확인 결과의 평균과 내부 판독의 학습 목표를 나눈 실험

[두 단계의 개선과 직접 집계 비교](experience-trust-followup.md#r56505651-확인-기록의-평균을-다시-추정하고-더-넓은-가설을-가르친-결과)에서 체크 결과의 평균을 재추정한 뒤 더 넓은 사전 분포를 가르쳐 예측과 손해를 다시 계산한다.

## 새로운 경로와 고위험 비율 변화

[세 위험 비율의 48개 조건](experience-trust-followup.md#r5652-새-변화-조합의-고위험-비율을-바꾸면-단순-빈도-대조가-앞서는-경우가-있다)에서 강도 추정과 최근 구간, 단순 빈도의 조건별 차이를 비교한다.

## 확인 횟수를 고정한 기본 위험 비율 추정

[이력당 확인 횟수의 영향](experience-trust-followup.md#r5653-같은-예산에서-일부-이력을-반복-확인하자-기본-위험도-추정-오차가-줄었다)에서 확인 대상 수와 반복 횟수가 추정 오차에 미친 영향을 비교한다.

## 위험 비율 추정과 내부 판독의 결합

[반복 확인과 기억의 상대 기여](experience-trust-followup.md#r5654-반복-확인과-내부-기억을-함께-사용하면-기본-위험도보다-개선됐지만-직접-집계가-더-정확했다)에서 기본 비율과 최근 기록 대조를 모두 앞서는지 비교한다.

## 경험을 쓰는 방법을 다시 학습하기

[R5655–5657의 두 백본 비교](experience-trust-followup.md#r56555657-기억을-쓰는-방법까지-다시-학습하자-손해-제한을-통과했고-직접-계산과의-차이는-남았다)에서 내부 기억을 다시 학습하고 상태 초기화와 직접 계산을 비교했다. 기록한 환경에서 확인 전과 비용 포함 오차가 모두 줄었다. 모든 비교 방식에 대한 우위는 확인되지 않았다.

## 같은 경험이 반대를 뜻할 때의 판단

[R5658–5660의 대칭 환경 시험](experience-trust-followup.md#r56585660-같은-기록의-의미가-뒤집히면-추가-확인이-손해를-줄이지만-대부분-과거-판단을-보류한다)에서 같은 관측 분포의 한계, 확인 결과에 따른 방향 전환과 중간 기록 정정을 검증했다. 상당한 손해를 줄였지만 대부분 판단을 보류했다.

## 상태 성분별로 신뢰도를 다르게 학습하기

[R5661–5662의 탐색과 독립 시험](experience-trust-followup.md#r56615662-기억을-성분별로-다시-읽으면-새-경로에서-오차가-줄지만-구간-합계가-더-정확하다)에서 새 경로에서 이전 부호 규칙보다 오차가 5.14~5.68% 줄었다. 같은 절차를 쓴 구간별 합계 대조가 더 정확했다.

## 내부 상태에서 구간별 기록을 다시 읽기

[R5663의 세 방향 시험](experience-trust-followup.md#r5663-세-방향으로-줄였을-때-초기-기록을-읽는-오차가-최근-기록보다-컸다)에서 최근 구간이 가장 잘 복원됐다. 세 방향으로 줄이는 방법은 두 모델에서 고르게 개선되지 않았다.

## 모든 성분으로 이전 기록 읽기

[R5664의 전체 상태 복원](experience-trust-followup.md#r5664-여덟-상태에서-구간별-기록을-복원해-읽으면-손실이-줄어도-원래-합계의-정확도에는-미달한다)에서 모든 구간의 평균 복원 오차가 줄었으나 세 구간이 함께 기준을 충족한 반복은 없었다.

## 원래 관계 슬롯의 검산과 도구 예측

[R5665–5666의 출처 연결 시험](experience-trust-followup.md#r56655666-개별-기억을-고정하고-관계-슬롯만-바꾸자-예측도-바뀌었다)에서 관계만 바꾼 대조를 검산하고 현재 질의의 정답 호출 전에 관측과 예측을 저장했다. 정상 재현은 저장한 호출을 재사용한다. 별도 빈 출력 위치에서 새 호출을 하려면 binding_forecast.py에 --collect를 사용한다.

## 독립 도구 호출로 출처 연결과 재확인 검증

[R5667의 조건별 비용과 오차](experience-trust-followup.md#r5667-관계-슬롯은-출처를-구별하지-않는-두-방식보다-정확했고-직접-계산과-같은-검사를-선택했다)에서 정답 공개 전 고정한 예측을 검산했다. 정상 재현은 저장한 정답을 사용한다. 새로 실행하려면 별도 복제본에서 기존 R5667 출력 두 파일을 다른 위치에 보존하고 --collect로 실행한다.

## 오류율을 제공하지 않은 원인 분리

[R5668–5669의 공동 발생 학습](experience-trust-followup.md#r56685669-과거에-왜-틀렸는지-알면-현재-검사-선택이-개선되지만-과거-확인-비용이-남는다)에서 과거 소속 검사로 알 수 있는 정보와 재확인 비용을 분석했다. 전체 시험 분포를 적분했으며 실제 사용자 트래픽은 사용하지 않았다.

## 과거 확인의 비용과 중단 시점

[R5670–5671의 순차 확인](experience-trust-followup.md#r56705671-필요한-과거-기록만-확인하면-평균-비용은-줄지만-오래-재사용할-때는-전수-확인이-앞선다)에서 새 질의 수에 따라 과거 기록을 열거나 중단하는 방법을 비교했다. 전체 확인 비용을 반영해도 평균 손실이 줄었지만 직접 계산은 더 적게 확인했다.

## 확인 전후 신뢰도 일관성

[R5672–5673의 제약을 둔 학습](experience-trust-followup.md#r56725673-출처-확인-전후의-확률을-일관되게-학습하자-검사-수는-줄었지만-새-환경의-손실-개선은-작았다)에서 불일치율과 원인 구성을 분리해 검사 횟수를 줄였다. 새 20개 환경에서는 이전 방식보다 비용을 줄이는 기준에 미달했다.

## 같은 관계를 말하는 출처가 늘어나면 어떻게 될까

[동결된 마지막 블록의 두 가지 기억 결합](experience-trust-followup.md#r56745676-두-백본에서-관계를-사용했지만-같은-관계를-보고한-출처를-늘리자-성능이-떨어졌다)에서 두 백본 모두 기본 사례의 관계를 사용했지만 출처를 추가하자 정확도가 100%에서 77.08%로 하락했다. 개별 경험만 쓴 대조와 비용의 순위도 바뀌었다.

## 출처가 늘 때 기억의 내용과 지지 수를 분리하면 어떨까

[반복된 보고의 가중치와 관계 쌍을 보정한 시험](experience-trust-followup.md#r56775680-같은-관계를-반복해도-판독이-유지됐지만-의견이-갈릴-때는-투표가-나았다)에서 같은 보고에는 두 백본의 원래 예측이 복원됐다. 상충하는 보고에서는 단순 투표가 더 정확했다.

## 오래된 적중률을 그대로 믿어도 될까

[쌍별 판독과 적중률 반전 시험](experience-trust-followup.md#r56815682-출처별-판독은-과신을-줄였고-과거의-반전을-고려하면-유지-환경에서-손해가-남았다)에서 동률 과신은 해소됐고 반전 손해는 줄었다. 규칙이 그대로인 경우에는 전체 이력을 그대로 쓸 때보다 손실이 컸다.

## 이력 신뢰도 시험의 기준은 양립하는가

[관측을 고정한 최적 손실 계산](experience-trust-followup.md#r5683-같은-관측으로-유지와-반전-기준을-함께-만족할-여지가-있었다)에서 모의 적중률 분포를 알면 유지와 반전 환경의 기준을 동시에 달성할 수 있었다. 같은 환경에 균등한 비중을 줄 때 이론 하한은 0.130219다.

## 환경이 유지될 가능성을 높게 두면 어떨까

[유지 비중 80%의 신뢰도 시험](experience-trust-followup.md#r5684-과거-유지에-더-큰-비중을-두자-기존-기준은-통과했으나-새로운-조건에선-미달했다)에서 기존 조건은 통과했지만 새 출처 수와 적중률에서 개선 폭이 작았고 무관한 과거에 취약했다.

## 오래된 적중 이력이 무관한 경우를 따로 처리하면 어떨까

[세 가설 혼합 시험](experience-trust-followup.md#r5685-무관한-과거를-따로-고려하자-과신은-줄었지만-출처가-많아지면-최근만-쓰는-편이-나았다)에서 무관해진 과거의 손해는 줄었지만 새 출처 수에서는 전체 적응 기준을 만족하지 못했다.

## 더 많은 보고만으로 과거를 언제 믿을지 결정할 수 있을까

[많은 출처에서의 한계 검산](experience-trust-followup.md#r5686-최근-확인-네-건으로는-많은-출처의-유지와-반전-기준을-동시에-만족할-수-없었다)에서 최근에 확인한 기록이 네 건이면 유지와 반전 환경의 채택 조건을 동시에 만족할 수 없음이 드러났다. 결론은 해당 분포와 관측 예산으로 제한된다.

## 신뢰도 검사를 추가하는 비용은 언제 회수되는가

[추가 기록 수와 재사용 횟수별 하한](experience-trust-followup.md#r5687-검증-두-건을-더-얻으면-16회와-64회-재사용할-때-기존-손실-조건을-만족할-수-있었다)에서 분포를 아는 계산에서는 16회나 64회 재사용할 때 두 건을 더 확인하면 기준을 같이 만족할 수 있었다.

## 검증 두 건을 추가하면 두 백본도 기준을 통과하는가

[백본별 확인 비용과 직접 집계 비교](experience-trust-followup.md#r5688-두-모델-모두-검증-두-건을-16회-재사용하면-기준을-통과했고-직접-집계도-같은-개선을-보였다)에서 16회 재사용할 때 평균 총손실이 약 11% 줄었다. 직접 집계도 같은 개선을 보였다.

## 추가 확인을 언제 멈추는 것이 좋은가

[정확한 분포를 아는 순차 확인 시험](experience-trust-followup.md#r5689-결과를-한-건씩-보고-멈추면-고정-건수보다-비용이-줄었다)에서 네 가지 재사용 길이 모두 미리 횟수를 정할 때보다 관측에 따라 멈출 때 비용이 낮았다.

## 적중률을 모르는 두 모델에서도 적응적으로 확인할 가치가 있는가

[미지의 적중률에서 중단을 계획한 시험](experience-trust-followup.md#r5690-적중률-후보를-숨겨도-확인을-한-건씩-선택하는-이득이-남았고-직접-집계와-중단-시점은-같았다)에서 두 모델 모두 이득을 보였지만 직접 계산과 중단 결정은 일치했다.

## 백본이 추가 확인 시점을 학습할 수 있는가

[실제 두 백본에 연결한 중단 헤드 시험](experience-trust-followup.md#r56915693-중단-판단을-학습한-두-백본은-학습에서-제외한-상태의-약-96에서-교사와-같은-결정을-내렸다)에서 학습에서 제외한 상태에서 교사와 96% 이상 같은 결정을 내렸다. 직접 결합으로도 비슷한 성능이 나왔다.

## 추가 검증 여부를 실제 도구 호출에 적용하면 어떨까

[정답을 요청하기 전에 고정한 예측](experience-trust-followup.md#r5694-로컬-도구에서-정답을-요청하기-전에-13600개-질의의-예측과-확인-이력을-고정했다)에서 640개 통제 환경의 13,600개 질의에 대해 방법별로 사용한 관측을 남겼다.

## 추가 확인 결정을 실제 도구에서 채점하면 직접 계산과 차이가 있는가

[R5695의 로컬 도구 채점](experience-trust-followup.md#r5695-관계를-쓰면-개별-기록-대조보다-손실이-약-55-줄었고-직접-계산과의-차이는-불확실했다)에서 관계 사용과 과거 활용을 분리했다. 관계를 쓰면 개별 기록 대조보다 손실이 약 55% 줄었으나 직접 투표와의 차이는 확정할 수 없었다.

## 언제 과거 기록을 완전히 빼는 편이 좋은가

[R5696의 전체 경로 계산](experience-trust-followup.md#r5696-과거를-양-단계에-쓰면-평균-손실은-58-낮지만-반전-환경에서-178-높았다)에서 과거를 중단 판단과 마지막 예측에서 따로 뺐다. 기존 정책은 평균적으로 이득이 있었지만 반전 환경에서는 손해가 컸다.

## 다른 환경에서 관측한 변화 빈도를 지금도 신뢰해도 되는가

[R5697의 반전 비중 추정](experience-trust-followup.md#r5697-다른-환경의-이력이-유용할-때와-오히려-손해를-키울-때가-갈렸다)에서 이전 환경과 같은 변화 패턴이면 약 6% 개선됐다. 변화 패턴이 반대면 더 많은 과거 기록이 손해를 키웠다.

## 과거를 잘못 신뢰했을 때의 손해를 제한하면 충분한가

[R5698의 제한 조건 시험](experience-trust-followup.md#r5698-손해를-제한했지만-평균-개선-기준에는-미달했고-최근-기록만-쓴-대조도-앞서지-못했다)에서 최대 추가 손실은 0.000657 미만이 됐으나 평균 개선 기준에는 미달했다. 최근만 쓰는 대조도 앞서지 못했다.

## 과거가 같은 두 환경에서 변화 방향을 알 수 없는 비용은 얼마인가

[R5699의 정보 한계 계산](experience-trust-followup.md#r5699-과거-자료가-같은-두-환경을-구별할-수-없는-비용과-개선-여지가-모두-남았다)에서 두 환경 모두 방향을 아는 최적값에 0.001 이내로 접근할 수 없었다. 이전 손해 제한 후보를 개선할 여지는 남았다.

## 과거의 성공과 실패 방향을 믿지 못해도 기억을 활용할 수 있는가

[R5700의 방향을 제외한 학습](experience-trust-followup.md#r5700-과거의-방향을-몰라도-강도만-쓰면-최근-이력-대조보다-손실이-1427-줄었다)에서 과거 적중률이 50%에서 떨어진 거리를 반영하면 최근만 학습한 대조보다 손실이 1.4~2.7% 낮았다. 직접 계획에 대한 우위는 없었다.

## 과거와 현재의 강도도 바뀌면 언제 과거를 제외해야 하는가

[R5701의 강도 변화 시험](experience-trust-followup.md#r5701-과거의-일관성까지-달라지면-기억을-쓰는-것보다-최근만-쓰는-편이-나았다)에서 독립이면 3~4%, 강도의 순위가 반대면 7~13% 손실이 늘었다. 중단 헤드의 학습 목표를 같게 둔 대조도 확인했다.

## 문자열 변환의 선후 관계가 함께 바뀌는 도구를 학습할 수 있는가

[R5702의 문자열 관측](experience-trust-followup.md#r5702-세-문자열-변환의-출력으로-함께-달라진-도구의-학습-자료를-만들었다)에서 이전 순서 쌍 24종과 학습 대상 576건을 만들고 서로 다른 12개 조합을 시험에 남겼다.

## 함께 바뀐 도구를 두 백본이 학습하고 검사를 고를 수 있는가

[R5703–5705의 학습과 예측](experience-trust-followup.md#r57035705-두-백본에서-동반-변경을-학습하고-1152개-출력의-예측을-봉인했다)에서 두 마지막 블록에서 얻은 동반 변경 점수를 사용해 실제 검사 결과와 예측을 정답 수집 전에 고정했다.

## 어떤 도구에서 추가 검사를 해야 하는지 학습했는가

[R5706의 변환 순서 시험](experience-trust-followup.md#r5706-실제-검사-한-번으로-손실이-줄었지만-순서-한-쌍만-다를-때-검사할-도구를-놓쳤다)에서 검사로 평균 손실이 64.59% 줄었다. 순서가 한 쌍만 다른 경우에 검사 선택이 실패해 세 조합만 채택 기준을 충족했다.

## 연산마다 따로 학습하지 않고 같은 방법으로 쌍을 비교할 수 있는가

[R5707–5709 개발 시험](experience-trust-followup.md#r57075709-각-선후-관계를-같은-계수로-읽자-과거에-놓친-검사-대상을-모두-찾았다)에서 모든 조합이 이전에 놓친 검사 대상을 찾았다. 같은 원칙을 직접 적용해 학습한 대조도 비슷했다.

## 새 처리 단계가 더해진 경우의 예측을 어떻게 고정했는가

[R5710의 네 연산 예측](experience-trust-followup.md#r5710-새-연산을-추가한-2304개-환경에서-4608개-출력을-예측하고-정답을-분리했다)에서 4,608개 출력과 유료 검사 결정을 정답 확인 전에 고정했다.

## 학습에 없던 연산과 실행 순서에서도 함께 바뀐 도구를 맞히는가

[R5711의 네 연산 독립 시험](experience-trust-followup.md#r5711-네-연산-시험에서-4608개-출력을-맞혔고-직접-계산도-같은-성적을-냈다)에서 두 모델 세 초기값 모두 4,608개 최종 출력을 맞혔다. 직접 계산도 모두 맞혔다.

## 성공한 판독은 모델을 다시 실행해야만 재현되는가

[R5712의 수식과 독립 계산](experience-trust-followup.md#r5712-두-가중치로-연결-확률과-검사-선택을-재현할-수-있었다)에서 두 가중치로 연결 확률을 복원했다. 69,120개 검사 결정이 모두 일치했다.

## 과거와 현재의 연결이 달라진 경우의 예측

[R5713 예측 고정](experience-trust-followup.md#r5713-연결이-바뀐-9216개-환경에서-대상-출력을-보기-전에-예측을-고정했다)에서 대상 출력을 보기 전 19개 방법의 검사와 갱신 확률을 고정했다. 아래 명령은 보존된 응답으로 재현한다.

## 옛 연결이 바뀌었을 때의 검사 비용과 예측 오차

[R5714 전환 시험](experience-trust-followup.md#r5714-과거-연결이-틀릴-때-검사-결과를-다른-대상에-잘못-적용했다)에서 전환율을 아는 참고 정책과 과거를 믿은 후보의 차이를 계산했다. 내부 후보와 두 가중치 대조의 손실은 같았다.

## 확정 결과를 볼 수 없는 검사의 한계

[R5715 수학 검산](experience-trust-followup.md#r5715-검사-결과만-모아서는-두-전환-방식을-구분할-수-없는-경우가-있다)에서 관찰 가능한 검사 이력과 최악 추가 손실의 하한을 확인한다.

## 이전 검사와 실제 대상 출력의 대응

[R5716 피드백 분석](experience-trust-followup.md#r5716-검사와-확정-결과를-짝지어-기억하면-전환-방식의-차이를-배울-수-있었다)에서 공동 변경을 확인한 과거 사례가 있을 때의 기대 손실과 과거 수집 비용을 구분한다.

## 부분적으로 함께 변하는 도구의 예측

[R5717 사전 예측](experience-trust-followup.md#r5717-실제-검사와-확정-이력으로-새-사례-32768건의-예측을-고정했다)에서 새 사례 32,768건의 검사와 예측, 과거 기록 정정 결과를 재현한다.

## 부분 연동 조건의 비용과 정확도

[R5718 정답 채점](experience-trust-followup.md#r5718-과거를-반영하면-검사가-295-줄었지만-고정-대조보다-정답률이-조금-낮았다)에서 검사를 줄인 대가와 대조별 95% 구간을 함께 확인한다.

## 같은 검사 수에서의 배정 효과

[R5719 배정 재분석](experience-trust-followup.md#r5719-검사-횟수를-같게-맞추자-관계에-따라-검사할-곳을-고르는-효과가-나타났다)에서 같은 과거 기록을 사용하고도 검사 대상을 고르는 방법에 따라 결과가 달라지는지 비교한다.

## 전환 방향과 시점의 관계를 학습할 자료

[R5720 시간순 이력](experience-trust-followup.md#r5720-세-시점의-검사와-대상-기록으로-다음-일치-여부를-학습할-자료를-고정했다)에서 세 시점과 다음 시점의 정답을 분리하고 64개 입력에 대한 학습 통계를 만든다.

## 시간순으로 세 사건을 동시에 쓰는 학습과 예측

[R5721~5723 학습 검산과 예측](experience-trust-followup.md#r57215723-두-모델에-세-시점을-한꺼번에-쓰고-새-시험의-예측을-고정했다)에서 Qwen과 Gemma 학습을 검산하고 새 정답을 보기 전에 예측을 고정했다. 학습 명령은 해당 모델의 로컬 체크포인트와 빈 출력 디렉터리를 지정해 사용한다. 저장한 예측 재현에는 마지막 명령만 필요하다.

## 과거 순서가 중요한 경우의 실제 판정

[R5724 시간순 기억 검증](experience-trust-followup.md#r5724-세-사건을-함께-읽자-결합-제거-대조를-이겼지만-순서-패턴-직접-집계가-더-나았다)에서 과거를 함께 읽는 효과와 일치 패턴을 직접 세는 대조의 결과를 비교한다.

## 같은 의미를 가진 기록을 평균한 효과

[R5725 대칭성 검산](experience-trust-followup.md#r5725-의미가-같은-기록의-예측을-평균하면-추정-오차는-줄지만-비용-개선-기준에는-미달했다)에서 관계의 표기만 바뀌었을 때 예측과 검사 행동의 변화를 계산한다.

## 세 시점의 정보로 가능한 최소 손실

[R5726 관측 한도](experience-trust-followup.md#r5726-세-사건만-주어지면-직접-집계를-앞설-여지는-최대-0000250이다)에서 전환율이 보이지 않을 때의 최적 손실과 패턴 집계의 차이를 계산한다.

## 기록의 나이와 오류 가능성이 달라진 경우

[R5727 단서 분리](experience-trust-followup.md#r5727-기록이-오래된-경우와-오류가-의심되는-경우에-검사-결정이-달라졌다)에서 시간과 오류율 정보를 각각 바꾸고 검사 여부와 손실에 미친 영향을 재현한다.

## 공개 CI 실행 이력의 시간 분할

[R5728 학습 자료](experience-trust-followup.md#r5728-공개-ci-실행-이력에서-학습용-572건의-예측-시점을-고정했다)에서 공개 기록을 이용해 예측 시점의 이력을 재구성한다. 기본 실행은 네트워크 없이 저장 자료만 읽는다.

## 공개 CI의 학습 계수와 관측 예산

[R5729~5730 모델 학습](experience-trust-followup.md#r57295730-공개-ci에서-두-백본과-직접-대조를-같은-표본으로-학습했다)에서 실제 백본과 직접 대조가 동일한 배치를 사용했는지 검사한다. 첫 두 명령에는 해당 모델과 빈 출력 디렉터리가 필요하다.

## 공개 CI에서 비교할 직접 계산 방식 선정

[R5731 검증](experience-trust-followup.md#r5731-공개-ci-검증에서는-훈련-빈도를-쓰고-매번-확인하는-대조가-가장-좋았다)에서 검증 대조를 훈련 전체 빈도로 고정했다.

## 공개 CI의 다른 날짜와 요청 유형

[R5732 시험](experience-trust-followup.md#r5732-공개-ci-시험은-55건이고-내부-결합이-훈련-빈도보다-부정확했다)에서 최소 표본수에 못 미친 결과와 단순 지연 예측 기준을 함께 확인한다.

## 최근 네 소요시간을 무시하는 조건

[R5733 선택 규칙](experience-trust-followup.md#r5733-최근-소요시간을-쓸-조건에-맞는-사례가-한-건뿐이었다)에서 이전 기록 전체를 지우지 않고 소요시간만 가렸을 때 손실 변화를 확인한다.

## 다른 워크플로에서 시간 단위 보정

[R5734 보정](experience-trust-followup.md#r5734-서비스-검증-작업의-시간-기준을-보정하고-모델-계수는-유지했다)에서 계수를 다시 학습하지 않고 기준 시점과 입력 단위를 조정한다.

## 서비스 워크플로에서 고정 계수 전이

[R5735 전이 시험](experience-trust-followup.md#r5735-서비스-작업-739건에서-최근-빈도가-내부-결합보다-정확했다)에서 모델에 전달한 과거 입력과 같은 기록으로 계산한 빈도를 비교한다.

## 두 백본에서 소요시간만 가리기

[R5736 같은 계수 비교](experience-trust-followup.md#r5736-같은-모델에서-과거-소요시간만-가리면-결과가-달라졌다)에서 기존 16개 입력 중 네 개의 기여를 살펴본다.

## 완료한 예측의 오차에 따른 반영 비중

[R5737 온라인 선택](experience-trust-followup.md#r5737-최근-완료한-예측의-오차로-과거-기록의-비중을-결정했다)에서 고정 비중과 같은 대조를 사용하며 시점별로 과거를 어디까지 볼 수 있었는지 검사한다.

## 두 워크플로의 최근 지연 비율 반영

[R5738 빈도 보정](experience-trust-followup.md#r5738-지연-비율을-바꾸자-예측이-회복됐지만-내부-판독의-추가-이득은-작았다)에서 최근 빈도를 맞춘 효과와 관계 판독의 추가 효과를 나눠 확인한다.

## 두 단계 게이트 입력 구성

[R5739 입력 생성](experience-trust-followup.md#r5739-내부-쓰기를-조절하는-33개-계수와-두-단계-판독을-고정했다)에서 두 흐름에서 정답을 빼고 입력만 복원한다. GATE_INPUTS는 새 NPZ 파일 경로다.

## 두 단계 내부 쓰기와 소요시간의 효과 대조

[R5740~5742 게이트 시험](experience-trust-followup.md#r57405742-내부-게이트가-높은-비중을-준-사례에서도-소요시간을-가리는-편이-나았다)에서 두 백본의 반영 비중과 비용을 비교한다. 처음 두 명령은 새 경로에 예측을 재생하고 마지막 명령은 보관한 원본을 검증한다.

## 변화 범위를 구별하는 개입 설계

[R5743 도구와 예측 절차](experience-trust-followup.md#r5743-원래-관계-기억에서-변화-범위를-확인할-두-번의-개입을-고정했다)에서 두 번의 검사로 구별할 가설과 원본 보존 규칙을 확인한다.

## 원장에서 실제 파서 개입과 정정 재현

[R5744 예측 보관](experience-trust-followup.md#r5744-실제-파서-개입-뒤-4096개-목표에-대한-예측을-먼저-보관했다)에서 기존 영수증만 사용해 목표 호출 전 예측을 재생한다.

## 선별한 개별 기록과 관계 슬롯의 기여

[R5745 실제 파서 시험](experience-trust-followup.md#r5745-네-가설-안에서는-범위에-맞는-기록을-선별하자-정답률이-6067에서-8506로-올랐다)에서 원인별 비교와 정정 후 복원을 확인한다.

## 목표가 바뀌었는지 확인하는 데 필요한 검사 수

[R5746 조기 종료](experience-trust-followup.md#r5746-목표의-변화-여부만-확인하니-검사-25를-줄이고-기존-경험을-더-많이-살렸다)에서 앞선 응답만으로 멈출 수 있는지 재생한다.

## 같은 관측으로 구별할 수 없는 변화

[R5747 대응 시험](experience-trust-followup.md#r5747-같은-관측이-반대-정답을-가리키는-경우를-둘씩-짝지었다)에서 목표에만 예외가 있는 경우와 없는 경우를 짝지었다.

## 대응 시험의 사전 예측

[R5748 개입 후 예측](experience-trust-followup.md#r5748-두-가지-검사-위치와-두-가지-목표에-대한-예측을-고정했다)에서 4,096가지 상황의 11개 방식을 정답 공개 전 고정했다.

## 검사할 위치와 전이의 한계

[R5749 예외를 포함한 대응 결과](experience-trust-followup.md#r5749-확인-위치를-바꾸자-정답률이-50에서-8989로-올랐다)에서 같은 비용으로 목표 기능을 검사하자 비교 기능을 검사할 때보다 정확해졌다. 새 조건 조합은 79.98%였고 직접 계산은 100%였다.

## 출처별 중복과 이론 한계

[R5750 원본별 조건부 확률](experience-trust-followup.md#r5750-원본을-구분하면-단순-계산으로도-최적-오차에-도달한다)에서 정확한 직접 계산이 최적임을 검산했다. 중복과 정정 시험으로 한정한다.

## 복제 횟수와 잘못 연결된 출처

[R5751 기억 정정](experience-trust-followup.md#r5751-출처가-같으면-복제본이-늘어도-기억-모듈의-예측이-일치했다)에서 출처를 구분한 모듈의 예측이 반복에 불변이고, 잘못된 출처를 고치면 전체 상태가 복원됐다.

## 독립 출처가 있는 도구 전이

[R5752 출처와 과거 변화](experience-trust-followup.md#r5752-출처를-구분해도-과거-변화-기록을-뺀-쪽이-더-정확했다)에서 원본별 처리의 효과를 확인했으며 과거 변화 축을 제외한 대조가 더 정확했다.

## 과거 정보가 가장 유용한 조건

[R5753 근거의 조건별 가치](experience-trust-followup.md#r5753-과거가-유용한-조건에서-기억-모듈이-그-효과를-놓쳤다)에서 과거와 새 검사 한 건만 일치할 때 직접 계산은 크게 개선됐고 동결 기억은 악화됐다.

## 과거를 기억에 쓸 때의 비중

[R5754 조건별 감쇠](experience-trust-followup.md#r5754-과거-쓰기의-비중을-조건별로-고르면-조금-나아졌지만-두-결과를-섞는-쪽이-더-정확한-확률을-냈다)에서 과거 제외와 일괄 비율을 앞섰으나 두 출력을 섞은 방식이 더 작은 오차를 냈다.

## 실제 두 작업에서 세 가지 비중 선택의 한계

[R5755 사후 하한](experience-trust-followup.md#r5755-서비스-작업에서는-정답을-보고-세-비중-중-하나를-골라도-직접-집계를-이길-수-없었다)에서 서비스의 기존 판독에서는 어떤 선택기도 최근 직접 집계를 앞설 수 없었다. 연구 작업에는 수치상 여지가 있다.

## 이전에 완료한 작업에서만 신뢰 비율 선택

[R5756 시간 순 재생](experience-trust-followup.md#r5756-끝난-작업만-보고-비중을-고른-결과도-최근-빈도보다-부정확했다)에서 선택 방식이 가림 대조와 최근 빈도를 한 번도 이기지 못했다.

## 과거에 함께 나타난 조건과 결과로 최근 확률 수정

[R5757 저장 특징의 방향](experience-trust-followup.md#r5757-완료-시점별로-관계를-갱신해도-이전에-저장한-모델-특징의-고유-이득이-없었다)에서 기존 결합 특징이 비교군보다 일관되게 유용하지 않았다.

## 새 내부 기억에 쓸 조건과 결과의 관계

[R5758 입력 확정](experience-trust-followup.md#r5758-분류별-관계와-현재-관측을-별도-채널로-쓰는-입력을-고정했다)에서 과거에 완료한 범주별 조건의 관계와 현재의 관측을 별도 채널에 쓴다.

## Qwen에서 범주별 관계 읽기

[R5759 Qwen 예측](experience-trust-followup.md#r5759-qwen에서-새-관계-쓰기와-대조군의-예측을-고정했다)에서 새 쓰기와 분류 점수를 별도 구현으로 검산했다.

## GB10에서 Gemma 범주별 관계 판독

[R5760 Gemma 예측](experience-trust-followup.md#r5760-gb10에서-gemma의-범주별-기억과-대조-예측을-고정했다)에서 동일한 입력과 학습 조건의 판독을 확보했다.

## 범주별 조건 기억을 넣었을 때의 비용과 복원

[R5761 두 백본 비교](experience-trust-followup.md#r5761-관계-쓰기가-복원됐지만-최근-빈도에서-출발한-이득을-유지하지-못했다)에서 기억 정정은 복원됐고 8개 대조 전체를 이긴 조합은 없었다.

## uv와 Ruff의 고정된 외부 입력

[R5762a 공개 실행 이력](experience-trust-followup.md#r5762a-두-외부-프로젝트의-과거-관측으로-1519건을-고정했다)에서 이전 작업과 커밋 중복이 없는 평가용 입력 1,519건을 준비했다. Ruff는 보완 시험이다.

## Qwen의 외부 프로젝트 예측

[R5763 동결 전이](experience-trust-followup.md#r5763-qwen의-외부-프로젝트-예측을-고정했다)에서 두 프로젝트에서 가중치 변경 없이 1,519행의 예측을 고정했다.

## Gemma의 외부 프로젝트 예측

[R5764 동결 전이](experience-trust-followup.md#r5764-gemma에서-두-프로젝트의-관측을-읽고-예측을-고정했다)에서 별도 하드웨어에서 동일 관측을 사용하고 예측을 고정했다.

## 두 외부 프로젝트의 지연 예측

[R5765 공개 실행 전이](experience-trust-followup.md#r5765-uv-정답률은-올랐으나-잘못-연결한-대조를-이기지-못했고-ruff에서는-정답률도-낮아졌다)에서 uv 정답률이 올랐으나 아홉 대조를 통과하지 못했다. Ruff는 보완 수집으로 구분했다.

## 근거를 신뢰하는 양과 수정 방향의 구분

[R5766 공통 검사 조건](experience-trust-followup.md#r5766-과거-오차로-비중을-조절하면-두-작업에서-손실이-줄지만-직접-대조의-우위가-남았다)에서 완료 사례로 비중을 조절한 결과와 수정 방향의 한계를 분석했다.

## 직접 계산 다섯 개와 내부 판독의 추가 효과

[R5767 신호 추가](experience-trust-followup.md#r5767-다섯-가지-직접-계산-위에-내부-결합을-더해도-두-프로젝트의-평균-손실이-줄지-않았다)에서 두 과제에서 확인된 추가 개선이 없어 이 표현의 외부 가중치 탐색을 마쳤다.

## 반올림 설정을 가르는 실제 검사

[R5768 실험 선택과 비용](experience-trust-followup.md#r5768-여덟-반올림-규칙은-미리-고른-네-검사-또는-반응에-맞춘-세-검사로-구별된다)에서 고정 입력 네 개가 필요했던 규칙을 반응에 맞춘 세 단계로 모두 구분했다.

## 다른 반올림 연산으로의 전이 예측

[사전 예측](experience-trust-followup.md#r5769-새-연산의-정답을-호출하기-전에-64쌍의-검사-기록과-예측을-고정했다)에서 과거와 현재 상태의 64쌍에 대해 여섯 방식의 검사 기록과 목표 확률을 고정했다.

## 과거를 다시 확인하는 비용과 다른 연산의 예측

[실제 출력 640개](experience-trust-followup.md#r5770-과거가-90-유지되면-선택적-검사가-여섯-방법-중-가장-낮은-예측-비용을-냈다)에서 유지율에 따라 여섯 방식의 비용 순위가 달라졌다. 마지막 응답을 정정한 뒤 64쌍 모두에서 확률이 복원됐다.

## 원인 구분과 예측에 필요한 검사의 차이

[목표별 검사 선택](experience-trust-followup.md#r5771-예측에-필요한-만큼-확인하자-검사비는-줄었으나-과거를-과신하면-손실이-커졌다)에서 유지율을 정확히 가정하면 검사 비용을 줄였으나 과신하면 오히려 손실이 커졌다.

## 과거 32건으로 다음 경험의 신뢰도 학습

[채점 전 고정](experience-trust-followup.md#r5772-학습한-신뢰도와-검사-선택을-채점-전에-고정했다)에서 학습과 시험 이력을 분리하고 6개 모델 가중치, 12개 방식의 예측과 정정 기록을 공개했다.

## 안정과 변화, 복귀에서 신뢰도를 학습한 결과

[2,048개 새 이력](experience-trust-followup.md#r5773-관계를-추가하면-같은-모델에서-검사-비용이-줄었지만-일반-순환망과-통계-필터가-더-낮은-손실을-냈다)에서 관계가 같은 모델의 검사 수를 줄였지만 일반 순환망과 필터가 평균 총손실을 더 낮췄다.

## 새 이력의 내부 쓰기와 직접 보정

[두 백본 입력 준비](experience-trust-followup.md#r5774-두-백본에서-사용할-신뢰도-보정-입력을-새로-고정했다)에서 개발과 시험의 중복을 확인하고 다음 시점의 시험 정답 없이 입력을 고정했다.

## Qwen의 신뢰도 보정 예측

[동결 백본 판독](experience-trust-followup.md#r5775-qwen에서-기억-두-채널의-상호작용과-다섯-보정-대조를-고정했다)에서 같은 이력의 여섯 보정과 기억 제거 경로를 새로 계산해 고정했다.

## Gemma의 신뢰도 보정 예측

[GB10 판독](experience-trust-followup.md#r5776-gemma의-신뢰도-예측과-검산을-채점-전에-고정했다)에서 Qwen과 같은 입력으로 여섯 보정을 독립 검산한 뒤 결과 공개 전 가중치를 고정했다.

## 같은 이력에서 내부 보정과 직접 판독 비교

[두 백본 채점](experience-trust-followup.md#r5777-두-백본의-신뢰도-보정이-여섯-번-모두-작게-개선됐으나-같은-입력의-직접-판독이-더-나았다)에서 보정 전보다 총손실은 낮아졌지만 같은 상태를 직접 읽는 쪽이 여섯 설정 모두에서 총손실이 더 낮았다.

## 관측만으로 알아낼 수 있는 신뢰도

[49개 변화 경로를 알려 준 계산](experience-trust-followup.md#r5778-같은-관측에-변화-경로-가정을-더하면-신뢰도-예측에서-남은-격차의-절반-이상을-회복했다)에서 개별 이력의 유형을 숨겨도 두 시험에서 손실 격차의 절반 이상을 회복했다.

## 잠재 변화 경로 학습

[개발 관측에서 학습한 13개 성분](experience-trust-followup.md#r5779-변화-유형을-빼고-13개-성분을-적합한-뒤-새-시험-예측을-고정했다)에서 초기화 실패를 별도로 보존하고 세 번의 학습과 18개 방식의 선택을 고정했다.

## 이력 분포를 바꿔 경로 학습 검증

[새로운 변화 속도와 시점](experience-trust-followup.md#r5780-과거-이력으로-먼저-묶고-다음-결과를-따로-추정한-대조의-평균-손실이-가장-낮았다)에서 기록을 먼저 묶고 나중에 결과를 연결한 대조의 평균 총손실이 가장 낮았다.

## 익명 정규식 환경의 관측과 개입

[실제 검색 결과](experience-trust-followup.md#r5781-일곱-개-검색-응답만으로-구분되는-여덟-유형을-찾았다)에서 여덟 응답 집단을 구분했다. 다른 입력에 대한 검사와 정정을 검산했다.

## 재학습 없는 신뢰도 전이

[정규식 도구에서 시험 전 예측](experience-trust-followup.md#r5782-반올림에서-배운-신뢰도-추정-18가지를-재학습-없이-정규식으로-옮겼다)에서 반올림 가중치로 새 검사 예산을 선택하고 정정에 따른 변화를 검산했다.

## 정규식 도구에서 다른 변화 유형으로 전이

[새 연산 336건의 출력](experience-trust-followup.md#r5783-정규식으로-재학습-없이-옮긴-분리-추정은-세-번-모두-필터를-이겼으나-전체-기준에는-미달했다)에서 분리 추정이 필터를 세 번 모두 이겼으나 일반 순환망과의 차이가 작았다.

## 두 기록이 충돌할 때 재확인의 기대 가치

[완전한 확인의 가치](experience-trust-followup.md#r5784-한-번-쓸-경험보다-여러-번-쓸-경험을-다시-확인하는-편이-유리하다는-계산)에서 앞으로 몇 번 쓸 수 있는지에 따라 검사 비용을 넘는 경우가 달라졌다.

## 상충하는 두 보고를 확인하는 계획

[이력으로 고른 확인 입력](experience-trust-followup.md#r5785-상충하는-두-보고를-확인할지와-두-가지-응답-뒤의-행동을-고정했다)에서 어느 쪽이 확인되더라도 실행할 후속 행동과 비용 조건을 고정했다.

## 재사용 횟수에 따른 선택적 확인 검증

[4,096개 확인 결과](experience-trust-followup.md#r5786-확인한-경험을-16회-재사용할-때-선택적-재검사가-두-고정-방식보다-총손실을-낮췄다)에서 16회 사용 시 평균 12.91%만 확인해 두 고정 방식보다 작은 총손실을 냈다.

## 과거와 현재 검사가 한정된 예산을 공유하는 경우

[총 세 번의 관측으로 제한한 실험](experience-trust-followup.md#r5787-과거-확인에-한-번을-쓰면-현재-검사-두-번만-남는-조건으로-예측을-고정했다)에서 확인 비용에 현재 검사 기회를 한 번 포기하는 비용을 포함했다.

## 공유 예산에서 확인 방식 검증

[두 번째 활성 확인 시험](experience-trust-followup.md#r5788-첫-결정의-세-번을-나눠-써도-선택적-확인이-두-고정-방식을-이겼지만-더-단순한-규칙에-뒤졌다)에서 고정 두 방식보다 총손실이 줄었지만 동등한 비중과 단순한 검사 규칙이 더 유리했다.

## 두 보고의 신뢰도와 이후 결과를 따로 학습하는 실험

[고정된 입력](experience-trust-followup.md#r5789-두-보고의-신뢰도와-각-응답-뒤의-확률을-새-자료에서-분리했다)에서 개발 자료와 겹치는 패턴을 확인하고 두 번의 학습에서 모두 새로운 부분집합을 정했다.

## Qwen의 조건부 신뢰도 추정

[세 조건부 보정](experience-trust-followup.md#r5790-qwen의-세-조건부-확률과-확인-행동을-정답-공개-전에-고정했다)에서 손상과 정정을 포함한 검사 결정을 다시 계산했다.

## Gemma의 조건부 신뢰도 추정

[GB10에서 저장한 세 확률](experience-trust-followup.md#r5791-gemma에서도-보고의-진위에-따른-두-후속-행동을-고정했다)에서 확인과 이후의 행동까지 별도의 계산으로 검산했다.

## 두 백본의 재확인 비용과 복원

[조건부 신뢰도 시험](experience-trust-followup.md#r5792-내부-기억으로-재확인이-늘었지만-보정-전보다-평균-손실이-컸다)에서 내부 보정은 선택적으로 확인할 때 고정 방식보다 좋았지만, 보정 전과 내부 교차항을 제거한 대조를 이기지 못했다.

## 세 가지 신뢰도 보정의 효과

[같은 시험에 대한 기여도 분석](experience-trust-followup.md#r5793-보정이-도움이-된-경우와-손해가-난-경우가-갈렸다)에서 이전과 일치했을 때의 후속 보정은 두 백본 모두 손실을 키웠다. 확인 결정을 바꾼 경우의 손해가 컸다.

## 경보가 틀렸을 때와 실제 변화가 있을 때

[세 가지 원인과 두 검사 시점](experience-trust-followup.md#r5794-동일한-경보에서-과거와-현재-중-어느-쪽을-검사할지-결정하는-입력을-고정했다)에서 한 번에 최대 두 부류를 나눌 수 있다. 남은 불확실성을 고려해 두 목표를 함께 예측한다.

## 세 원인 중 하나를 가르는 검사 선택

[두 모델의 사전 결정](experience-trust-followup.md#r5795-같은-경보에-대해-두-백본이-과거와-현재-중-어느-쪽을-검사할지-고정했다)에서 확인을 생략하는 이력은 베이즈 추정과 같았고, 검사 대상은 최대 93건 달랐다.

## 과거와 현재 중 한 비트의 관측

[12,288개 정규식 응답](experience-trust-followup.md#r5796-과거를-확인하면-기록-오류를-현재를-확인하면-지속-전환을-분리했다)에서 한 이력에 한 검사만 허용했다. 확인하지 않은 다른 비트로는 결정을 바꿀 수 없다.

## 경보 이력 한 건에서 개선할 수 있는 이론상 범위

[시험 법칙을 아는 최저 비용의 전수 검산](experience-trust-followup.md#r5799-가능한-이력-전체에서-직접-계산보다-줄일-수-있는-평균-손실의-상한은-0001894였다)에서 직접 계산과의 모집단 평균 격차는 0.001894였다. 표본 점수와 별개다.

## 검사 응답에 대한 내부 재기록

[가능한 두 원인을 구분하는 조건부 판독](experience-trust-followup.md#r5797-실제-검사-응답으로-기억을-다시-쓴-뒤-두-원인이-남는-경우의-예측을-고정했다)에서 오류 후 정정하면 내부 판독값이 두 모델에서 정확히 돌아왔다.

## 무엇을 확인할지 결정하는 능력과 내부 기억의 추가 이득

[세 원인과 한 번의 검사](experience-trust-followup.md#r5798-과거와-현재-중-무엇을-확인할지-고르면-손실이-약-13퍼센트-줄었지만-직접-계산이-더-좋았다)에서 검사 대상 선택은 두 백본과 세 개발 표본 모두 고정 방식을 이겼다. 내부 재기록의 추가 이득과 직접 계산보다 높은 성능은 입증하지 못했다.

## 같은 정보로 검사 선택과 예측을 맞바꾼 결과

[직접 계산과 내부 판독의 차이](experience-trust-followup.md#r5800-직접-계산과의-차이는-검사-선택에서-더-컸다)에서 두 백본 모두 평균 격차의 약 60%가 확인할 시점의 선택에서 생겼다. 같은 이력을 재분석한 결과다.

## 최근 관측을 얼마나 신뢰할지 추정하는 직접 계산

[새 변화 조건의 전수 평가](experience-trust-followup.md#r5801-경험의-유효-기간과-변화-빈도를-함께-추정한-직접-계산이-기대-손실을-303퍼센트-줄였다)에서 두 경우보다 15가지 경우를 함께 고려할 때 3.03% 낮은 평균 손실을 얻었다. 구조 비교는 남아 있다.

## 변화 시점을 모르는 모형의 시험 입력

[확률 보정 강도의 비교](experience-trust-followup.md#r5802-변화-시점과-빈도를-학습-자료에서-가정한-범위-밖으로-옮겼다)에서 학습과 다른 변화 시점 및 빈도를 적용하고, 보정 비율과 14개 대조를 고정했다.

## 검사 전 확률 보정의 강도와 선택

[두 모델의 확인 결정](experience-trust-followup.md#r5803-절반-보정에서-직접-계산과-다른-선택이-줄었다)에서 확률을 절반만 보정하면 새 직접 계산과 다른 행동이 24~39건이었다.

## 선택한 시점의 응답만 사용하는 검사

[새 정규식 입력](experience-trust-followup.md#r5804-새-정규식에서-선택한-검사-결과만-허용했다)에서 기대 응답과 12,288번의 실제 결과가 일치했다.

## 절반과 전체 보정에서 응답 정정 후 복원

[두 백본에서 같은 증거를 재기록한 검사](experience-trust-followup.md#r5805-검사-응답을-정정한-뒤-두-보정-강도에서-모두-예측이-돌아왔다)에서 내부 판독값과 두 보정 확률이 원래 값으로 돌아왔다.

## 신뢰도 추정과 내부 보정의 개선을 구분한 결과

[새 변화 조건 2,048개](experience-trust-followup.md#r5806-절반-보정은-전체-보정보다-나았지만-새-직접-계산을-넘지-못했다)에서 절반 보정이 전체 보정보다 나았지만, 같은 변화 가정을 둔 직접 계산을 넘지 못했다.

## 과거 오류 문구와 로그 신뢰도가 주는 정보

[여덟 구현의 실제 예외와 합성 출처 조건](experience-trust-followup.md#r5807-과거-실패-문구가-검사-대상-선택을-바꿀-수-있는-정보인지-확인했다)에서 문구의 의미를 정확히 알고 출처가 75% 일치한다면 0.010073 개선할 여지가 있다.

## 오류의 의미를 묻는 두 선택지

[두 모델에 제공할 문구](experience-trust-followup.md#r5808-두-선택지-순서를-바꿔도-같은-오류를-읽는지-확인할-입력을-고정했다)에서 구현 정보와 정답을 제외하고 각 문구를 두 순서로 읽는다.

## 두 선택지를 읽은 Qwen의 동결 출력

[실제 오류 문구를 쓴 32개 질문](experience-trust-followup.md#r5809-qwen에서-원문-오류에-대한-두-선택지의-출력을-고정했다)에서 마지막 은닉 상태와 로짓을 채점 전에 저장했다.

## 두 선택지를 읽은 Gemma의 동결 출력

[Qwen과 같은 문구 및 규칙](experience-trust-followup.md#r5810-gemma에서-같은-문구를-두-순서로-읽은-출력을-고정했다)에서 16개 문구를 두 선택지 순서로 판독했다.

## 실제 오류 문구의 의미와 검사 비용

[동결 모델에서 네 구현으로 옮긴 시험](experience-trust-followup.md#r5811-오류-문구만-보고-처음-보는-구현에서-설정을-구분하는-기준에-두-모델-모두-미달했다)에서 두 모델이 각각 두 쌍만 구분했다. 답을 나열한 순서에 따른 차이가 컸다.

## 답변 일관성을 이용한 유보 규칙

[같은 시험에 적용한 유보 기준](experience-trust-followup.md#r5812-두-순서의-답이-일치할-때만-문구를-쓰면-대부분의-정보를-버렸다)에서 Qwen은 0개, Gemma는 1개 문구만 반영했다. 출처 오류를 가려내기에는 부족했다.

## 실제 오류 기록에서 만든 두 기억을 마지막 MLP에 쓰기

[모델 내부 입력과 개발 사례를 묶은 자료](experience-trust-followup.md#r5813-오류-문구를-읽은-모델-안에서-개별-기록과-설정-간-관계를-구성했다)에서 각각의 사례를 평가할 때 같은 구현의 다른 기록으로 정답을 유추하지 못하도록 했다.

## Qwen3.5 0.8B에서 오류 기록을 정정하면 예측이 돌아오는가

[R5814 동결 MLP 실험](experience-trust-followup.md#r5814-qwen35-08b의-기억-두-종류를-결합하고-정정한-출력을-고정했다)에서 잘못 쓴 개발 기록을 복구하자 모든 판독값이 원래 값과 일치했다.

## Gemma 4 E2B에서 오류 기록을 정정하면 예측이 돌아오는가

[R5815 동결 MLP 실험](experience-trust-followup.md#r5815-gemma-4-e2b의-기억-두-종류를-결합하고-정정한-출력을-고정했다)에서 잘못 쓴 개발 기록을 복구하자 모든 판독값이 원래 값과 일치했다.

## 실제 오류 문구에서 두 기억의 결합이 검사 결정을 개선했는가

[R5816의 15가지 판독 비교](experience-trust-followup.md#r5816-gemma에서-두-기억의-결합은-쓰기를-끈-경우보다-나았지만-오류-문구를-무시하는-기준에-미달했다)에서 Gemma는 기억 쓰기를 끈 경우보다 손실이 줄었지만 두 모델 모두 문구를 무시한 경우보다 나빴다.

## 오류의 의미가 뒤집힐 때 과거 경험을 다시 확인할 만한가

[R5817의 검사 순서 반전](experience-trust-followup.md#r5817-같은-문구의-의미가-뒤집히면-과거-경험을-그대로-쓰는-데-손해가-생긴다)에서 같은 문구가 반대 단계를 뜻할 수 있음을 확인했다. 개별 기록만 쓸 때와 여러 건을 함께 읽을 때를 구분한다.

## 이미 얻은 오류 기록으로 순서가 바뀌었는지 알 수 있는가

[R5818 공동 판독](experience-trust-followup.md#r5818-여러-오류를-함께-읽으면-네-건에서는-추가-확인의-작은-이득이-사라진다)에서 서로 다른 건의 정보를 모으면 네 건에서 순서를 확인할 이유가 사라졌다. 다섯 조건은 미판정으로 남겼다.

## 언제 추가 확인 비용을 회수하는가

[R5819의 3,000등분 검산](experience-trust-followup.md#r5819-기록을-함께-읽을-때-추가-확인을-할-만한-범위는-비용과-불확실성에-따라-달라졌다)에서 384개 조건 중 기존 대응이 맞을 가능성이 반반이고 7~25건일 때만 사전 확인이 유리했다. 정해진 모의 분포의 계산이다.

## 기존 로그를 먼저 읽고 확인 여부를 결정하면 얼마나 유리한가

[R5820의 주 시험](experience-trust-followup.md#r5820-과거-기록을-먼저-읽고-필요할-때만-순서를-확인하자-손실이-202-줄었다)에서 공동 확인을 48.20%의 묶음에서만 실행해 예상 손실을 2.02% 줄였다. 분포를 아는 직접 계산의 결과다.

## 한 번도 쓴 적 없는 오류와 제한된 일치 기록 준비

[R5821의 새 오류 쌍](experience-trust-followup.md#r5821-새-표준-라이브러리-오류와-신뢰도-학습-자료를-분리했다)에서 학습용 이력과 모델에 전달할 자료를 분리했다.

## Qwen3.5 0.8B의 새 문구 판독

[R5822 실행](experience-trust-followup.md#r5822-qwen35-08b에서-새-오류-16개의-내부-표현을-고정했다)에서 학습 자료와 분리해 16개 문구의 두 질문 순서를 읽었다.

## Gemma 4 E2B의 새 문구 판독

[R5823 실행](experience-trust-followup.md#r5823-gemma-4-e2b에서-새-오류-16개의-내부-표현을-고정했다)에서 학습 자료와 분리해 16개 문구의 두 질문 순서를 읽었다.

## Qwen3.5 0.8B에서 여덟 경험의 신뢰도 학습

[R5824 내부 판독](experience-trust-followup.md#r5824-qwen35-08b의-동결-층에서-40개-경험-상태를-판독했다)에서 오류 기록을 정정해 13개 방식의 판독과 검사 선택을 복원했다.

## Gemma 4 E2B에서 여덟 경험의 신뢰도 학습

[R5825 내부 판독](experience-trust-followup.md#r5825-gemma-4-e2b의-동결-층에서-40개-경험-상태를-판독했다)에서 오류 기록을 정정해 13개 방식의 판독과 검사 선택을 복원했다.

## 신뢰도에 따라 선택한 개입만 관측했는가

[R5826의 검사 자료](experience-trust-followup.md#r5826-검사한-도구의-응답만-선택-정책에-공개했다)에서 공동 확인을 건너뛴 방법은 설정 순서를 읽지 못하게 했다.

## 기록의 신뢰도를 알려주지 않으면 내부 계산이 유리한가

[R5826의 새 도구 네 가지](experience-trust-followup.md#r5826-신뢰도-학습은-고정-75보다-나았지만-최근-네-건의-직접-계산에-뒤졌다)에서 두 모델의 손실이 고정 75%보다 약 3.10% 낮았으나 최근 네 건을 직접 계산한 결과보다 약 2.61% 높았다.

## 최근 문구가 과거 상태와 관련 없을 가능성을 유지하면 어떻게 되는가

[R5827의 세 신뢰도 가설](experience-trust-followup.md#r5827-오류-문구가-정보를-주지-않을-가능성을-남겨-두고-검사-여부를-결정했다)에서 새 8,192묶음에 대한 19가지 정책의 확인 결정을 관측 전에 고정했다.

## 여러 가설을 유지할 때 순서 검사 결과 반영

[R5828 관측 기록](experience-trust-followup.md#r5828-구입한-순서-정보만-반영해-가설을-정리하고-개별-검사를-선택했다)에서 유료 확인 결과를 구입한 방법에만 제공했다.

## 신뢰도가 불확실할 때 세 가설을 남긴 효과

[R5829의 19개 판독 비교](experience-trust-followup.md#r5829-세-가설로-과신-손해를-약-75-줄였지만-남은-손해가-기준을-넘었다)에서 무정보 조건의 추가 손해가 약 75% 줄었지만 0.001을 초과했다.

## 문구가 쓸모없을 때 더 잃어도 되는 비용을 제한할 수 있는가

[R5830의 조건부 비용 제한](experience-trust-followup.md#r5830-256가지-문구의-무정보-위험을-합산하고-손실-한도를-적용했다)에서 64개 합성 조건을 전수 확인했고 실제 평가할 때 주 후보의 공동 확인이 사라진 점을 기록했다.

## 신뢰도 가중치를 정한 뒤 필요한 검사만 관측하기

[R5831의 실제 라이브러리 실행](experience-trust-followup.md#r5831-손실-한도를-둔-경우와-두지-않은-경우에-구입한-관측을-분리했다)에서 구매 전 결정을 재현하고 38개 방법이 구입한 답만 각각 제공했다.

## 문구별 한도가 실제 손실과 검증에 미친 영향

[R5832의 새 8,192묶음 비교](experience-trust-followup.md#r5832-무의미한-기록에-의한-손실은-줄었지만-묶음별-한도-때문에-적응의-이득도-줄었다)에서 무정보 손해가 약 93% 감소했으나 평균 손실 개선과 구조 우위를 모두 얻지 못했다.

## 무정보 가설의 비중을 개발 사례에 맞춰 정하기

[R5833의 독립 개발 자료](experience-trust-followup.md#r5833-평균-과신-비용을-줄일-가중치를-개발-이력에서만-정했다)에서 두 모델의 주 후보가 기존 확률 질량의 0.25배를 무정보 가설에 추가했다.

## 개발에서 보정한 평균 과신 비용이 검사 선택에 미치는 영향

[R5834의 평가 전 결정](experience-trust-followup.md#r5834-평균-비용을-고려한-두-모델에서-공동-검사가-다시-선택됐다)에서 주 후보가 Qwen 163건, Gemma 161건에서 공동 순서 확인을 선택했다.

## 평균 위험 비용을 적용한 정책의 관측 증거

[R5835 검사 단계](experience-trust-followup.md#r5835-평균-위험을-고려한-정책과-대조군이-직접-선택한-검사-자료)에서 40개 방식의 선택과 실제 응답을 구분했다.

## 평균 비용을 조절하면 과신을 막고 필요한 검사를 살릴 수 있는가

[R5835의 새 이력 시험](experience-trust-followup.md#r5835-평균-과신-비용을-조절해-두-모델에서-정책-기준을-처음-통과했지만-내부-쓰기의-이득은-없었다)에서 정책 기준은 두 모델 모두 통과했지만 같은 정책에서 내부 쓰기를 끄면 평균 손실이 조금 더 낮았다.

## 과신 비용 재검산을 위한 별도 무정보 표본

[R5836 입력](experience-trust-followup.md#r5836-독립-무정보-표본-16384묶음의-입력-고정)에서 이력 16,384묶음의 중복 여부를 확인했다.

## 무정보 문구의 과신 손해가 별도 자료에서도 작았는가

[R5837 독립 재검산](experience-trust-followup.md#r5837-독립-무정보-이력에서-표본-오차를-고려한-손실-기준을-통과했다)에서 두 모델과 내부 쓰기 없는 대조가 모두 표준오차를 더한 기준을 통과했다.

## 오류 메시지와 변경 설명의 의미를 대조할 자료

[R5838의 28개 도구](experience-trust-followup.md#r5838-설명이-바뀌면-과거-오류와의-대응도-달라지는-도구-문항을-고정했다)에서 새 도구 12개를 분리하고 각 오류와 설명 쌍에 대해 위치를 바꾼 두 질문을 만들었다.

## R5839 Qwen3.5 0.8B 오류와 설명 인코딩

[Qwen3.5 0.8B의 읽기 검사](experience-trust-followup.md#r5839-qwen35-08b의-개별-기록과-질문을-분리해-읽었다)에서 모델 리비전, 토큰, 잔차와 헤드 오차를 확인한다. 재현할 때 OUT은 실행별 새 디렉터리다.

## R5840 Gemma 4 E2B 오류와 설명 인코딩

[Gemma 4 E2B의 읽기 검사](experience-trust-followup.md#r5840-gemma-4-e2b의-개별-기록과-질문을-분리해-읽었다)에서 모델 리비전, 토큰, 잔차와 헤드 오차를 확인한다. 재현할 때 OUT은 실행별 새 디렉터리다.

## R5841 Qwen3.5 0.8B 기억 쓰기

[Qwen3.5 0.8B의 내부 기억 검사](experience-trust-followup.md#r5841-qwen35-08b-마지막-층-기억-결합과-잘못된-연결의-복원)에서 일반 질문과 직접 개입, 오류 연결을 복원한 상태를 확인한다.

## R5842 Gemma 4 E2B 기억 쓰기

[Gemma 4 E2B의 내부 기억 검사](experience-trust-followup.md#r5842-gemma-4-e2b-마지막-층-기억-결합과-잘못된-연결의-복원)에서 일반 질문과 직접 개입, 오류 연결을 복원한 상태를 확인한다.

## R5843 원본 표현의 예측과 관측 선택 고정

[채점 전 계획](experience-trust-followup.md#r5843-두-모델의-예측과-재검사-대상을-먼저-고정했다)에서 훈련과 전이의 경계, 관측 한도 및 검산을 확인한다.

## R5844 Qwen3.5 0.8B 문체 검산

[Qwen3.5 0.8B의 마침표 대조](experience-trust-followup.md#r5844-qwen35-08b-전이-설명에서-마침표만-제거한-재실행)에서 일반 질문과 직접 개입, 오류 연결을 복원한 상태를 확인한다.

## R5845 Gemma 4 E2B 문체 검산

[Gemma 4 E2B의 마침표 대조](experience-trust-followup.md#r5845-gemma-4-e2b-전이-설명에서-마침표만-제거한-재실행)에서 일반 질문과 직접 개입, 오류 연결을 복원한 상태를 확인한다.

## R5846 마침표 대조의 예측과 검사 대상 고정

[대조 계획](experience-trust-followup.md#r5846-새-설명의-마침표만-뺀-비교도-정답-확인-전에-고정했다)에서 원문과 같은 배율, 확인 시점과 비용 계산을 검토한다.

## R5847 새 도구 설명의 의미 구분과 확인 비용

[12개 도구의 전이 평가](experience-trust-followup.md#r5847-설명에-따라-기억의-신뢰를-바꿨지만-직접-읽은-점수보다-비용이-컸다)에서 설명에 따른 예측 이동과 두 모델의 직접 판독 대비 비용을 비교한다.

## R5848 기본 판단을 보존하고 충돌할 때 검사할지 선택

[두 계수 선택과 추가 입력](experience-trust-followup.md#r5848-기본-모델에-기억을-섞는-비율과-충돌-시-검사-우선순위를-고정했다)에서 도구를 새로 실행하기 전에 정한 비율과 이전 도구의 비용을 확인한다.

## R5849 Qwen3.5 0.8B의 새 도구 12개 실행

[Qwen3.5 0.8B의 독립 검산](experience-trust-followup.md#r5849-qwen35-08b에서-새-표준-라이브러리-12개를-읽고-기억을-복원했다)에서 개발 자료의 재사용 범위, 새 기록과 직접 개입 검사를 확인한다.

## R5850 Gemma 4 E2B의 새 도구 12개 실행

[Gemma 4 E2B의 독립 검산](experience-trust-followup.md#r5850-gemma-4-e2b에서-새-표준-라이브러리-12개를-읽고-기억을-복원했다)에서 개발 자료의 재사용 범위, 새 기록과 직접 개입 검사를 확인한다.

## R5851 새 도구의 예측과 검사 순서

[검사 대상 고정](experience-trust-followup.md#r5851-새로운-도구의-검사-위치와-예측을-고정했다)에서 평가 전에 확정한 예측과 네 조건을 확인한다.

## R5852 충돌할 때 검사 대상을 바꾼 결과

[독립 도구 시험](experience-trust-followup.md#r5852-기억이-기본-판단과-다를-때-검사를-앞당겨도-새-도구에서-이득이-없었다)에서 정상, 잘못된 연결과 두 상태를 섞은 가중 비용을 확인한다.

## R5853 식별자와 과거 오류 기록

[새 식별자 시험](experience-trust-followup.md#r5853-과거에-수집한-오류와-식별자-대응을-고정했다)에서 모델에 전달한 질문과 과거 관측, 검사 기준을 확인한다.

## R5854 Qwen3.5 0.8B 식별자 대응 두 방향 실행

[Qwen3.5 0.8B의 기록 읽기](experience-trust-followup.md#r5854-qwen35-08b에서-같은-질문에-두-대응을-번갈아-썼다)에서 실제 토큰 수와 마지막 층 재계산, 원래 연결 복원을 확인한다.

## R5855 Gemma 4 E2B 식별자 대응 두 방향 실행

[Gemma 4 E2B의 기록 읽기](experience-trust-followup.md#r5855-gemma-4-e2b에서-같은-질문에-두-대응을-번갈아-썼다)에서 실제 토큰 수와 마지막 층 재계산, 원래 연결 복원을 확인한다.

## R5856 대응 확인 목록과 복원

[예측 고정 기록](experience-trust-followup.md#r5856-24개-판독-방식의-예측과-대응-확인-순서를-고정했다)에서 24개 방식의 검사 순서와 대응을 교환한 재계산을 확인한다.

## R5857 식별자 대응의 검사 가치

[코드 연결을 확인한 결과](experience-trust-followup.md#r5857-식별자만-보고는-풀리지-않는-문제에서-직접-대응-계산이-내부-쓰기를-앞섰다)에서 실제 호출, 두 가지 우선순위와 도구별 비용을 비교한다.

## R5858 여섯 번의 관측으로 신뢰도 추정

[64개 이력과 상태 추정](experience-trust-followup.md#r5858-여섯-번의-이력에서-연결을-뒤집을-확률을-계산했다)에서 관계 방향과 확인 임계값을 비교한다.

## R5859 Qwen3.5 0.8B 이력별 내부 조절

[Qwen3.5 0.8B의 강도 조절](experience-trust-followup.md#r5859-qwen35-08b-내부에-이력별로-다른-관계-강도를-적용했다)에서 실제 내부 활성, 직접 개입과 원상복구 검사를 확인한다.

## R5860 Gemma 4 E2B 이력별 내부 조절

[Gemma 4 E2B의 강도 조절](experience-trust-followup.md#r5860-gemma-4-e2b-내부에-이력별로-다른-관계-강도를-적용했다)에서 실제 내부 활성, 직접 개입과 원상복구 검사를 확인한다.

## R5861 이력별 검사 순서 고정

[확률 및 선택 기록](experience-trust-followup.md#r5861-이력별-확률과-검사-대상을-고정했다)에서 이전 판독기를 유지하면서 세 가지 조절 방식에 동일한 검사를 배정한 과정을 확인한다.

## R5862 내부 쓰기 조절과 로짓 조절

[이력별 비용](experience-trust-followup.md#r5862-이력으로-내부-쓰기를-조절해도-최종-점수만-조절할-때와-차이가-작았다)에서 64개 이력에서 내부 조절과 직접 점수 조절의 차이를 확인한다.

## R5863 단일 표시의 검사 대상 고정

[한 번 읽는 대조](experience-trust-followup.md#r5863-방식을-한-번만-읽도록-제한하고-검사-위치를-고정했다)에서 선택한 행만 참조하는지와 토큰 수를 확인한다.

## R5864 단일 표시와 공통 검사

[읽기 예산에 따른 비교](experience-trust-followup.md#r5864-한-번-읽는-직접-방식도-평균-비용은-낮았지만-두-모델의-동시-우위는-불확실했다)에서 두 모델의 비용 및 확인 수, 12개 도구의 불확실성을 확인한다.

## R5865 분할 읽기 검산 입력

[두 개발 도구의 검산](experience-trust-followup.md#r5865-분할-읽기-검산에-쓸-두-도구를-고정했다)에서 동일 토큰의 전체 읽기와 이어 읽기를 대조한다.

## R5866 Qwen3.5 0.8B 캐시 검산

[Qwen3.5 0.8B에서 분리한 과거 기록](experience-trust-followup.md#r5866-qwen35-08b에서-표를-먼저-읽고-같은-상태로-분기했다)에서 복사 전후의 상태와 처리한 토큰 수를 확인한다.

## R5867 Gemma 4 E2B 캐시 검산

[Gemma 4 E2B에서 분리한 과거 기록](experience-trust-followup.md#r5867-gemma-4-e2b에서-표를-먼저-읽고-같은-상태로-분기했다)에서 복사 전후의 상태와 처리한 토큰 수를 확인한다.

## R5868 독립 모듈 기록과 질문

[열두 새 도구의 입력 구성](experience-trust-followup.md#r5868-별도의-열두-모듈로-질문-처리-중-기억-접근-시험을-고정했다)에서 공통 과거 관측과 두 기억 주소를 확인한다.

## R5869 Qwen3.5 0.8B에서 저장한 표 하나에 네 질문을 이어 붙였다

[Qwen3.5 0.8B 표 재사용](experience-trust-followup.md#r5869-qwen35-08b에서-저장한-표-하나에-네-질문을-이어-붙였다)에서 복사본 검산과 사용한 토큰을 확인한다.

## R5870 Gemma 4 E2B에서 저장한 표 하나에 네 질문을 이어 붙였다

[Gemma 4 E2B 표 재사용](experience-trust-followup.md#r5870-gemma-4-e2b에서-저장한-표-하나에-네-질문을-이어-붙였다)에서 복사본 검산과 사용한 토큰을 확인한다.

## R5878 한 번 확인한 결과를 같은 도구에 얼마나 넓게 적용할까

[여섯 쌍의 이력](experience-trust-followup.md#r5878-다른-요청에-확인-결과를-얼마나-적용할-수-있는지-이력에서-추정했다)에서 관측 범위와 적용 강도의 관계를 검산한다.

## R5872 Gemma 4 E2B의 질문 처리 중 두 기억을 조회했다

[Gemma 4 E2B의 중간층 시험](experience-trust-followup.md#r5872-gemma-4-e2b에서-질문-설명을-읽는-동안-두-기억을-조회했다)에서 키 비용과 주소 교환의 복구 범위를 확인한다.

## R5871 Qwen3.5 0.8B의 질문 처리 중 두 기억을 조회했다

[Qwen3.5 0.8B의 중간층 시험](experience-trust-followup.md#r5871-qwen35-08b에서-질문-설명을-읽는-동안-두-기억을-조회했다)에서 키 비용과 주소 교환의 복구 범위를 확인한다.

## R5873 두 모델의 중간층 판독과 다섯 대조의 검사표를 고정했다

[질문별 예측과 검사 선택](experience-trust-followup.md#r5873-두-모델의-중간층-판독과-다섯-대조의-검사표를-고정했다)에서 두 가지 검사 규칙과 32회 단일 추출을 확인한다.

## R5876 외부에서 같은 기억 신호를 더하는 대조를 고정했다

[신호를 직접 더한 대조](experience-trust-followup.md#r5876-외부에서-같은-기억-신호를-더하는-대조를-고정했다)에서 보정과 혼합 계수를 확인한다.

## R5879 공유 범위에 따른 검사와 두 가지 응답 후의 예측을 고정했다

[도구당 한 번의 확인표](experience-trust-followup.md#r5879-공유-범위에-따른-검사와-두-가지-응답-후의-예측을-고정했다)에서 정책마다 구매와 재사용 강도를 확인한다.

## R5881 채점 전 이번 내부 쓰기의 개선폭이 기준에 미달함을 확인했다

[정답을 쓰지 않는 상한](experience-trust-followup.md#r5881-채점-전-이번-내부-쓰기의-개선폭이-기준에-미달함을-확인했다)에서 주 설정의 최대 개선폭을 확인한다.

## R5874 중간층 개입으로 직접 판독의 답을 고친 요청은 없었다

[주 채점](experience-trust-followup.md#r5874-중간층-개입으로-직접-판독의-답을-고친-요청은-없었다)에서 각자 고른 검사와 공통 검사, 보정 전후의 비용을 확인한다.

## R5875 두 모델 모두 기억의 가중치만으로는 48개 중 25개를 맞혔다

[중간 단계와 최종 답의 방향](experience-trust-followup.md#r5875-두-모델-모두-기억의-가중치만으로는-48개-중-25개를-맞혔다)에서 정정과 손상의 수를 확인한다.

## R5877 같은 중간층 가중치를 외부에서 섞어도 직접 판독을 개선하지 못했다

[내부와 외부의 같은 신호](experience-trust-followup.md#r5877-같은-중간층-가중치를-외부에서-섞어도-직접-판독을-개선하지-못했다)에서 가중치를 직접 쓴 대조를 확인한다.

## R5880 요청들이 같은 변경을 겪을 가능성에 따라 검사 결과를 공유할 가치가 달라졌다

[한 도구의 네 요청](experience-trust-followup.md#r5880-요청들이-같은-변경을-겪을-가능성에-따라-검사-결과를-공유할-가치가-달라졌다)에서 모의 배포 방식별 재사용의 득실을 확인한다.

## R5882 Gemma에서 뒤의 토큰에 영향을 미치는 마지막 키 투영 위치

[공유 층의 정보 전달 경로](experience-trust-followup.md#r5882-gemma에서-설명의-변경을-답변으로-전달할-수-있는-위치를-확인했다)에서 같은 최종 로짓이 나온 이유를 확인한다.

## R5885 설명을 읽기 전 기억 선호를 제거한 신호를 고정했다

[내용과 공통 머리글의 차이](experience-trust-followup.md#r5885-설명을-읽기-전-기억-선호를-제거한-신호를-고정했다)에서 설정과 혼합 계수를 확인한다.

## R5886 세 구간을 학습한 조회에서 두 모델 모두 32건을 맞혔다

[조회와 최종 답의 차이](experience-trust-followup.md#r5886-세-구간을-학습한-조회에서-두-모델-모두-32건을-맞혔다)에서 보정한 신호의 한계와 새 재현의 필요성을 확인한다.

## R5883 Gemma의 마지막 비공유 블록에서 224개 표시 모두 답변 점수가 바뀌었다

[마지막 키 투영 전의 개입](experience-trust-followup.md#r5883-gemma의-마지막-비공유-블록에서-224개-표시-모두-답변-점수가-바뀌었다)에서 직접 판독 일치와 응답 변화를 확인한다.

## R5884 Gemma에서 응답 변화가 커졌지만 한 건을 고치고 세 건을 망쳤다

[14번 블록의 재검사](experience-trust-followup.md#r5884-gemma에서-응답-변화가-커졌지만-한-건을-고치고-세-건을-망쳤다)에서 응답에 미치는 영향과 정확도 변화가 다른 점을 확인한다.

## R5887 새 오류와 답변 위치 쓰기 계수를 고정했다

[미사용 도구 12개](experience-trust-followup.md#r5887-새-12개-모듈과-세-구간의-가중치를-고정했다)에서 이전 도구와 분리한 범위와 고정 계수를 확인한다.

## R5889 Gemma 4 E2B에서 학습한 조회를 답변 직전에 적용했다

[Gemma 4 E2B 원시 판독](experience-trust-followup.md#r5889-gemma-4-e2b에서-답변-직전에-이전-도구로-학습한-신호를-적용했다)에서 개별 기억의 주소와 실제 주입을 확인한다.

## R5895 첫 오류 코드의 두 가능한 원인

[복합 입력을 실제 실행한 기록](experience-trust-followup.md#r5895-잘못된-대응표와-달라진-처리-순서가-첫-오류-코드만으로는-구분되지-않았다)에서 순서와 코드표의 구별 가능성을 확인한다.

## R5888 Qwen3.5 0.8B에서 학습한 조회를 답변 직전에 적용했다

[Qwen3.5 0.8B 원시 판독](experience-trust-followup.md#r5888-qwen35-08b에서-답변-직전에-이전-도구로-학습한-신호를-적용했다)에서 개별 기억의 주소와 실제 주입을 확인한다.

## R5890 학습한 기억 선택과 내부 주입을 따로 평가할 예측을 고정했다

[미사용 도구에서 선택한 검사표](experience-trust-followup.md#r5890-학습한-기억-선택과-내부-주입을-따로-평가할-예측을-고정했다)에서 직접 판독과 외부 혼합 대조를 확인한다.

## R5893 표시별로 같은 비선형 함수를 적용한 외부 대조를 고정했다

[같은 tanh 적용](experience-trust-followup.md#r5893-표시별로-같은-비선형-함수를-적용한-외부-대조를-고정했다)에서 내부 경로에서 쓴 정보에 맞춘 대조를 확인한다.

## R5896 복합 입력의 코드만 보고 분리 확인을 배정했다

[경보 조합별 사전 선택](experience-trust-followup.md#r5896-복합-입력의-코드만-보고-분리-확인을-배정했다)에서 다른 도구의 응답을 보기 전에 정해진 확인 범위를 점검한다.

## R5899 초기 경보가 같아도 확인 결과의 적용 범위가 달라진다

[공통 환경과 개별 환경](experience-trust-followup.md#r5899-초기-경보가-같아도-확인-결과의-적용-범위가-달라진다)에서 경보와 개입 후의 구분 범위를 확인한다.

## R5900 확인 세 곳까지의 모든 응답 순서와 추가 예측을 고정했다

[도구 간 정보 공유](experience-trust-followup.md#r5900-확인-세-곳까지의-모든-응답-순서와-추가-예측을-고정했다)에서 어느 도구에 실제로 개입하고 어떤 확률을 전파할지 확인한다.

## R5891 새 도구에서 Qwen의 조회는 개선됐고 두 모델의 내부 쓰기는 한 건씩 잃었다

[두 백본의 새 도구 48건](experience-trust-followup.md#r5891-새-도구에서-qwen의-조회는-개선됐고-두-모델의-내부-쓰기는-한-건씩-잃었다)에서 기억 신호의 개선과 최종 예측의 차이를 확인한다.

## R5892 동일한 전이 시험을 재생하며 출력과 정정 기록을 확인했다

[6묶음 검산](experience-trust-followup.md#r5892-동일한-전이-시험을-재생하며-출력과-정정-기록을-확인했다)에서 재현 경로를 확인한다.

## R5894 세 출력 중 정답에 가장 가까운 것을 골라도 개선폭이 작았다

[직접 혼합과 가상 선택자의 상한](experience-trust-followup.md#r5894-세-출력-중-정답에-가장-가까운-것을-골라도-개선폭이-작았다)에서 출력 선택만으로 가능한 이득을 확인한다.

## R5897 첫 연산을 따로 검사하자 반복 확인보다 유리했지만 무작위 대조를 넘지 못했다

[복합 입력과 분리 확인의 차이](experience-trust-followup.md#r5897-첫-연산을-따로-검사하자-반복-확인보다-유리했지만-무작위-대조를-넘지-못했다)에서 원인 구분과 선택 정책의 차이를 확인한다.

## R5898 비선형 혼합과 처리 순서 대조를 추가로 재생했다

[11묶음 검산](experience-trust-followup.md#r5898-비선형-혼합과-처리-순서-대조를-추가로-재생했다)에서 재현 경로를 확인한다.

## R5901 다른 도구에 확인을 전파하면 원인을 공유하는 조건에 따라 손익이 뒤집혔다

[보류와 공통 전파와 적응형](experience-trust-followup.md#r5901-다른-도구에-확인을-전파하면-원인을-공유하는-조건에-따라-손익이-뒤집혔다)에서 실제 공유 범위에 따라 오차가 달라지는 이유를 확인한다.

## R5902 다른 도구에 결과를 적용하는 비용을 독립적으로 다시 계산했다

[14묶음 검산](experience-trust-followup.md#r5902-다른-도구에-결과를-적용하는-비용을-독립적으로-다시-계산했다)에서 재현 경로를 확인한다.

## R5903 기존 개발 도구에서만 정답 방향을 추정하도록 입력을 고정했다

[중간층 쓰기 방향의 학습 자료](experience-trust-followup.md#r5903-기존-개발-도구에서만-정답-방향을-추정하도록-입력을-고정했다)에서 개발 문항의 두 표시와 그 도구를 제외할 때의 구분을 확인한다.

## R5909 검사에 오보가 섞일 때의 여섯 정책과 보고별 예측을 고정했다

[재검사 결과의 신뢰성](experience-trust-followup.md#r5909-검사에-오보가-섞일-때의-여섯-정책과-보고별-예측을-고정했다)에서 현재 검사비를 지불하는 조건과 두 보고에 대한 예측을 확인한다.

## R5910 검사가 틀리는 비율이 유지될 때 도움이 된 과거 이력이 독립적으로 바뀌면 손해가 됐다

[오보가 섞인 확인](experience-trust-followup.md#r5910-검사가-틀리는-비율이-유지될-때-도움이-된-과거-이력이-독립적으로-바뀌면-손해가-됐다)에서 36개 도구의 과거 예측에 결합한 모의 오보와 검사 비용을 비교한다.

## R5911 검사 비용과 열람 범위를 다시 계산했다

[오보율 검산](experience-trust-followup.md#r5911-검사-결과를-직접-열거한-계산과-조건부-분산을-비교했다)에서 보고의 분산과 실제로 관측 가능한 조건을 확인한다.

## R5905 Gemma 4 E2B의 중간층에서 개발 문항의 두 상태를 빼 방향을 정했다

[Gemma 개발 방향](experience-trust-followup.md#r5905-gemma-4-e2b의-중간층에서-개발-문항의-두-상태를-빼-방향을-정했다)에서 주소·조회 신호·쓰기 제거 출력의 완전 일치와 방향의 재계산을 확인한다.

## R5912 과거 신뢰도를 반영할 비중을 정답 없이 선택했다

[과거 이력의 비중](experience-trust-followup.md#r5912-과거-신뢰도를-반영할-비중을-정답-없이-선택했다)에서 최악의 초과 손실을 줄이도록 선택한 여섯 비중을 확인한다.

## R5913 과거 비중을 낮추면 오보율 변화의 손해와 유지 조건의 이득이 함께 줄었다

[오보율 변화와 절충](experience-trust-followup.md#r5913-과거-비중을-낮추면-오보율-변화의-손해와-유지-조건의-이득이-함께-줄었다)에서 독립 조건의 손실을 줄이는 데 드는 대가를 비교한다.

## R5914 보고의 확률을 먼저 적분해 비용을 검산했다

[재현과 검산](experience-trust-followup.md#r5914-과거-오보-건수마다-보고의-확률을-먼저-합쳐-초과-비용을-검산했다)에서 최악의 초과 비용 계산을 확인한다.

## R5904 Qwen3.5 0.8B의 방향을 학습하고 쓰기 제거 출력을 확인했다

[Qwen 개발 방향](experience-trust-followup.md#r5904-qwen35-08b의-방향을-학습하고-쓰기-제거-출력을-확인했다)에서 교차 평가 때 달라진 배치와 키, 조회, 쓰기를 구분한다.

## R5906 방향을 바꾼 내부 쓰기와 동일한 방향을 받는 외부 대조의 예측을 고정했다

[여덟 방법의 예측](experience-trust-followup.md#r5906-방향을-바꾼-내부-쓰기와-동일한-방향을-받는-외부-대조의-예측을-고정했다)에서 보정과 두 검사 방식, 선택지의 두 표시를 확인한다.

## R5907 개발 방향으로 바꿔도 Qwen은 정답 한 건을 잃고 Gemma는 맞힌 수가 같았다

[개발 방향과 여덟 판독](experience-trust-followup.md#r5907-개발-방향으로-바꿔도-qwen은-정답-한-건을-잃고-gemma는-맞힌-수가-같았다)에서 답의 변화, 비용 차이와 보정한 출력의 한계를 확인한다.

## R5908 개발 방향의 재생과 판정 확인

[방향 검증](experience-trust-followup.md#r5908-방향과-도구-응답을-다시-계산했다)에서 두 방향 추정과 확인, 목표 실행의 일치를 확인한다.

## R5915 같은 과거 경험 선택기에서 Qwen은 19회, Gemma는 94회 쓰기로 결정했다

[신뢰 판단과 강도 분리](experience-trust-followup.md#r5915-같은-과거-경험-선택기에서-qwen은-19회-gemma는-94회-쓰기로-결정했다)에서 두 표시에서 기억을 믿기로 결정한 빈도를 확인한다.

## R5917 Gemma의 기억 신호 배율만 0.20으로 바꿨다

[강한 방향 주입](experience-trust-followup.md#r5917-gemma의-기억-신호-배율만-020으로-바꿨다)에서 약한 주입과 같은 조건이 유지됐는지 확인한다.

## R5922 학습과 보정에 쓰지 않은 열두 모듈의 오류를 고정했다

[새 독립 평가의 입력](experience-trust-followup.md#r5922-학습과-보정에-쓰지-않은-열두-모듈의-오류를-고정했다)에서 학습과 보정, 새 오류의 분리를 확인한다.

## R5925 새 도구에서 서로 다른 원인이 같은 첫 오류를 내는 조건을 측정했다

[복합 오류 기록](experience-trust-followup.md#r5925-새-도구에서-서로-다른-원인이-같은-첫-오류를-내는-조건을-측정했다)에서 원인별 확률과 개별 확인 전의 경보를 확인한다.

## R5916 Qwen에서 네 배로 키운 기억 신호를 측정했다

[네 배의 Qwen 신호](experience-trust-followup.md#r5916-qwen에서-네-배로-키운-기억-신호를-측정했다)에서 주입 강도 이외의 조건이 유지되었는지 확인한다.

## R5918 두 모델의 신뢰 판단과 두 강도를 아홉 조건으로 고정했다

[아홉 가지 판독](experience-trust-followup.md#r5918-두-모델의-신뢰-판단과-두-강도를-아홉-조건으로-고정했다)에서 보정과 구매 선택이 채점에 앞서 결정됐는지 확인한다.

## R5919 쓰기 강도를 네 배로 높여도 두 모델의 기존 오답을 고치지 못했다

[신뢰와 세기 대조](experience-trust-followup.md#r5919-쓰기-강도를-네-배로-높여도-두-모델의-기존-오답을-고치지-못했다)에서 미리 고른 쓰기 조건의 효과와 오판 수를 확인한다.

## R5920 신뢰 판단 재현

[두 강도와 신뢰 판단 검산](experience-trust-followup.md#r5920-신뢰-결정과-강도별-예측을-다시-계산했다)에서 표시마다 선택한 출력이 일치하는지 확인한다.

## R5921 정답에 맞춰 표시마다 골라도 같은 보정과 확인표에서 절감 기준에 못 미쳤다

[두 강도의 선택 상한](experience-trust-followup.md#r5921-정답에-맞춰-표시마다-골라도-같은-보정과-확인표에서-절감-기준에-못-미쳤다)에서 후보의 범위와 보정 제약을 확인한다.

## R5924 Gemma의 학습용 미분과 두 역할의 응답을 따로 보관했다

[Gemma 역전파](experience-trust-followup.md#r5924-gemma의-학습용-미분과-두-역할의-응답을-따로-보관했다)에서 실제 학습 토큰과 역할 교환 검산을 확인한다.

## R5931 이전 40개 도구의 설명과 실제 오류를 도구 안에서 다시 섞었다

[표현 전이](experience-trust-followup.md#r5931-이전-40개-도구의-설명과-실제-오류를-도구-안에서-다시-섞었다)에서 녹화 입력과 오류 대응 순서가 분리되는지 확인한다.

## R5933 Gemma에서 실제 마지막 층에 관측 가능한 두 방향을 각각 썼다

[마지막 층 재실행](experience-trust-followup.md#r5933-gemma에서-실제-마지막-층에-관측-가능한-두-방향을-각각-썼다)에서 보고 방향과 선택지 순서를 독립적으로 바꿔도 원본을 복원하는지 확인한다.

## R5923 Qwen의 64개 학습 표시로 중간 상태를 바꿀 방향을 구했다

[Qwen 역전파](experience-trust-followup.md#r5923-qwen의-64개-학습-표시로-중간-상태를-바꿀-방향을-구했다)에서 학습 토큰과 실제 쓰기량의 검산을 확인한다.

## R5926 같은 모델의 직접 판독과 두 역할의 예측을 검사 전에 고정했다

[조건부 예측](experience-trust-followup.md#r5926-같은-모델의-직접-판독과-두-역할의-예측을-검사-전에-고정했다)에서 배수 선택과 구매 합집합을 확인한다.

## R5929 두 역할의 어긋남만 없앤 예측을 정답 조회 전에 고정했다

[대칭성 진단](experience-trust-followup.md#r5929-두-역할의-어긋남만-없앤-예측을-정답-조회-전에-고정했다)에서 보정 배수와 검사표의 통제를 확인한다.

## R5927 원점수를 뜻대로 움직여도 두 모델 모두 새 도구의 오답을 고치지 못했다

[새 도구의 결과](experience-trust-followup.md#r5927-원점수를-뜻대로-움직여도-두-모델-모두-새-도구의-오답을-고치지-못했다)에서 원래 역할과 코드 변경 뒤의 성능을 확인한다.

## R5928 두 모델과 일곱 방식의 도구별 비용 672개를 독립 적분했다

[검산](experience-trust-followup.md#r5928-두-모델과-일곱-방식의-도구별-비용-672개를-독립-적분했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5930 코드 교환의 불일치를 강제로 없애면 Qwen의 비용이 오히려 늘었다

[역할별 편향 분석](experience-trust-followup.md#r5930-코드-교환의-불일치를-강제로-없애면-qwen의-비용이-오히려-늘었다)에서 정확한 외부 반전과 양쪽 평균의 차이를 확인한다.

## R5932 Qwen에서 두 보고 방향을 모두 최종 MLP부터 다시 계산했다

[Qwen 재실행](experience-trust-followup.md#r5932-qwen에서-두-보고-방향을-모두-최종-mlp부터-다시-계산했다)에서 마지막 층의 원래 응답과 교환 후 응답의 일치를 확인한다.

## R5934 어떤 설명을 확인해도 나머지 세 문항에 대한 두 보고별 예측을 고정했다

[경험의 전이](experience-trust-followup.md#r5934-어떤-설명을-확인해도-나머지-세-문항에-대한-두-보고별-예측을-고정했다)에서 여섯 할당 가설과 대조별 보정 결과를 확인한다.

## R5935 확인할 설명 하나에 응답 하나를 얻었다

[한 요청의 관측](experience-trust-followup.md#r5935-확인할-설명-하나에-응답-하나를-얻었다)에서 조건별로 공개하는 응답 수를 확인한다.

## R5936 오보율을 반영하는 편이 유리했지만 내부에 더 쓰는 이득은 작거나 음수였다

[다른 요청에 적용한 결과](experience-trust-followup.md#r5936-오보율을-반영하는-편이-유리했지만-내부에-더-쓰는-이득은-작거나-음수였다)에서 정확한 검사와 잘못된 검사를 반영한 비용을 확인한다.

## R5937 24개 도구의 1920개 비용을 독립적으로 합산했다

[검산](experience-trust-followup.md#r5937-24개-도구의-1920개-비용을-독립적으로-합산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5938 같은 예측기 안에서 확인할 가치가 높은 요청을 골랐다

[구매 전 판단](experience-trust-followup.md#r5938-같은-예측기-안에서-확인할-가치가-높은-요청을-골랐다)에서 검사 가치와 96개 경우의 구매 건수를 확인한다.

## R5939 검사가 정확하면 선별이 유리했지만 주요 대조를 모두 넘지는 못했다

[검사 비용](experience-trust-followup.md#r5939-검사가-정확하면-선별이-유리했지만-주요-대조를-모두-넘지는-못했다)에서 같은 예측기 안에서 선별의 손익을 확인한다.

## R5940 검사 가치 1152개와 문항 묶음별 비용 2880개를 검산했다

[검산](experience-trust-followup.md#r5940-검사-가치-1152개와-문항-묶음별-비용-2880개를-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5941 새 모듈 24개와 검사 이력 처리 규칙을 고정했다

[새 검사 이력 시험](experience-trust-followup.md#r5941-새-모듈-24개와-검사-이력-처리-규칙을-고정했다)에서 자료 분리와 이력의 생성 가정을 확인한다.

## R5942 Qwen에서 새 도구의 표시와 개별 기록을 독립적으로 인코딩했다

[Qwen 입력 검산](experience-trust-followup.md#r5942-qwen에서-새-도구의-표시와-개별-기록을-독립적으로-인코딩했다)에서 섞은 입력과 원래 로짓 재현을 확인한다.

## R5943 Gemma에서 새 도구의 표시와 개별 기록을 독립적으로 인코딩했다

[Gemma 입력 검산](experience-trust-followup.md#r5943-gemma에서-새-도구의-표시와-개별-기록을-독립적으로-인코딩했다)에서 섞은 입력과 원래 로짓 재현을 확인한다.

## R5944 Qwen에서 경험과 대상의 관련도에 따라 쓰기 방향을 바꿨다

[Qwen 내부 검산](experience-trust-followup.md#r5944-qwen에서-경험과-대상의-관련도에-따라-쓰기-방향을-바꿨다)에서 쓰기와 교환·복원 상태 원본을 확인한다.

## R5945 Gemma에서 경험과 대상의 관련도에 따라 쓰기 방향을 바꿨다

[Gemma 내부 검산](experience-trust-followup.md#r5945-gemma에서-경험과-대상의-관련도에-따라-쓰기-방향을-바꿨다)에서 쓰기와 교환·복원 상태 원본을 확인한다.

## R5946 이력과 확인 결과에 따라 사용할 두 예측과 검사표를 확정했다

[오보율을 추정하는 예측표](experience-trust-followup.md#r5946-이력과-확인-결과에-따라-사용할-두-예측과-검사표를-확정했다)에서 학습과 보정 분리 및 베이즈 결합을 확인한다.

## R5949 정답을 보기 전에 이번 출력으로 가능한 최대 이득을 계산했다

[정답 할당 상한](experience-trust-followup.md#r5949-정답을-보기-전에-이번-출력으로-가능한-최대-이득을-계산했다)에서 한 도구의 네 정답을 모든 이력에서 일관되게 유지한 범위를 확인한다.

## R5947 신뢰도가 유지될 때 도움이 된 확인이 반전 직후에는 손해가 됐다

[새 도구의 확인 비용](experience-trust-followup.md#r5947-신뢰도가-유지될-때-도움이-된-확인이-반전-직후에는-손해가-됐다)에서 분리한 표본과 모의 이력에서의 손익을 확인한다.

## R5948 구매 결정과 문항당 비용을 다른 계산 순서로 검산했다

[검산](experience-trust-followup.md#r5948-구매-결정과-문항당-비용을-다른-계산-순서로-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5950 미리 계산한 여섯 할당 중 실제 응답의 비용을 다시 찾았다

[검산](experience-trust-followup.md#r5950-미리-계산한-여섯-할당-중-실제-응답의-비용을-다시-찾았다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5951 마지막 상태 변화 확률만 달리해 손익분기점을 계산했다

[변화 확률](experience-trust-followup.md#r5951-마지막-상태-변화-확률만-달리해-손익분기점을-계산했다)에서 검사와 내부 쓰기의 경계를 구분한다.

## R5952 마지막 변화 확률에 범위만 줬을 때의 검사 여부와 반영량을 고정했다

[검사 보류](experience-trust-followup.md#r5952-마지막-변화-확률에-범위만-줬을-때의-검사-여부와-반영량을-고정했다)에서 두 끝에서 동시에 유리한지 확인한다.

## R5953 보수적으로 확인하면 반전의 손해와 안정 환경의 이득이 함께 사라졌다

[최악 조건의 손익](experience-trust-followup.md#r5953-보수적으로-확인하면-반전의-손해와-안정-환경의-이득이-함께-사라졌다)에서 선별 검사와 생략의 차이를 확인한다.

## R5954 여섯 할당과 두 보고를 직접 합해 반영량 최적성을 검산했다

[검산](experience-trust-followup.md#r5954-여섯-할당과-두-보고를-직접-합해-반영량-최적성을-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5955 보고 전 평균을 원래 확률로 되돌린 조건부 예측을 고정했다

[보정 분리](experience-trust-followup.md#r5955-보고-전-평균을-원래-확률로-되돌린-조건부-예측을-고정했다)에서 두 조건의 확률 제약을 확인한다.

## R5956 내부 쓰기 절감액의 약 36퍼센트는 새 보고 전에 가능한 보정이었다

[효과 분해](experience-trust-followup.md#r5956-내부-쓰기-절감액의-약-36퍼센트는-새-보고-전에-가능한-보정이었다)에서 사전 평균을 고정한 비교와 효과 구성을 확인한다.

## R5957 보고별 비용 차이를 두 순서로 다시 구하고 사영 조건을 검산했다

[검산](experience-trust-followup.md#r5957-보고별-비용-차이를-두-순서로-다시-구하고-사영-조건을-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5958 송수신 규격 가설 네 개와 검사 선택표를 고정했다

[복구 예측](experience-trust-followup.md#r5958-송수신-규격-가설-네-개와-검사-선택표를-고정했다)에서 오류가 보이지 않을 때 보류하는 조건을 확인한다.

## R5959 규격 변경의 방향까지 믿으면 반전 때 조용한 오류가 늘었다

[데이터 복구](experience-trust-followup.md#r5959-규격-변경의-방향까지-믿으면-반전-때-조용한-오류가-늘었다)에서 실제 복구율과 조용한 오류를 확인한다.

## R5960 가능한 수리 동작을 별도로 실행해 고정 정책 결과를 확인했다

[검산](experience-trust-followup.md#r5960-가능한-수리-동작을-별도로-실행해-고정-정책-결과를-확인했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5961 변경 공지 52쌍을 학습과 보정과 평가로 분리했다

[실험 입력](experience-trust-followup.md#r5961-변경-공지-52쌍을-학습과-보정과-평가로-분리했다)에서 모델에 전달한 두 순서의 표시와 개별 공지를 확인한다.

## R5962 Qwen에서 변경 공지와 질문을 별개로 인코딩했다

[모델 입력](experience-trust-followup.md#r5962-qwen에서-변경-공지와-질문을-별개로-인코딩했다)에서 선택지 로짓과 원본의 일치를 확인한다.

## R5963 Gemma에서 변경 공지와 질문을 별개로 인코딩했다

[모델 입력](experience-trust-followup.md#r5963-gemma에서-변경-공지와-질문을-별개로-인코딩했다)에서 선택지 로짓과 원본의 일치를 확인한다.

## R5964 Qwen에서 같은 입력을 내부 쓰기와 외부 판독에 각각 학습했다

[학습 결과](experience-trust-followup.md#r5964-qwen에서-같은-입력을-내부-쓰기와-외부-판독에-각각-학습했다)에서 학습한 가중치와 두 방향의 상태를 확인한다.

## R5965 Gemma에서 같은 입력을 내부 쓰기와 외부 판독에 각각 학습했다

[학습 결과](experience-trust-followup.md#r5965-gemma에서-같은-입력을-내부-쓰기와-외부-판독에-각각-학습했다)에서 학습한 가중치와 두 방향의 상태를 확인한다.

## R5966 두 가지 검사 결과에 따른 복구 행동을 모델별로 확정했다

[검사표](experience-trust-followup.md#r5966-두-가지-검사-결과에-따른-복구-행동을-모델별로-확정했다)에서 조건부 선택과 사전 검산을 확인한다.

## R5967 이력으로 과신을 줄였지만 내부 쓰기는 학습한 점수를 직접 쓸 때보다 비쌌다

[실제 실행](experience-trust-followup.md#r5967-이력으로-과신을-줄였지만-내부-쓰기는-학습한-점수를-직접-쓸-때보다-비쌌다)에서 복구율과 잘못된 데이터가 통과한 비율을 확인한다.

## R5968 실제 복구 영수증과 확률 가중치를 별도로 대조했다

[검산](experience-trust-followup.md#r5968-실제-복구-영수증과-확률-가중치를-별도로-대조했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5969 은닉 상태 자체를 읽는 판독기의 검사와 행동을 고정했다

[추가 판독](experience-trust-followup.md#r5969-은닉-상태-자체를-읽는-판독기의-검사와-행동을-고정했다)에서 훈련과 보정에 쓴 방법을 확인한다.

## R5970 은닉 상태 전체를 읽자 두 모델 모두 이력 유지 비용이 커졌다

[후속 비용](experience-trust-followup.md#r5970-은닉-상태-전체를-읽자-두-모델-모두-이력-유지-비용이-커졌다)에서 단어 점수와 전체 상태 및 동일한 외부 학습을 대조한다.

## R5971 은닉 상태 판독기의 정상방정식과 복구 비용을 확인했다

[검산](experience-trust-followup.md#r5971-은닉-상태-판독기의-정상방정식과-복구-비용을-확인했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5972 새 정보가 없으면 유지와 반전을 모두 이길 수 없는 비용 하한이 있다

[최악 비용](experience-trust-followup.md#r5972-새-정보가-없으면-유지와-반전을-모두-이길-수-없는-비용-하한이-있다)에서 환경 평균의 하한과 실제 달성 방법을 확인한다.

## R5973 별도의 표준 요청이 유지와 반전을 가리킬 때의 선택을 고정했다

[표준 요청](experience-trust-followup.md#r5973-별도의-표준-요청이-유지와-반전을-가리킬-때의-선택을-고정했다)에서 같은 검사 예산의 두 배분 방식을 확인한다.

## R5974 같은 검사 수에서 표준 요청의 결과를 공유해도 실제 모델의 비용은 더 컸다

[추가 검사](experience-trust-followup.md#r5974-같은-검사-수에서-표준-요청의-결과를-공유해도-실제-모델의-비용은-더-컸다)에서 공유와 개별 확인의 비용 및 교점을 확인한다.

## R5975 추가 확인의 최소 공유 크기와 비용을 검산했다

[검산](experience-trust-followup.md#r5975-추가-확인의-최소-공유-크기와-비용을-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5976 주체와 사건의 순서를 독립적으로 바꾼 영어 공지 192건을 만들었다

[공지와 구절](experience-trust-followup.md#r5976-주체와-사건의-순서를-독립적으로-바꾼-영어-공지-192건을-만들었다)에서 전자 기록의 순서와 구성을 확인한다.

## R5977 Qwen으로 주체와 사건의 표현과 원래 선택 점수를 저장했다

[모델 입력](experience-trust-followup.md#r5977-qwen으로-주체와-사건의-표현과-원래-선택-점수를-저장했다)에서 선택지 순서별 점수와 별도 구절 표현을 확인한다.

## R5978 Gemma으로 주체와 사건의 표현과 원래 선택 점수를 저장했다

[모델 입력](experience-trust-followup.md#r5978-gemma으로-주체와-사건의-표현과-원래-선택-점수를-저장했다)에서 선택지 순서별 점수와 별도 구절 표현을 확인한다.

## R5979 Qwen에서 주체와 사건을 별개 방향으로 기록했다

[내부 학습](experience-trust-followup.md#r5979-qwen에서-주체와-사건을-별개-방향으로-기록했다)에서 최종 층의 실제 수정과 기록 정정 전후를 확인한다.

## R5980 Gemma에서 주체와 사건을 별개 방향으로 기록했다

[내부 학습](experience-trust-followup.md#r5980-gemma에서-주체와-사건을-별개-방향으로-기록했다)에서 최종 층의 실제 수정과 기록 정정 전후를 확인한다.

## R5981 두 신호의 비가산적 효과와 보정한 선택을 고정했다

[선택표](experience-trust-followup.md#r5981-두-신호의-비가산적-효과와-보정한-선택을-고정했다)에서 변경 공지에 대한 두 분기를 확인한다.

## R5984 공유 확인 결과 두 가지 모두에 대한 행동을 미리 고정했다

[추가 확인](experience-trust-followup.md#r5984-공유-확인-결과-두-가지-모두에-대한-행동을-미리-고정했다)에서 한 건의 추가 검사를 어디에 쓰는지 확인한다.

## R5982 주체와 사건이 내부에서 상호작용했지만 직접 곱보다 더 나은 수리는 하지 못했다

[주 시험](experience-trust-followup.md#r5982-주체와-사건이-내부에서-상호작용했지만-직접-곱보다-더-나은-수리는-하지-못했다)에서 구절별 판단과 원본 복구를 구분해 확인한다.

## R5983 네 순서의 실제 수리 결과와 방향의 상호작용을 대조했다

[검산](experience-trust-followup.md#r5983-네-순서의-실제-수리-결과와-방향의-상호작용을-대조했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5985 표준 요청 공유의 이득은 판독 방법과 모델에 따라 달랐다

[공유 확인](experience-trust-followup.md#r5985-표준-요청-공유의-이득은-판독-방법과-모델에-따라-달랐다)에서 동일한 검사 수에서 성능을 확인한다.

## R5986 두 표준 검사 결과의 조건부 비용과 공유 크기를 다시 계산했다

[검산](experience-trust-followup.md#r5986-두-표준-검사-결과의-조건부-비용과-공유-크기를-다시-계산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5987 상호작용만 읽는 방식과 단일 곱으로 근사하는 행동을 고정했다

[항 분리](experience-trust-followup.md#r5987-상호작용만-읽는-방식과-단일-곱으로-근사하는-행동을-고정했다)에서 계수와 보정 방법을 확인한다.

## R5988 내부 상호작용과 직접 곱의 방향은 모두 같았지만 확률이 달랐다

[분해 결과](experience-trust-followup.md#r5988-내부-상호작용과-직접-곱의-방향은-모두-같았지만-확률이-달랐다)에서 두 방향과 확인 및 수리 비용을 대조한다.

## R5989 방향 일치와 보정 확률 및 수리 선택을 검산했다

[검산](experience-trust-followup.md#r5989-방향-일치와-보정-확률-및-수리-선택을-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5990 두 기억의 일치 여부로 과거 방향 판단을 얼마나 신뢰할지 정했다

[보정표](experience-trust-followup.md#r5990-두-기억의-일치-여부로-과거-방향-판단을-얼마나-신뢰할지-정했다)에서 여덟 상황만으로 정한 구간별 적중률을 확인한다.

## R5991 기억이 엇갈릴 때 확신을 낮추면 조용한 오류와 정확한 복구가 함께 줄었다

[일치별 보정](experience-trust-followup.md#r5991-기억이-엇갈릴-때-확신을-낮추면-조용한-오류와-정확한-복구가-함께-줄었다)에서 개별 기억과 관계 기억의 일치에 따라 신뢰도를 정한 결과와 직접 곱을 비교한다.

## R5992 각 상황의 신뢰도와 전체 행동표를 따로 복원했다

[검산](experience-trust-followup.md#r5992-각-상황의-신뢰도와-전체-행동표를-따로-복원했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5993 서로 다른 48개 상황에서 새 구절을 독립적으로 구성했다

[독립 구절](experience-trust-followup.md#r5993-서로-다른-48개-상황에서-새-구절을-독립적으로-구성했다)에서 두 종류의 구절과 시험 구성을 확인한다.

## R5994 Qwen의 독립 구절 표현을 저장했다

[모델 입력](experience-trust-followup.md#r5994-qwen의-독립-구절-표현을-저장했다)에서 구절 입력과 가중치 확인 범위를 살핀다.

## R5995 Gemma의 독립 구절 표현을 저장했다

[모델 입력](experience-trust-followup.md#r5995-gemma의-독립-구절-표현을-저장했다)에서 구절 입력과 가중치 확인 범위를 살핀다.

## R5996 선별과 무작위 배정에 필요한 신뢰도별 행동을 고정했다

[행동표](experience-trust-followup.md#r5996-선별과-무작위-배정에-필요한-신뢰도별-행동을-고정했다)에서 동일한 정보와 신뢰도를 적용한 조건을 확인한다.

## R5997 두 기억이 엇갈릴 때만 신뢰를 낮춰도 무작위 선별을 이기지 못했다

[선별 효과](experience-trust-followup.md#r5997-두-기억이-엇갈릴-때만-신뢰를-낮춰도-무작위-선별을-이기지-못했다)에서 정확한 무작위 배정과 신뢰 규칙의 성과를 비교한다.

## R5998 선별 비용과 무작위 배정 수를 복원하고 두 기억의 동시 오답을 확인했다

[검산](experience-trust-followup.md#r5998-선별-비용과-무작위-배정-수를-복원하고-두-기억의-동시-오답을-확인했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R5999 두 분야 모두에서 동일한 사실을 두 방식으로 표현했다

[대응 구절](experience-trust-followup.md#r5999-두-분야-모두에서-동일한-사실을-두-방식으로-표현했다)에서 문구 대응과 순서를 확인한다.

## R6000 Qwen에서 같은 사실을 말하는 긍정문과 부정문을 읽었다

[표현 추출](experience-trust-followup.md#r6000-qwen에서-같은-사실을-말하는-긍정문과-부정문을-읽었다)에서 같은 모델의 두 표현과 실행 조건을 확인한다.

## R6001 Gemma에서 같은 사실을 말하는 긍정문과 부정문을 읽었다

[표현 추출](experience-trust-followup.md#r6001-gemma에서-같은-사실을-말하는-긍정문과-부정문을-읽었다)에서 같은 모델의 두 표현과 실행 조건을 확인한다.

## R6002 같은 문구 조건과 양쪽 표현을 추가로 제공하는 대조를 고정했다

[대응 분석](experience-trust-followup.md#r6002-같은-문구-조건과-양쪽-표현을-추가로-제공하는-대조를-고정했다)에서 주체 표현과 규칙별 가정을 확인한다.

## R6003 같은 사건을 부정문으로 표현하면 두 기억의 동시 오답이 늘었다

[대응 결과](experience-trust-followup.md#r6003-같은-사건을-부정문으로-표현하면-두-기억의-동시-오답이-늘었다)에서 구절 해석과 복구 비용을 구분한다.

## R6004 두 문형의 부호와 단측 확률 및 비용을 별도로 검산했다

[검산](experience-trust-followup.md#r6004-두-문형의-부호와-단측-확률-및-비용을-별도로-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R6005 실제 단말을 확인하기 전 두 관측 결과에 대한 역할 기억을 준비했다

[역할 검사](experience-trust-followup.md#r6005-실제-단말을-확인하기-전-두-관측-결과에-대한-역할-기억을-준비했다)에서 입력과 기대 신뢰도를 확인한다.

## R6006 Qwen에서 참조 결과를 반대로 썼다가 복구했다

[쓰기 재실행](experience-trust-followup.md#r6006-qwen에서-참조-결과를-반대로-썼다가-복구했다)에서 내부 상태의 복구와 실제 모델에서의 점검 범위를 확인한다.

## R6007 Gemma에서 참조 결과를 반대로 썼다가 복구했다

[쓰기 재실행](experience-trust-followup.md#r6007-gemma에서-참조-결과를-반대로-썼다가-복구했다)에서 내부 상태의 복구와 실제 모델에서의 점검 범위를 확인한다.

## R6008 같은 정보로 두 검사 결과에 대한 수리 선택을 고정했다

[예측](experience-trust-followup.md#r6008-같은-정보로-두-검사-결과에-대한-수리-선택을-고정했다)에서 직접 계산과 내부 읽기의 관측 예산을 확인한다.

## R6009 참조 검사 한 번을 공유하면 복구 비용이 줄었지만 이전 경험은 행동을 바꾸지 않았다

[검사 가치](experience-trust-followup.md#r6009-참조-검사-한-번을-공유하면-복구-비용이-줄었지만-이전-경험은-행동을-바꾸지-않았다)에서 과거와 검사 신호의 기여를 비교한다.

## R6010 검사만 쓸 때와 과거를 함께 쓸 때의 확률 차이가 행동에 전해지지 않았다

[사후 분해](experience-trust-followup.md#r6010-검사만-쓸-때와-과거를-함께-쓸-때의-확률-차이가-행동에-전해지지-않았다)에서 공유 검사 비용과 조건부 제곱오차를 확인한다.

## R6011 역할 오즈와 검사 및 수리 결과를 다른 계산으로 검증했다

[검산](experience-trust-followup.md#r6011-역할-오즈와-검사-및-수리-결과를-다른-계산으로-검증했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R6012 검사 오류 25%를 판독 시점에 반영했다

[재보정](experience-trust-followup.md#r6012-검사-오류-25를-판독-시점에-반영했다)에서 이전 근거를 고정한 범위를 확인한다.

## R6013 Qwen의 역할 쓰기에 검사 신뢰도 75%를 적용했다

[재보정 쓰기](experience-trust-followup.md#r6013-qwen의-역할-쓰기에-검사-신뢰도-75를-적용했다)에서 복구와 전체 재실행 범위를 확인한다.

## R6014 Gemma의 역할 쓰기에 검사 신뢰도 75%를 적용했다

[재보정 쓰기](experience-trust-followup.md#r6014-gemma의-역할-쓰기에-검사-신뢰도-75를-적용했다)에서 복구와 전체 재실행 범위를 확인한다.

## R6015 검사 결과를 받지 않는 대조의 행동이 같음을 확인했다

[행동 고정](experience-trust-followup.md#r6015-검사-결과를-받지-않는-대조의-행동이-같음을-확인했다)에서 비교군 사이의 차이를 확인한다.

## R6016 검사 오류를 알려주자 과거 기억은 충돌 상황에서 잘못된 처리를 막았다

[재보정 결과](experience-trust-followup.md#r6016-검사-오류를-알려주자-과거-기억은-충돌-상황에서-잘못된-처리를-막았다)에서 선택 변화와 비용을 비교한다.

## R6017 충돌과 일치의 기여를 별도로 집계하고 확률과 행동을 검산했다

[검산](experience-trust-followup.md#r6017-충돌과-일치의-기여를-별도로-집계하고-확률과-행동을-검산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R6018 어떤 조건에서 과거 역할을 함께 쓰면 손해인지 계산했다

[비용 경계](experience-trust-followup.md#r6018-어떤-조건에서-과거-역할을-함께-쓰면-손해인지-계산했다)에서 경계값과 적용 조건을 확인한다.

## R6019 새로운 역할 64쌍을 과거 검증과 평가에 따로 배정했다

[독립 역할](experience-trust-followup.md#r6019-새로운-역할-64쌍을-과거-검증과-평가에-따로-배정했다)에서 각 구절과 분리 범위를 확인한다.

## R6020 Qwen의 미학습 구절에서 주체 표현을 기록했다

[주체 입력](experience-trust-followup.md#r6020-qwen의-미학습-구절에서-주체-표현을-기록했다)에서 표현 추출과 비용을 확인한다.

## R6021 Gemma의 미학습 구절에서 주체 표현을 기록했다

[주체 입력](experience-trust-followup.md#r6021-gemma의-미학습-구절에서-주체-표현을-기록했다)에서 표현 추출과 비용을 확인한다.

## R6022 과거 기록과 참조 검사의 신뢰도를 분리하기 위한 검증 이력을 만들었다

[관측](experience-trust-followup.md#r6022-과거-기록과-참조-검사의-신뢰도를-분리하기-위한-검증-이력을-만들었다)에서 보정·평가 쌍과 검증 과정의 분리를 확인한다.

## R6023 과거와 검사의 일치 및 충돌 빈도에서 역할 추정치를 고정했다

[적중률 추정](experience-trust-followup.md#r6023-과거와-검사의-일치-및-충돌-빈도에서-역할-추정치를-고정했다)에서 미래 상황을 보지 않고 가능한 조합의 출력을 만드는 방법을 확인한다.

## R6024 Qwen에 검증 이력에서 추정한 역할 신뢰도를 기록했다

[내부 쓰기](experience-trust-followup.md#r6024-qwen에-검증-이력에서-추정한-역할-신뢰도를-기록했다)에서 추정치와 검사 결과가 상태를 바꾼 입력 수를 확인한다.

## R6025 Gemma에 검증 이력에서 추정한 역할 신뢰도를 기록했다

[내부 쓰기](experience-trust-followup.md#r6025-gemma에-검증-이력에서-추정한-역할-신뢰도를-기록했다)에서 추정치와 검사 결과가 상태를 바꾼 입력 수를 확인한다.

## R6026 숨긴 네 환경과 과거 이력별로 가능한 수리 선택을 고정했다

[행동 고정](experience-trust-followup.md#r6026-숨긴-네-환경과-과거-이력별로-가능한-수리-선택을-고정했다)에서 판독 방식과 채점 전 검사를 확인한다.

## R6027 신뢰도를 숨겨도 더 나은 신호를 가려냈지만 검증 비용을 회수하지 못했다

[결과](experience-trust-followup.md#r6027-신뢰도를-숨겨도-더-나은-신호를-가려냈지만-검증-비용을-회수하지-못했다)에서 추정된 신뢰의 변화와 같은 검사 예산의 최종 손실을 구분한다.

## R6028 네 환경의 검증 이력과 실제 복구 상태를 독립적으로 재구성했다

[검산](experience-trust-followup.md#r6028-네-환경의-검증-이력과-실제-복구-상태를-독립적으로-재구성했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R6029 검사 결과를 보기 전에 확인 기회를 어느 쪽에 쓸지 정했다

[배정](experience-trust-followup.md#r6029-검사-결과를-보기-전에-확인-기회를-어느-쪽에-쓸지-정했다)에서 조건부 예상 비용과 검사 기회 배분을 확인한다.

## R6030 공유할 검사를 미리 고르면 비용이 줄었으나 고비용 도구 우선 검사를 넘지 못했다

[배정 성과](experience-trust-followup.md#r6030-공유할-검사를-미리-고르면-비용이-줄었으나-고비용-도구-우선-검사를-넘지-못했다)에서 선택적 검사의 손익과 같은 검사 대조를 확인한다.

## R6031 고정된 두 복구 규칙 중 선택만 바꿔서는 채택 여지가 없었다

[선택 한계](experience-trust-followup.md#r6031-고정된-두-복구-규칙-중-선택만-바꿔서는-채택-여지가-없었다)에서 사후에 더 유리한 선택을 했을 때의 비용 하한을 확인한다.

## R6032 검사 배정과 두 선택의 손실 하한을 독립적으로 계산했다

[검산](experience-trust-followup.md#r6032-검사-배정과-두-선택의-손실-하한을-독립적으로-계산했다)에서 원본 대조와 별도 계산 범위를 확인한다.

## R6033 첫 실패를 확인한 후 적용할 과거와 새 근거의 조합을 정했다

[검증 기록](experience-trust-followup.md#r6033-첫-실패를-확인한-후-적용할-과거와-새-근거의-조합을-정했다)에서 검증 이력과 첫 방향을 합친 역할 추정식을 확인한다.

## R6034 Qwen에 첫 복구에서 얻은 역할 근거를 썼다가 바로잡았다

[검증 기록](experience-trust-followup.md#r6034-qwen에-첫-복구에서-얻은-역할-근거를-썼다가-바로잡았다)에서 Qwen의 정정 및 전체 실행 비교를 확인한다.

## R6035 Gemma에 첫 복구에서 얻은 역할 근거를 썼다가 바로잡았다

[검증 기록](experience-trust-followup.md#r6035-gemma에-첫-복구에서-얻은-역할-근거를-썼다가-바로잡았다)에서 Gemma의 정정 및 전체 실행 비교를 확인한다.

## R6036 추가로 확인하지 못한 실패에 대한 일곱 가지 행동을 고정했다

[검증 기록](experience-trust-followup.md#r6036-추가로-확인하지-못한-실패에-대한-일곱-가지-행동을-고정했다)에서 단순 선택과 직접 결합이 같은 조건을 확인한다.

## R6037 첫 진단을 공유하면 나아졌지만 과거 검증 비용까지 회수하지는 못했다

[검증 기록](experience-trust-followup.md#r6037-첫-진단을-공유하면-나아졌지만-과거-검증-비용까지-회수하지는-못했다)에서 첫 방향과 과거 검증의 추가 효과를 확인한다.

## R6038 과거 역할을 완벽하게 알아도 검증 비용을 회수할 수 있는지 계산했다

[검증 기록](experience-trust-followup.md#r6038-과거-역할을-완벽하게-알아도-검증-비용을-회수할-수-있는지-계산했다)에서 검증 비용의 영향과 공유 이득이 사라지는 조건을 확인한다.

## R6039 어느 경로로 복구해도 다음 묶음에서 쓸 같은 관측을 얻었다

[검증 기록](experience-trust-followup.md#r6039-어느-경로로-복구해도-다음-묶음에서-쓸-같은-관측을-얻었다)에서 검증 기회를 별도로 쓰지 않고 실제 복구 후 얻는 근거를 확인한다.

## R6040 시간 순서를 지켜 개별 기록과 속성별 통계를 구성했다

[검증 기록](experience-trust-followup.md#r6040-시간-순서를-지켜-개별-기록과-속성별-통계를-구성했다)에서 시점별로 쓴 증거와 자료 분리를 확인한다.

## R6041 Qwen에서 보이지 않는 방향 신뢰도를 추정하도록 학습했다

[검증 기록](experience-trust-followup.md#r6041-qwen에서-보이지-않는-방향-신뢰도를-추정하도록-학습했다)에서 Qwen의 학습 및 정정 결과를 확인한다.

## R6042 Gemma에서 보이지 않는 방향 신뢰도를 추정하도록 학습했다

[검증 기록](experience-trust-followup.md#r6042-gemma에서-보이지-않는-방향-신뢰도를-추정하도록-학습했다)에서 Gemma의 학습 및 정정 결과를 확인한다.

## R6043 이전 묶음까지의 정보만 사용해 공유 여부를 고정했다

[검증 기록](experience-trust-followup.md#r6043-이전-묶음까지의-정보만-사용해-공유-여부를-고정했다)에서 보정과 검사 선택식을 확인한다.

## R6044 신뢰도를 가리자 관계를 구분했지만 관계가 사라진 뒤에도 과거를 썼다

[검증 기록](experience-trust-followup.md#r6044-신뢰도를-가리자-관계를-구분했지만-관계가-사라진-뒤에도-과거를-썼다)에서 관계 판별의 이득과 과도한 공유 실패를 확인한다.

## R6045 실제 거부를 이용한 관측과 미래 정보 차단을 따로 검산했다

[검증 기록](experience-trust-followup.md#r6045-실제-거부를-이용한-관측과-미래-정보-차단을-따로-검산했다)에서 시점과 비용의 검산을 확인한다.

## R6046 관계가 사라진 뒤 돌아오는 학습 사례와 별도 평가 흐름을 만들었다

[검증 기록](experience-trust-followup.md#r6046-관계가-사라진-뒤-돌아오는-학습-사례와-별도-평가-흐름을-만들었다)에서 이전 실험과 달라진 학습 사례와 새 평가 조건을 확인한다.

## R6047 Qwen에서 소실 사례로 다시 학습하고 이전 어댑터를 함께 실행했다

[검증 기록](experience-trust-followup.md#r6047-qwen에서-소실-사례로-다시-학습하고-이전-어댑터를-함께-실행했다)에서 Qwen의 이전 및 새 판독 실행을 확인한다.

## R6048 Gemma에서 소실 사례로 다시 학습하고 이전 어댑터를 함께 실행했다

[검증 기록](experience-trust-followup.md#r6048-gemma에서-소실-사례로-다시-학습하고-이전-어댑터를-함께-실행했다)에서 Gemma의 이전 및 새 판독 실행을 확인한다.

## R6049 이전 모델과 새 모델 및 일곱 상태 직접 계산의 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6049-이전-모델과-새-모델-및-일곱-상태-직접-계산의-선택을-고정했다)에서 새 직접 대조와 고정한 조건을 확인한다.

## R6050 관계가 사라지면 덜 믿게 됐지만 다시 쓸 때의 기준은 넘지 못했다

[검증 기록](experience-trust-followup.md#r6050-관계가-사라지면-덜-믿게-됐지만-다시-쓸-때의-기준은-넘지-못했다)에서 소실과 복원에서 선택이 달라진 정도를 확인한다.

## R6051 유지 조건에서 직접 계산을 얼마나 더 개선할 여지가 있는지 추정했다

[검증 기록](experience-trust-followup.md#r6051-유지-조건에서-직접-계산을-얼마나-더-개선할-여지가-있는지-추정했다)에서 같은 정보와 행동에서 직접 계산의 개선 여지를 확인한다.

## R6052 소실과 복원 구간의 선택 및 비용을 다시 계산했다

[검증 기록](experience-trust-followup.md#r6052-소실과-복원-구간의-선택-및-비용을-다시-계산했다)에서 관측 시점과 복원 결과의 검산을 확인한다.

## R6053 관계 소실 시작과 이전 관측을 맞춘 새 흐름을 만들었다

[검증 기록](experience-trust-followup.md#r6053-관계-소실-시작과-이전-관측을-맞춘-새-흐름을-만들었다)에서 소실 시작점과 복원 직전 경험의 일치를 확인한다.

## R6054 Qwen에서 저장한 두 어댑터로 마지막 여덟 묶음을 판독했다

[검증 기록](experience-trust-followup.md#r6054-qwen에서-저장한-두-어댑터로-마지막-여덟-묶음을-판독했다)에서 Qwen의 고정 어댑터 실행을 확인한다.

## R6055 Gemma에서 저장한 두 어댑터로 마지막 여덟 묶음을 판독했다

[검증 기록](experience-trust-followup.md#r6055-gemma에서-저장한-두-어댑터로-마지막-여덟-묶음을-판독했다)에서 Gemma의 고정 어댑터 실행을 확인한다.

## R6056 새 관측을 얻기 전 판단이 두 조건에서 일치했다

[검증 기록](experience-trust-followup.md#r6056-새-관측을-얻기-전-판단이-두-조건에서-일치했다)에서 조건 사이의 최초 판단 검사를 확인한다.

## R6057 관계가 돌아오면 공유가 늘었지만 여덟 묶음 평균이 기준에 미달했다

[검증 기록](experience-trust-followup.md#r6057-관계가-돌아오면-공유가-늘었지만-여덟-묶음-평균이-기준에-미달했다)에서 다시 신뢰하기까지 걸리는 시간과 오판 비용을 확인한다.

## R6058 복원 판단과 마지막 구간의 복구 비용을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6058-복원-판단과-마지막-구간의-복구-비용을-독립-검산했다)에서 새 표본에서의 독립 검산을 확인한다.

## R6059 새 이력에 활성 관계와 보류 관계를 함께 기록했다

[검증 기록](experience-trust-followup.md#r6059-새-이력에-활성-관계와-보류-관계를-함께-기록했다)에서 복원 이전에 어떤 기록까지 볼 수 있는지 확인한다.

## R6060 Qwen에서 갱신과 내부 쓰기를 같이 학습했다

[검증 기록](experience-trust-followup.md#r6060-qwen에서-갱신과-내부-쓰기를-같이-학습했다)에서 Qwen의 가중치와 정정 후 복원을 확인한다.

## R6061 Gemma에서도 같은 기록과 학습 순서를 사용했다

[검증 기록](experience-trust-followup.md#r6061-gemma에서도-같은-기록과-학습-순서를-사용했다)에서 Gemma의 가중치와 정정 후 복원을 확인한다.

## R6062 재활성화 효과와 일반 문항 간섭을 분리했다

[검증 기록](experience-trust-followup.md#r6062-재활성화-효과와-일반-문항-간섭을-분리했다)에서 대조의 분리와 강제 적용의 간섭을 확인한다.

## R6063 열여섯 방법의 재사용 결정을 채점 전에 고정했다

[검증 기록](experience-trust-followup.md#r6063-열여섯-방법의-재사용-결정을-채점-전에-고정했다)에서 채점 전 선택과 보정 계수를 확인한다.

## R6064 관계가 돌아온 경우와 사라진 경우의 구분이 두 모델에서 기준을 넘었다

[검증 기록](experience-trust-followup.md#r6064-관계가-돌아온-경우와-사라진-경우의-구분이-두-모델에서-기준을-넘었다)에서 네 가지 사전 기준과 전체 복구 비용을 확인한다.

## R6065 반응 차이가 커진 이유와 복원 비용을 나눠 봤다

[검증 기록](experience-trust-followup.md#r6065-반응-차이가-커진-이유와-복원-비용을-나눠-봤다)에서 비용 변화가 어느 선택에서 생겼는지 확인한다.

## R6066 기억 입력과 실제 검사 결과로 채택 판정을 재계산했다

[검증 기록](experience-trust-followup.md#r6066-기억-입력과-실제-검사-결과로-채택-판정을-재계산했다)에서 관측 시점과 판정을 확인한다.

## R6067 같은 이력 뒤에 정반대 관계와 다른 속성을 배치했다

[검증 기록](experience-trust-followup.md#r6067-같은-이력-뒤에-정반대-관계와-다른-속성을-배치했다)에서 관계 변경과 입력 자료를 확인한다.

## R6068 동결한 Qwen에서 마지막 여덟 묶음만 다시 판독했다

[검증 기록](experience-trust-followup.md#r6068-동결한-qwen에서-마지막-여덟-묶음만-다시-판독했다)에서 다시 학습하지 않은 Qwen의 출력을 확인한다.

## R6069 동결한 Gemma에서 같은 과거를 입력했다

[검증 기록](experience-trust-followup.md#r6069-동결한-gemma에서-같은-과거를-입력했다)에서 같은 기록을 입력한 Gemma의 출력을 확인한다.

## R6070 같은 과거에 대한 아홉 방식의 첫 판단을 확인했다

[검증 기록](experience-trust-followup.md#r6070-같은-과거에-대한-아홉-방식의-첫-판단을-확인했다)에서 첫 판단과 동결한 보정 계수를 확인한다.

## R6071 원래 관계가 돌아오면 유리하고 새 관계가 생기면 불리했다

[검증 기록](experience-trust-followup.md#r6071-원래-관계가-돌아오면-유리하고-새-관계가-생기면-불리했다)에서 옛 관계의 복귀와 새로운 관계 출현의 차이를 확인한다.

## R6072 단말 상태부터 다시 계산해 복원의 이득과 손해를 확인했다

[검증 기록](experience-trust-followup.md#r6072-단말-상태부터-다시-계산해-복원의-이득과-손해를-확인했다)에서 같은 이력과 독립 판정의 일치를 확인한다.

## R6073 복원 이후의 관측으로 두 예측을 비교할 새 표본을 만들었다

[검증 기록](experience-trust-followup.md#r6073-복원-이후의-관측으로-두-예측을-비교할-새-표본을-만들었다)에서 과거와 새 이력의 분리를 확인한다.

## R6074 Qwen에서 과거 우선과 균등 재활성화의 예측을 함께 얻었다

[검증 기록](experience-trust-followup.md#r6074-qwen에서-과거-우선과-균등-재활성화의-예측을-함께-얻었다)에서 Qwen의 두 예측을 확인한다.

## R6075 Gemma에서도 원래 전이와 내부 쓰기를 유지했다

[검증 기록](experience-trust-followup.md#r6075-gemma에서도-원래-전이와-내부-쓰기를-유지했다)에서 Gemma의 두 예측을 확인한다.

## R6076 현재까지 관측된 기록으로 두 예측에 줄 비중을 정했다

[검증 기록](experience-trust-followup.md#r6076-현재까지-관측된-기록으로-두-예측에-줄-비중을-정했다)에서 실제 관측과 다음 선택 사이의 순서를 확인한다.

## R6077 재검증은 교체 손해를 일부 줄였지만 고정 혼합 대비 이득이 작았다

[검증 기록](experience-trust-followup.md#r6077-재검증은-교체-손해를-일부-줄였지만-고정-혼합-대비-이득이-작았다)에서 평균 절감과 조건별 손해를 확인한다.

## R6078 관측 전에 쓰인 비중과 채택 기준을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6078-관측-전에-쓰인-비중과-채택-기준을-독립-검산했다)에서 사후 관측 차단과 비용 및 채택 판정을 확인한다.

## R6079 두 필드 중 하나만 실패하는 실제 라이브러리 호출을 만들었다

[검증 기록](experience-trust-followup.md#r6079-두-필드-중-하나만-실패하는-실제-라이브러리-호출을-만들었다)에서 실제 과거 수리와 보류된 시험 자료를 확인한다.

## R6080 Qwen에서 오류 문장과 선택지 순서별로 내부 표현을 읽었다

[검증 기록](experience-trust-followup.md#r6080-qwen에서-오류-문장과-선택지-순서별로-내부-표현을-읽었다)에서 Qwen의 원래 입력과 점수를 확인한다.

## R6081 Gemma에서 같은 문장의 기본 판독을 확보했다

[검증 기록](experience-trust-followup.md#r6081-gemma에서-같은-문장의-기본-판독을-확보했다)에서 Gemma의 원래 입력과 점수를 확인한다.

## R6082 개별 오류와 두 수리 기록의 관계를 Qwen에 따로 썼다

[검증 기록](experience-trust-followup.md#r6082-개별-오류와-두-수리-기록의-관계를-qwen에-따로-썼다)에서 Qwen의 두 쓰기 방향과 실제 개입을 확인한다.

## R6083 Gemma에서 같은 신호와 학습 일정으로 두 방향을 훈련했다

[검증 기록](experience-trust-followup.md#r6083-gemma에서-같은-신호와-학습-일정으로-두-방향을-훈련했다)에서 Gemma의 훈련과 실제 개입을 확인한다.

## R6084 여덟 방식의 예측과 검사 대상을 먼저 결정했다

[검증 기록](experience-trust-followup.md#r6084-여덟-방식의-예측과-검사-대상을-먼저-결정했다)에서 보정과 검사 선택 및 일반 문항 간섭을 확인한다.

## R6085 구매한 검사만 실행하고 실제 필드 교체 결과를 저장했다

[검증 기록](experience-trust-followup.md#r6085-구매한-검사만-실행하고-실제-필드-교체-결과를-저장했다)에서 실제 검사 및 수리 응답을 확인한다.

## R6086 기본 판독보다 첫 예측은 늘었지만 새 오류 비용과 외부 대조를 넘지 못했다

[검증 기록](experience-trust-followup.md#r6086-기본-판독보다-첫-예측은-늘었지만-새-오류-비용과-외부-대조를-넘지-못했다)에서 여덟 방식의 오차와 새 오류 비용을 확인한다.

## R6087 수리 대상과 상태 정정 및 검사 비용을 별도 계산으로 확인했다

[검증 기록](experience-trust-followup.md#r6087-수리-대상과-상태-정정-및-검사-비용을-별도-계산으로-확인했다)에서 선택별 실제 결과와 독립 판정을 확인한다.

## R6088 동일한 검사 위치와 이전에 없던 문장으로 결과를 나눴다

[검증 기록](experience-trust-followup.md#r6088-동일한-검사-위치와-이전에-없던-문장으로-결과를-나눴다)에서 문장 중복과 과거 기억에 의한 오판을 확인한다.

## R6089 처음 선택과 검사 대상을 분리했다

[검증 기록](experience-trust-followup.md#r6089-처음-선택과-검사-대상을-분리했다)에서 선택과 검사 위치의 독립적인 변경을 확인한다.

## R6090 잘못 연결한 기억에서는 충돌을 검사하는 편이 나았다

[검증 기록](experience-trust-followup.md#r6090-잘못-연결한-기억에서는-충돌을-검사하는-편이-나았다)에서 잘못된 연결과 검사 규칙별 결과를 확인한다.

## R6091 한 번의 검사로 가능한 수리 상한을 검산했다

[검증 기록](experience-trust-followup.md#r6091-한-번의-검사로-가능한-수리-상한을-검산했다)에서 위치에 따른 수리 상한과 정정 결과를 확인한다.

## R6092 수리 기록이 연결된 방향을 구분할 검사를 정했다

[검증 기록](experience-trust-followup.md#r6092-수리-기록이-연결된-방향을-구분할-검사를-정했다)에서 반전 전후의 두 확률과 검사 위치를 확인한다.

## R6093 검사한 한 건의 결과를 다른 요청에 적용했다

[검증 기록](experience-trust-followup.md#r6093-검사한-한-건의-결과를-다른-요청에-적용했다)에서 다른 세 수리에 반영한 조건을 확인한다.

## R6094 공통 오류를 고치자 국소 오류가 다른 판단으로 번졌다

[검증 기록](experience-trust-followup.md#r6094-공통-오류를-고치자-국소-오류가-다른-판단으로-번졌다)에서 전체 반전의 회복과 국소 반전의 손해를 확인한다.

## R6095 관측한 근거와 대조군별 비용을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6095-관측한-근거와-대조군별-비용을-독립-검산했다)에서 두 판정의 재현과 표본 단위를 확인한다.

## R6096 기존 연산을 제외하고 실제 예외와 과거 수리를 수집했다

[검증 기록](experience-trust-followup.md#r6096-기존-연산을-제외하고-실제-예외와-과거-수리를-수집했다)에서 새 연산의 이름과 관측 범위를 확인한다.

## R6097 Qwen의 기존 어댑터를 그대로 새 연산에 적용했다

[검증 기록](experience-trust-followup.md#r6097-qwen의-기존-어댑터를-그대로-새-연산에-적용했다)에서 동결한 방향과 전체 모델 대조를 확인한다.

## R6098 Gemma의 기존 어댑터를 그대로 새 연산에 적용했다

[검증 기록](experience-trust-followup.md#r6098-gemma의-기존-어댑터를-그대로-새-연산에-적용했다)에서 동결한 방향과 전체 모델 대조를 확인한다.

## R6099 새 학습 없이 수리 확률과 검사 위치를 확정했다

[검증 기록](experience-trust-followup.md#r6099-새-학습-없이-수리-확률과-검사-위치를-확정했다)에서 검사 위치와 무관한 기억의 영향을 확인한다.

## R6100 선택한 검사를 실행하고 새 연산에서 필드 교체를 확인했다

[검증 기록](experience-trust-followup.md#r6100-선택한-검사를-실행하고-새-연산에서-필드-교체를-확인했다)에서 실제 검사 및 수리의 범위를 확인한다.

## R6101 새 연산에서도 비슷한 오류의 이득과 새로운 유형의 손해가 이어졌다

[검증 기록](experience-trust-followup.md#r6101-새-연산에서도-비슷한-오류의-이득과-새로운-유형의-손해가-이어졌다)에서 첫 판단과 검사 후 성능을 확인한다.

## R6102 정정 범위만 달리하여 같은 관측을 활용했다

[검증 기록](experience-trust-followup.md#r6102-정정-범위만-달리하여-같은-관측을-활용했다)에서 근거 범위에 따른 실행 결과를 확인한다.

## R6103 다른 출처를 분리해도 같은 출처 안의 오류가 번졌다

[검증 기록](experience-trust-followup.md#r6103-다른-출처를-분리해도-같은-출처-안의-오류가-번졌다)에서 두 채택 조건과 실제 차이를 확인한다.

## R6104 검사 위치와 메시지 반복을 분리해서 살펴봤다

[검증 기록](experience-trust-followup.md#r6104-검사-위치와-메시지-반복을-분리해서-살펴봤다)에서 검사 위치가 같을 때의 차이를 확인한다.

## R6105 모델의 표현과 갱신 결과를 독립 계산으로 대조했다

[검증 기록](experience-trust-followup.md#r6105-모델의-표현과-갱신-결과를-독립-계산으로-대조했다)에서 관측과 독립 검산 결과를 확인한다.

## R6106 과거 예외와 수리 대상의 현재 연결만 대조에 제공했다

[검증 기록](experience-trust-followup.md#r6106-과거-예외와-수리-대상의-현재-연결만-대조에-제공했다)에서 정책에 허용한 정보와 같은 검사 위치를 확인한다.

## R6107 관측으로 지지된 연결에 다른 사본의 순서를 맞췄다

[검증 기록](experience-trust-followup.md#r6107-관측으로-지지된-연결에-다른-사본의-순서를-맞췄다)에서 사본 대조와 정보 가림 조건을 확인한다.

## R6108 같은 출처 안에서 부분 오류를 줄였지만 외부 판독도 개선됐다

[검증 기록](experience-trust-followup.md#r6108-같은-출처-안에서-부분-오류를-줄였지만-외부-판독도-개선됐다)에서 부분 반전의 개선과 직접 대조를 확인한다.

## R6109 같은 연결을 가려서 정정 전파가 중단되는지 확인했다

[검증 기록](experience-trust-followup.md#r6109-같은-연결을-가려서-정정-전파가-중단되는지-확인했다)에서 사본을 식별할 수 없는 경우의 동작을 확인한다.

## R6110 구별되지 않는 과거 경험을 포함한 새 연산을 고정했다

[검증 기록](experience-trust-followup.md#r6110-구별되지-않는-과거-경험을-포함한-새-연산을-고정했다)에서 세 번째 표본의 구성과 사전 기준을 확인한다.

## R6111 Qwen에서 기억을 쓸지 먼저 결정한 뒤 마지막 층을 실행했다

[검증 기록](experience-trust-followup.md#r6111-qwen에서-기억을-쓸지-먼저-결정한-뒤-마지막-층을-실행했다)에서 백본별 선택과 실제 내부 개입을 확인한다.

## R6112 Gemma에서 기억을 쓸지 먼저 결정한 뒤 마지막 층을 실행했다

[검증 기록](experience-trust-followup.md#r6112-gemma에서-기억을-쓸지-먼저-결정한-뒤-마지막-층을-실행했다)에서 백본별 선택과 실제 내부 개입을 확인한다.

## R6113 열세 방식의 확률과 두 가지 검사 위치를 고정했다

[검증 기록](experience-trust-followup.md#r6113-열세-방식의-확률과-두-가지-검사-위치를-고정했다)에서 선택과 검사 위치 및 일반 문항의 영향을 확인한다.

## R6114 각자 고른 위치와 기본 모델이 고른 위치에서 수리 결과를 비교했다

[검증 기록](experience-trust-followup.md#r6114-각자-고른-위치와-기본-모델이-고른-위치에서-수리-결과를-비교했다)에서 검사별 실제 성공과 예외 메시지를 확인한다.

## R6115 선택적 결합은 처음 판단을 개선했지만 항상 결합할 때의 비용과 같았다

[검증 기록](experience-trust-followup.md#r6115-선택적-결합은-처음-판단을-개선했지만-항상-결합할-때의-비용과-같았다)에서 확률 오차와 추가 검사 비용을 확인한다.

## R6116 같은 문장을 구별할 수 없는 상태에서 정정 정책을 다시 실행했다

[검증 기록](experience-trust-followup.md#r6116-같은-문장을-구별할-수-없는-상태에서-정정-정책을-다시-실행했다)에서 다섯 갱신 방식에서 공유한 관측을 확인한다.

## R6117 기록 대조가 부분 오류를 줄였지만 정상 기록에서 한계를 보였다

[검증 기록](experience-trust-followup.md#r6117-기록-대조가-부분-오류를-줄였지만-정상-기록에서-한계를-보였다)에서 새 연산에서의 정정 기준 통과 여부를 확인한다.

## R6118 관측만으로 구별할 수 없는 오류와 추가 계산을 분리했다

[검증 기록](experience-trust-followup.md#r6118-관측만으로-구별할-수-없는-오류와-추가-계산을-분리했다)에서 식별 한계와 관측별 비용을 확인한다.

## R6119 임계값과 검사 응답 및 표본별 정정 판정을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6119-임계값과-검사-응답-및-표본별-정정-판정을-독립-검산했다)에서 관측 경계와 독립 판정을 확인한다.

## R6120 세 묶음의 같은 여덟 판독을 한 번씩 모았다

[검증 기록](experience-trust-followup.md#r6120-세-묶음의-같은-여덟-판독을-한-번씩-모았다)에서 세 표본에 사용한 판독과 이름을 확인한다.

## R6121 정답을 미리 주고 기존 판독으로 가능한 최고 정답 수를 계산했다

[검증 기록](experience-trust-followup.md#r6121-정답을-미리-주고-기존-판독으로-가능한-최고-정답-수를-계산했다)에서 같은 자료와 검사 횟수에서 이론적 상한을 확인한다.

## R6122 첫 Gemma 시험에서는 네 판독을 어떻게 혼합해도 두 기준을 함께 넘지 못했다

[검증 기록](experience-trust-followup.md#r6122-첫-gemma-시험에서는-네-판독을-어떻게-혼합해도-두-기준을-함께-넘지-못했다)에서 짝 표준오차까지 고려한 제한을 확인한다.

## R6123 합을 기준으로 다시 최적화해 판독 한계를 검산했다

[검증 기록](experience-trust-followup.md#r6123-합을-기준으로-다시-최적화해-판독-한계를-검산했다)에서 경계 사례와 두 최적화 계산의 일치를 확인한다.

## R6124 마지막 층의 관계 정보를 여덟 좌표 집단으로 나눴다

[검증 기록](experience-trust-followup.md#r6124-마지막-층의-관계-정보를-여덟-좌표-집단으로-나눴다)에서 여덟 개의 관계 값과 자료 분리를 확인한다.

## R6125 Qwen에 집단별 관계 크기를 적용하고 외부 대조도 훈련했다

[검증 기록](experience-trust-followup.md#r6125-qwen에-집단별-관계-크기를-적용하고-외부-대조도-훈련했다)에서 변수 수와 실제 개입 및 학습 시간을 확인한다.

## R6126 Gemma에 집단별 관계 크기를 적용하고 외부 대조도 훈련했다

[검증 기록](experience-trust-followup.md#r6126-gemma에-집단별-관계-크기를-적용하고-외부-대조도-훈련했다)에서 변수 수와 실제 개입 및 학습 시간을 확인한다.

## R6127 새 판독 일곱 가지와 이전 여덟 가지의 검사 위치를 확정했다

[검증 기록](experience-trust-followup.md#r6127-새-판독-일곱-가지와-이전-여덟-가지의-검사-위치를-확정했다)에서 각 판독의 확률 보정과 검사 위치를 확인한다.

## R6128 세 표본에서 열다섯 방식의 수리와 검사 위치 효과를 비교했다

[검증 기록](experience-trust-followup.md#r6128-세-표본에서-열다섯-방식의-수리와-검사-위치-효과를-비교했다)에서 검사 응답과 필드별 교체 내역을 확인한다.

## R6129 여덟 관계 값은 기존 결합보다 확률 오차를 낮추지 못했다

[검증 기록](experience-trust-followup.md#r6129-여덟-관계-값은-기존-결합보다-확률-오차를-낮추지-못했다)에서 전체 성능과 각 대조 조건의 판정을 확인한다.

## R6130 세 표본의 점수와 기억 연결 복원을 나누어 확인했다

[검증 기록](experience-trust-followup.md#r6130-세-표본의-점수와-기억-연결-복원을-나누어-확인했다)에서 표본별 비용과 상태 복원 및 간섭을 확인한다.

## R6131 집단 투영과 열다섯 판독에서의 검사 및 판정을 검산했다

[검증 기록](experience-trust-followup.md#r6131-집단-투영과-열다섯-판독에서의-검사-및-판정을-검산했다)에서 투영과 예측 복원 및 독립 판정을 확인한다.

## R6132 문자 유사도 차이가 작은 경우와 과거 문장이 같은 경우를 분리했다

[검증 기록](experience-trust-followup.md#r6132-문자-유사도-차이가-작은-경우와-과거-문장이-같은-경우를-분리했다)에서 정답을 제외한 집단 분류를 확인한다.

## R6133 관계 쓰기만 제거하고 첫 선택이 바뀐 방향을 집계했다

[검증 기록](experience-trust-followup.md#r6133-관계-쓰기만-제거하고-첫-선택이-바뀐-방향을-집계했다)에서 첫 판단을 바로잡거나 놓친 수를 확인한다.

## R6134 모호할 때 관계를 더 신뢰하자는 가설은 지지되지 않았다

[검증 기록](experience-trust-followup.md#r6134-모호할-때-관계를-더-신뢰하자는-가설은-지지되지-않았다)에서 쌍별 첫 정확도 및 같은 위치 검사의 차이를 확인한다.

## R6135 첫 선택과 실제 검사 영수증으로 관계 효과를 재계산했다

[검증 기록](experience-trust-followup.md#r6135-첫-선택과-실제-검사-영수증으로-관계-효과를-재계산했다)에서 영수증 기반 집계와 임계값을 확인한다.

## R6136 같은 예외와 같은 관측을 만드는 경쟁 원인 두 개를 구성했다

[검증 기록](experience-trust-followup.md#r6136-같은-예외와-같은-관측을-만드는-경쟁-원인-두-개를-구성했다)에서 예외가 동일한 환경의 구성과 실제 관측 범위를 확인한다.

## R6137 이전 관측에서 구별할 수 없는 가설을 함께 유지했다

[검증 기록](experience-trust-followup.md#r6137-이전-관측에서-구별할-수-없는-가설을-함께-유지했다)에서 최소 불일치 가설과 검사 선택을 확인한다.

## R6138 검사 대상 한 건을 제외한 뒤 실제 수리를 실행했다

[검증 기록](experience-trust-followup.md#r6138-검사-대상-한-건을-제외한-뒤-실제-수리를-실행했다)에서 실제 개입과 간접적으로 복구한 요청을 확인한다.

## R6139 과거 재검사는 절반을 맞히고 구별 검사는 전부 복구했다

[검증 기록](experience-trust-followup.md#r6139-과거-재검사는-절반을-맞히고-구별-검사는-전부-복구했다)에서 정상 기록과 한 건 오류에서 관측의 가치를 확인한다.

## R6140 새 검사 자체가 틀리면 결론이 뒤집히는 한계를 확인했다

[검증 기록](experience-trust-followup.md#r6140-새-검사-자체가-틀리면-결론이-뒤집히는-한계를-확인했다)에서 식별 가능성과 새 검사 오류의 영향을 확인한다.

## R6141 구매한 검사만 보고 다음 행동을 정했다

[검증 기록](experience-trust-followup.md#r6141-구매한-검사만-보고-다음-행동을-정했다)에서 구매 계획을 확인한다.

## R6142 같은 오류를 공유하는 출처를 따로 구성했다

[검증 기록](experience-trust-followup.md#r6142-같은-오류를-공유하는-출처를-따로-구성했다)에서 보고 반전 조합을 확인한다.

## R6143 검사 순서를 따라가며 실제 필드를 교체했다

[검증 기록](experience-trust-followup.md#r6143-검사-순서를-따라가며-실제-필드를-교체했다)에서 검사 순서와 수리 응답을 확인한다.

## R6144 보고 오류율을 알 때는 필요한 만큼만 확인했다

[검증 기록](experience-trust-followup.md#r6144-보고-오류율을-알-때는-필요한-만큼만-확인했다)에서 보정된 검사 비용을 확인한다.

## R6145 신뢰도를 잘못 가정하면 평균 이득이 사라졌다

[검증 기록](experience-trust-followup.md#r6145-신뢰도를-잘못-가정하면-평균-이득이-사라졌다)에서 오보정 손해를 확인한다.

## R6146 복제된 보고는 오류를 낮추지 못했다

[검증 기록](experience-trust-followup.md#r6146-복제된-보고는-오류를-낮추지-못했다)에서 출처별 민감도와 구매 수 분포를 확인한다.

## R6147 모든 검사 중단 선택지와 실제 수리를 검산했다

[검증 기록](experience-trust-followup.md#r6147-모든-검사-중단-선택지와-실제-수리를-검산했다)에서 직접 계산의 하한과 모든 경로를 확인한다.

## R6148 검증했던 여섯 보고를 처음 보는 조합에 연결했다

[검증 기록](experience-trust-followup.md#r6148-검증했던-여섯-보고를-처음-보는-조합에-연결했다)에서 훈련과 시험 분리를 확인한다.

## R6149 Qwen3.5 0.8B 마지막 층에 보고와 관계를 썼다

[검증 기록](experience-trust-followup.md#r6149-qwen35-08b-마지막-층에-보고와-관계를-썼다)에서 내부 쓰기와 외부 신경망을 확인한다.

## R6150 Gemma 4 E2B 마지막 층에 보고와 관계를 썼다

[검증 기록](experience-trust-followup.md#r6150-gemma-4-e2b-마지막-층에-보고와-관계를-썼다)에서 내부 쓰기와 외부 신경망을 확인한다.

## R6151 훈련 기록만 집계한 대조와 구매 결정을 고정했다

[검증 기록](experience-trust-followup.md#r6151-훈련-기록만-집계한-대조와-구매-결정을-고정했다)에서 보고 신뢰도와 구매 결정을 확인한다.

## R6152 구매한 검사 결과로만 최종 수리를 실행했다

[검증 기록](experience-trust-followup.md#r6152-구매한-검사-결과로만-최종-수리를-실행했다)에서 교체와 추가 검사 응답을 확인한다.

## R6153 관계를 쓰면 첫 판단이 좋아졌지만 추가 검사 비용이 남았다

[검증 기록](experience-trust-followup.md#r6153-관계를-쓰면-첫-판단이-좋아졌지만-추가-검사-비용이-남았다)에서 비용 및 사전 판정을 확인한다.

## R6154 두 경로가 현재 보고를 지지할 때 확인이 지나쳤다

[검증 기록](experience-trust-followup.md#r6154-두-경로가-현재-보고를-지지할-때-확인이-지나쳤다)에서 오염과 복원 및 일반 문항 손해를 확인한다.

## R6155 독립 열거로 이득과 실패를 재검산했다

[검증 기록](experience-trust-followup.md#r6155-독립-열거로-이득과-실패를-재검산했다)에서 모형과 독립인 계산 및 원본을 확인한다.

## R6156 같은 보고를 믿어야 할 때와 뒤집어야 할 때를 짝지었다

[검증 기록](experience-trust-followup.md#r6156-같은-보고를-믿어야-할-때와-뒤집어야-할-때를-짝지었다)에서 반전된 이력과 실제 필드 검증을 확인한다.

## R6157 Qwen에서 같은 초기값과 갱신 횟수로 두 번 훈련했다

[검증 기록](experience-trust-followup.md#r6157-qwen에서-같은-초기값과-갱신-횟수로-두-번-훈련했다)에서 원본과 대칭 학습을 확인한다.

## R6158 Gemma에서 같은 초기값과 갱신 횟수로 두 번 훈련했다

[검증 기록](experience-trust-followup.md#r6158-gemma에서-같은-초기값과-갱신-횟수로-두-번-훈련했다)에서 원본과 대칭 학습을 확인한다.

## R6159 오류율을 알려주지 않고 검사 결정을 먼저 고정했다

[검증 기록](experience-trust-followup.md#r6159-오류율을-알려주지-않고-검사-결정을-먼저-고정했다)에서 두 방식의 구매 확률과 결정을 확인한다.

## R6160 구매한 응답과 실제 수리 결과를 분리했다

[검증 기록](experience-trust-followup.md#r6160-구매한-응답과-실제-수리-결과를-분리했다)에서 새 연산의 개입 기록을 확인한다.

## R6161 추가 반전이 늘면 항상 확인하는 쪽이 더 정확했다

[검증 기록](experience-trust-followup.md#r6161-추가-반전이-늘면-항상-확인하는-쪽이-더-정확했다)에서 두 분포의 가중 결과와 평균을 확인한다.

## R6162 방향에 따른 과잉 검사는 사라졌지만 변화를 놓쳤다

[검증 기록](experience-trust-followup.md#r6162-방향에-따른-과잉-검사는-사라졌지만-변화를-놓쳤다)에서 방향별 검사율과 채택 기준을 확인한다.

## R6163 반대 방향 짝과 오류율 변화의 손해를 재현했다

[검증 기록](experience-trust-followup.md#r6163-반대-방향-짝과-오류율-변화의-손해를-재현했다)에서 학습 대조와 모든 검사 경로를 확인한다.

## R6164 현재 응답을 보기 전에 필요한 추가 검사 수를 정했다

[검증 기록](experience-trust-followup.md#r6164-현재-응답을-보기-전에-필요한-추가-검사-수를-정했다)에서 응답을 구매하기 전 결정을 확인한다.

## R6165 추가 구매할 때만 실제 첫 필드를 검사했다

[검증 기록](experience-trust-followup.md#r6165-추가-구매할-때만-실제-첫-필드를-검사했다)에서 검사와 최종 개입을 확인한다.

## R6166 과거만 사용해 전환 시점마다 불일치 수의 분포를 구했다

[검증 기록](experience-trust-followup.md#r6166-과거만-사용해-전환-시점마다-불일치-수의-분포를-구했다)에서 미래 관측 차단과 확률 분포를 확인한다.

## R6167 최근 32건으로 검사율을 약 61퍼센트까지 낮췄다

[검증 기록](experience-trust-followup.md#r6167-최근-32건으로-검사율을-약-61퍼센트까지-낮췄다)에서 수리 성공률과 검사비를 확인한다.

## R6168 신뢰도가 바뀐 직후에는 손해가 남고 이후 줄었다

[검증 기록](experience-trust-followup.md#r6168-신뢰도가-바뀐-직후에는-손해가-남고-이후-줄었다)에서 전환 직후와 구간 말의 차이를 확인한다.

## R6169 과거 이력의 효과와 모델 내부 기억의 효과를 구분했다

[검증 기록](experience-trust-followup.md#r6169-과거-이력의-효과와-모델-내부-기억의-효과를-구분했다)에서 전체 이력에 대한 독립 검산을 확인한다.

## R6170 출처와 상황의 이름을 가리고 가능한 연결을 전부 제시했다

[검증 기록](experience-trust-followup.md#r6170-출처와-상황의-이름을-가리고-가능한-연결을-전부-제시했다)에서 데이터 분리와 새 연산 쌍을 확인한다.

## R6171 Qwen의 마지막 층에서 세 기록의 선택과 해석을 학습했다

[검증 기록](experience-trust-followup.md#r6171-qwen의-마지막-층에서-세-기록의-선택과-해석을-학습했다)에서 후보 선택과 쓰기를 확인한다.

## R6172 Gemma의 마지막 층에서 세 기록의 선택과 해석을 학습했다

[검증 기록](experience-trust-followup.md#r6172-gemma의-마지막-층에서-세-기록의-선택과-해석을-학습했다)에서 후보 선택과 쓰기를 확인한다.

## R6173 직접 집계도 검증 자료로 연결 모양을 선택했다

[검증 기록](experience-trust-followup.md#r6173-직접-집계도-검증-자료로-연결-모양을-선택했다)에서 직접 집계와 검사 결정을 확인한다.

## R6174 구매 결정 뒤에만 별도 필드 교체를 실행했다

[검증 기록](experience-trust-followup.md#r6174-구매-결정-뒤에만-별도-필드-교체를-실행했다)에서 응답 분리와 실제 개입을 확인한다.

## R6175 학습 때보다 후보가 많아져도 첫 판단 정확도를 유지했다

[검증 기록](experience-trust-followup.md#r6175-학습-때보다-후보가-많아져도-첫-판단-정확도를-유지했다)에서 전수 가중한 성적과 비용을 확인한다.

## R6176 노드별 기록 수를 유지한 연결 교환을 모두 구별했다

[검증 기록](experience-trust-followup.md#r6176-노드별-기록-수를-유지한-연결-교환을-모두-구별했다)에서 연결 교환과 위치 대칭의 한계를 확인한다.

## R6177 관계 선택은 통과하고 내부 고유 우위는 통과하지 못했다

[검증 기록](experience-trust-followup.md#r6177-관계-선택은-통과하고-내부-고유-우위는-통과하지-못했다)에서 사전 기준과 일반 문항 간섭을 확인한다.

## R6178 연결 가중치와 실제 검사 기록을 독립적으로 재현했다

[검증 기록](experience-trust-followup.md#r6178-연결-가중치와-실제-검사-기록을-독립적으로-재현했다)에서 판독 및 수리 기록 재현을 확인한다.

## R6179 현재 보고의 의미만 반전된 상황에서 검사 결정을 고정했다

[검증 기록](experience-trust-followup.md#r6179-현재-보고의-의미만-반전된-상황에서-검사-결정을-고정했다)에서 유료 확인의 결정표를 확인한다.

## R6180 확인한 첫 필드의 실제 교체 결과만 판독기로 돌려줬다

[검증 기록](experience-trust-followup.md#r6180-확인한-첫-필드의-실제-교체-결과만-판독기로-돌려줬다)에서 관측 접근과 최종 교체를 확인한다.

## R6181 초반 검사 비용을 포함해도 항상 확인할 때보다 성적이 올랐다

[검증 기록](experience-trust-followup.md#r6181-초반-검사-비용을-포함해도-항상-확인할-때보다-성적이-올랐다)에서 묶음 전체의 비용과 방향 오류를 확인한다.

## R6182 유료 개입의 이득은 확인했지만 내부 고유 우위는 없었다

[검증 기록](experience-trust-followup.md#r6182-유료-개입의-이득은-확인했지만-내부-고유-우위는-없었다)에서 비용 및 외부 대조 우위를 확인한다.

## R6183 검사를 사기 전에는 두 방향을 알아낼 수 없다

[검증 기록](experience-trust-followup.md#r6183-검사를-사기-전에는-두-방향을-알아낼-수-없다)에서 관측 동등성과 독립 점화식을 확인한다.

## R6184 검사 경로와 방향을 바꾼 반사실을 검산했다

[검증 기록](experience-trust-followup.md#r6184-검사-경로와-방향을-바꾼-반사실을-검산했다)에서 응답과 사전 판정을 확인한다.

## R6185 판단 방향에 맞춰 두 기억 신호를 다시 계산했다

[검증 기록](experience-trust-followup.md#r6185-판단-방향에-맞춰-두-기억-신호를-다시-계산했다)에서 입력과 두 해석을 확인한다.

## R6186 Qwen에서 검사 기록을 고친 뒤 내부 상태와 점수를 복원했다

[검증 기록](experience-trust-followup.md#r6186-qwen에서-검사-기록을-고친-뒤-내부-상태와-점수를-복원했다)에서 복원과 직접 주입 오차를 확인한다.

## R6187 Gemma 4 E2B에서 검사 기록을 고친 뒤 내부 상태와 점수를 복원했다

[검증 기록](experience-trust-followup.md#r6187-gemma-4-e2b에서-검사-기록을-고친-뒤-내부-상태와-점수를-복원했다)에서 복원과 직접 주입 오차를 확인한다.

## R6188 내부 혼합과 한쪽 선택 및 쓰기 해제를 비교했다

[검증 기록](experience-trust-followup.md#r6188-내부-혼합과-한쪽-선택-및-쓰기-해제를-비교했다)에서 행동을 확인한다.

## R6189 첫 열두 건의 검사비를 포함한 평균 비용을 구했다

[검증 기록](experience-trust-followup.md#r6189-첫-열두-건의-검사비를-포함한-평균-비용을-구했다)에서 대조별 비용을 확인한다.

## R6190 기록 한 건을 바꿨을 때 선택 변화와 간섭을 측정했다

[검증 기록](experience-trust-followup.md#r6190-기록-한-건을-바꿨을-때-선택-변화와-간섭을-측정했다)에서 점수와 선택 변화를 확인한다.

## R6191 내부에서 정정할 수 있지만 외부 계산을 이기는 기준에는 미달했다

[검증 기록](experience-trust-followup.md#r6191-내부에서-정정할-수-있지만-외부-계산을-이기는-기준에는-미달했다)에서 비용 하한과 판정을 확인한다.

## R6192 내부 쓰기와 비용 하한을 다른 계산으로 검산했다

[검증 기록](experience-trust-followup.md#r6192-내부-쓰기와-비용-하한을-다른-계산으로-검산했다)에서 재계산과 합성 시험을 확인한다.

## R6193 환경이 바뀌는 시점을 숨기고 확인 여부를 먼저 정했다

[검증 기록](experience-trust-followup.md#r6193-환경이-바뀌는-시점을-숨기고-확인-여부를-먼저-정했다)에서 관측 범위와 행동을 확인한다.

## R6194 지불한 검사 응답만 다음 판단에 넘겼다

[검증 기록](experience-trust-followup.md#r6194-지불한-검사-응답만-다음-판단에-넘겼다)에서 응답이 전달되는 조건을 확인한다.

## R6195 반전 직후에 과거 판단을 지나치게 오래 믿었다

[검증 기록](experience-trust-followup.md#r6195-반전-직후에-과거-판단을-지나치게-오래-믿었다)에서 전환 전후 실패율을 확인한다.

## R6196 더 세밀한 확률을 유지하면 같은 판독도 개선됐다

[검증 기록](experience-trust-followup.md#r6196-더-세밀한-확률을-유지하면-같은-판독도-개선됐다)에서 입력 확률의 해상도에 따른 차이를 확인한다.

## R6197 초기 검사 열두 건만 유지하면 중간 변화에 대응하지 못했다

[검증 기록](experience-trust-followup.md#r6197-초기-검사-열두-건만-유지하면-중간-변화에-대응하지-못했다)에서 고정과 갱신의 손익을 확인한다.

## R6198 초기 고정보다 나았지만 매번 검사하는 방법을 넘지 못했다

[검증 기록](experience-trust-followup.md#r6198-초기-고정보다-나았지만-매번-검사하는-방법을-넘지-못했다)에서 조건별 탈락 사유를 확인한다.

## R6199 환경 전환 전의 판단이 미래에 영향받지 않는지 검산했다

[검증 기록](experience-trust-followup.md#r6199-환경-전환-전의-판단이-미래에-영향받지-않는지-검산했다)에서 시점별 검산과 경계 시험을 확인한다.

## R6200 판단 방향의 확률과 기억을 쓰는 강도를 분리했다

[검증 기록](experience-trust-followup.md#r6200-판단-방향의-확률과-기억을-쓰는-강도를-분리했다)에서 가중치와 시간 순서를 확인한다.

## R6201 Qwen에서 서른세 가지 기억 강도를 실제 마지막 층에 넣었다

[검증 기록](experience-trust-followup.md#r6201-qwen에서-서른세-가지-기억-강도를-실제-마지막-층에-넣었다)에서 내부 강도별 점수와 실제 주입을 확인한다.

## R6202 Gemma에서 서른세 가지 기억 강도를 실제 마지막 층에 넣었다

[검증 기록](experience-trust-followup.md#r6202-gemma에서-서른세-가지-기억-강도를-실제-마지막-층에-넣었다)에서 내부 강도별 점수와 실제 주입을 확인한다.

## R6203 상태 해상도와 쓰기 강도의 효과를 따로 비교했다

[검증 기록](experience-trust-followup.md#r6203-상태-해상도와-쓰기-강도의-효과를-따로-비교했다)에서 선택과 대조를 확인한다.

## R6204 반전 직후 오류가 줄었고 검사 횟수도 늘었다

[검증 기록](experience-trust-followup.md#r6204-반전-직후-오류가-줄었고-검사-횟수도-늘었다)에서 비용과 검사율을 확인한다.

## R6205 이른 반전과 늦은 반전에서 기존 후보를 같은 시간 순서로 다시 계산했다

[검증 기록](experience-trust-followup.md#r6205-이른-반전과-늦은-반전에서-기존-후보를-같은-시간-순서로-다시-계산했다)에서 대조와 기존 결과 재현을 확인한다.

## R6206 변화 대응은 개선됐지만 평상시 손실로 채택을 보류했다

[검증 기록](experience-trust-followup.md#r6206-변화-대응은-개선됐지만-평상시-손실로-채택을-보류했다)에서 안정 손실과 채택 기준을 확인한다.

## R6207 전환 시점과 모델의 각 강도별 판단을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6207-전환-시점과-모델의-각-강도별-판단을-독립-검산했다)에서 시간 순서와 강도 선택을 확인한다.

## R6208 어떤 요청을 검사하는지와 어느 필드를 고르는지를 분리했다

[검증 기록](experience-trust-followup.md#r6208-어떤-요청을-검사하는지와-어느-필드를-고르는지를-분리했다)에서 검사와 미검사 선택을 확인한다.

## R6209 같은 확인 기록을 쓴 아홉 가지 판독의 실패율을 비교했다

[검증 기록](experience-trust-followup.md#r6209-같은-확인-기록을-쓴-아홉-가지-판독의-실패율을-비교했다)에서 상태별 검사와 실패를 확인한다.

## R6210 검사 경로를 공유하면 어느 판독을 쓰더라도 얻는 근거가 같다

[검증 기록](experience-trust-followup.md#r6210-검사-경로를-공유하면-어느-판독을-쓰더라도-얻는-근거가-같다)에서 정책별 동일한 근거와 성공률을 확인한다.

## R6211 같은 요청을 확인하면 내부와 외부의 수리 선택이 일치했다

[검증 기록](experience-trust-followup.md#r6211-같은-요청을-확인하면-내부와-외부의-수리-선택이-일치했다)에서 비용 차이의 원인을 확인한다.

## R6212 검사하지 않은 요청에서 누가 수리 위치를 다르게 골랐는지 전수 확인했다

[검증 기록](experience-trust-followup.md#r6212-검사하지-않은-요청에서-누가-수리-위치를-다르게-골랐는지-전수-확인했다)에서 행동 일치와 비용 계산을 확인한다.

## R6213 확인 가능한 요청을 네 건에 한 건으로 고정했다

[검증 기록](experience-trust-followup.md#r6213-확인-가능한-요청을-네-건에-한-건으로-고정했다)에서 검사 위치와 횟수를 확인한다.

## R6214 검사가 없을 때 두 방법이 서로 다른 답을 내는 경우를 집계했다

[검증 기록](experience-trust-followup.md#r6214-검사가-없을-때-두-방법이-서로-다른-답을-내는-경우를-집계했다)에서 결정이 갈리는 상태를 확인한다.

## R6215 모든 판독이 같은 서른두 응답을 사용했다

[검증 기록](experience-trust-followup.md#r6215-모든-판독이-같은-서른두-응답을-사용했다)에서 응답 전파와 시점별 실패율을 확인한다.

## R6216 검사 예산을 맞추면 기억이 없는 판독을 이겼지만 외부 계산에 뒤졌다

[검증 기록](experience-trust-followup.md#r6216-검사-예산을-맞추면-기억이-없는-판독을-이겼지만-외부-계산에-뒤졌다)에서 동일한 검사 예산에서의 성능을 확인한다.

## R6217 확인 위치와 선택이 갈린 경우의 승률을 검산했다

[검증 기록](experience-trust-followup.md#r6217-확인-위치와-선택이-갈린-경우의-승률을-검산했다)에서 계산 복원과 회귀 시험을 확인한다.

## R6218 확인할 수 없을 때 더 유력한 해석만 썼다

[검증 기록](experience-trust-followup.md#r6218-확인할-수-없을-때-더-유력한-해석만-썼다)에서 해석 선택과 판독 횟수를 확인한다.

## R6219 검사하지 않은 시점의 방향과 상태를 함께 집계했다

[검증 기록](experience-trust-followup.md#r6219-검사하지-않은-시점의-방향과-상태를-함께-집계했다)에서 시점과 확률 질량을 확인한다.

## R6220 같은 관측과 상태에서 가능한 최소 비용을 계산했다

[검증 기록](experience-trust-followup.md#r6220-같은-관측과-상태에서-가능한-최소-비용을-계산했다)에서 제한된 정보의 비용 하한을 확인한다.

## R6221 한 번의 내부 쓰기로 외부 계산과의 차이를 대부분 줄였다

[검증 기록](experience-trust-followup.md#r6221-한-번의-내부-쓰기로-외부-계산과의-차이를-대부분-줄였다)에서 판독별 비용과 개선 기준을 확인한다.

## R6222 부호와 절댓값을 이용해 최소 비용을 검산했다

[검증 기록](experience-trust-followup.md#r6222-부호와-절댓값을-이용해-최소-비용을-검산했다)에서 두 계산의 일치를 확인한다.

## R6223 한 도구의 보고 방향만 바뀌는 새 연산을 만들었다

[검증 기록](experience-trust-followup.md#r6223-한-도구의-보고-방향만-바뀌는-새-연산을-만들었다)에서 새 연산과 입력 범위를 확인한다.

## R6224 Qwen에서 반대 해석의 차이를 한 번에 썼다

[검증 기록](experience-trust-followup.md#r6224-qwen에서-반대-해석의-차이를-한-번에-썼다)에서 모델과 새 입력의 일치를 확인한다.

## R6225 Gemma에서 반대 해석의 차이를 한 번에 썼다

[검증 기록](experience-trust-followup.md#r6225-gemma에서-반대-해석의-차이를-한-번에-썼다)에서 모델과 새 입력의 일치를 확인한다.

## R6226 도구별 상태와 같은 정보를 받는 대조를 고정했다

[검증 기록](experience-trust-followup.md#r6226-도구별-상태와-같은-정보를-받는-대조를-고정했다)에서 판독과 공통 입력을 확인한다.

## R6227 실제 두 가지 수리와 추가 확인의 결과를 저장했다

[검증 기록](experience-trust-followup.md#r6227-실제-두-가지-수리와-추가-확인의-결과를-저장했다)에서 수리와 검사 기록을 확인한다.

## R6228 상태를 공유할 때 근거를 천천히 약화하는 대조도 넣었다

[검증 기록](experience-trust-followup.md#r6228-상태를-공유할-때-근거를-천천히-약화하는-대조도-넣었다)에서 전이와 검사 수를 확인한다.

## R6229 도구별로 기억을 나누면 반전에 강했지만 복귀 초기에 손해를 봤다

[검증 기록](experience-trust-followup.md#r6229-도구별로-기억을-나누면-반전에-강했지만-복귀-초기에-손해를-봤다)에서 구간별 비용과 다른 도구의 영향을 확인한다.

## R6230 검사 응답 하나를 고친 뒤 다른 두 도구의 상태와 판단을 대조했다

[검증 기록](experience-trust-followup.md#r6230-검사-응답-하나를-고친-뒤-다른-두-도구의-상태와-판단을-대조했다)에서 오염과 복원 결과를 확인한다.

## R6231 도구별 분리는 여섯 기록에서 통과하고 아홉 기록에서 안정 비용을 초과했다

[검증 기록](experience-trust-followup.md#r6231-도구별-분리는-여섯-기록에서-통과하고-아홉-기록에서-안정-비용을-초과했다)에서 채택 판정과 기억 제거 결과를 확인한다.

## R6232 시점마다 같은 상태에 도달하는지 별도 계산으로 검증했다

[검증 기록](experience-trust-followup.md#r6232-시점마다-같은-상태에-도달하는지-별도-계산으로-검증했다)에서 독립 재현과 검산을 확인한다.

## R6233 확신 상한과 근거를 약화하는 속도 서른두 조합을 비교했다

[검증 기록](experience-trust-followup.md#r6233-확신-상한과-근거를-약화하는-속도-서른두-조합을-비교했다)에서 개발용 비교의 범위를 확인한다.

## R6234 개발 자료에서 과거 증거를 약화하지 않는 후보가 선택됐다

[검증 기록](experience-trust-followup.md#r6234-개발-자료에서-과거-증거를-약화하지-않는-후보가-선택됐다)에서 선택 이유를 확인한다.

## R6235 이른 반전과 늦은 반전의 두 시간 순서를 고정했다

[검증 기록](experience-trust-followup.md#r6235-이른-반전과-늦은-반전의-두-시간-순서를-고정했다)에서 개발과 다른 시점을 확인한다.

## R6236 늦게 바뀌면 이전 신뢰를 거둘 수 없는 경우가 늘었다

[검증 기록](experience-trust-followup.md#r6236-늦게-바뀌면-이전-신뢰를-거둘-수-없는-경우가-늘었다)에서 양 끝의 확률 질량을 확인한다.

## R6237 판단이 굳어도 기록 정정 자체는 재현됐다

[검증 기록](experience-trust-followup.md#r6237-판단이-굳어도-기록-정정-자체는-재현됐다)에서 오염과 정정 전후의 차이를 확인한다.

## R6238 복귀가 빨라 보인 후보는 실제 반전을 놓쳤다

[검증 기록](experience-trust-followup.md#r6238-복귀가-빨라-보인-후보는-실제-반전을-놓쳤다)에서 탈락 이유를 확인한다.

## R6239 확신을 되돌릴 수 없는 상태를 독립 전이로 확인했다

[검증 기록](experience-trust-followup.md#r6239-확신을-되돌릴-수-없는-상태를-독립-전이로-확인했다)에서 양 끝 상태와 비용을 확인한다.

## R6240 최초 검사 계획의 기댓값 계산은 무효다

[검증 기록](experience-trust-followup.md#r6240-최초-검사-계획의-기댓값-계산은-무효다)에서 최초 기댓값의 오류를 확인한다.

## R6241 최초 선택표는 보존하고 채택에서 제외했다

[검증 기록](experience-trust-followup.md#r6241-최초-선택표는-보존하고-채택에서-제외했다)에서 최초 선택표를 확인한다.

## R6242 남은 검사 기회와 과거 신뢰를 함께 추적했다

[검증 기록](experience-trust-followup.md#r6242-남은-검사-기회와-과거-신뢰를-함께-추적했다)에서 무효 선택표의 상태 전이를 확인한다.

## R6243 수정 전 모의 경로는 채점에서 제외했다

[검증 기록](experience-trust-followup.md#r6243-수정-전-모의-경로는-채점에서-제외했다)에서 폐기한 경로를 확인한다.

## R6244 미루면 남아 있어야 할 검사 기회를 잃어버렸다

[검증 기록](experience-trust-followup.md#r6244-미루면-남아-있어야-할-검사-기회를-잃어버렸다)에서 오류의 크기를 확인한다.

## R6245 검사를 미룰 때 남은 기회의 가치를 보존했다

[검증 기록](experience-trust-followup.md#r6245-검사를-미룰-때-남은-기회의-가치를-보존했다)에서 수정된 선택표를 확인한다.

## R6246 한 번 검사하면 다음 묶음까지 기다린다

[검증 기록](experience-trust-followup.md#r6246-한-번-검사하면-다음-묶음까지-기다린다)에서 검사 기회와 신뢰 상태의 전이를 확인한다.

## R6247 같은 마흔여덟 번의 검사를 서로 다른 시점에 사용했다

[검증 기록](experience-trust-followup.md#r6247-같은-마흔여덟-번의-검사를-서로-다른-시점에-사용했다)에서 시간 순서별 모의 경로를 확인한다.

## R6248 검사 시점을 고르면 평균은 좋아져도 복귀에 실패할 수 있다

[검증 기록](experience-trust-followup.md#r6248-검사-시점을-고르면-평균은-좋아져도-복귀에-실패할-수-있다)에서 16개 채택 판정을 확인한다.

## R6249 검사를 미룬 경로와 복귀 직후 비용을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6249-검사를-미룬-경로와-복귀-직후-비용을-독립-검산했다)에서 기회 보존과 복귀 비용 검산을 확인한다.

## R6250 반전과 복귀가 묶음 속 어느 위치에 올지 모두 바꿨다

[검증 기록](experience-trust-followup.md#r6250-반전과-복귀가-묶음-속-어느-위치에-올지-모두-바꿨다)에서 변화 시각의 조합을 확인한다.

## R6251 검사 횟수와 규칙을 유지한 채 시간 순서만 바꿨다

[검증 기록](experience-trust-followup.md#r6251-검사-횟수와-규칙을-유지한-채-시간-순서만-바꿨다)에서 16개 변화 순서별 원자료를 확인한다.

## R6252 기록이 적을 때 복귀 시점에 따라 성능이 달라졌다

[검증 기록](experience-trust-followup.md#r6252-기록이-적을-때-복귀-시점에-따라-성능이-달라졌다)에서 평균과 복귀 시점별 통과 여부를 확인한다.

## R6253 검사 횟수와 실패율을 분리해 다시 채점했다

[검증 기록](experience-trust-followup.md#r6253-검사-횟수와-실패율을-분리해-다시-채점했다)에서 독립적인 구간 검산을 확인한다.

## R6254 두 동작의 변경 여부를 출력값으로 확인했다

[검증 기록](experience-trust-followup.md#r6254-두-동작의-변경-여부를-출력값으로-확인했다)에서 과거 호출과 가려진 입력을 확인한다.

## R6255 맥의 Qwen3.5 0.8B에서 검사할 대상을 선택했다

[검증 기록](experience-trust-followup.md#r6255-맥의-qwen35-08b에서-검사할-대상을-선택했다)에서 동결 모델의 위치 선택을 확인한다.

## R6256 GB10의 Gemma 4 E2B에서 검사할 대상을 선택했다

[검증 기록](experience-trust-followup.md#r6256-gb10의-gemma-4-e2b에서-검사할-대상을-선택했다)에서 동결 모델의 위치 선택을 확인한다.

## R6257 같은 변경 공지로 아홉 가지 검사 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6257-같은-변경-공지로-아홉-가지-검사-선택을-고정했다)에서 선택을 확정한 시점을 확인한다.

## R6258 선택한 검사 응답 한 개로 두 설정을 예측했다

[검증 기록](experience-trust-followup.md#r6258-선택한-검사-응답-한-개로-두-설정을-예측했다)에서 선택한 응답에 한정한 예측을 확인한다.

## R6259 새 입력에서 두 실제 출력이 모두 맞는지 평가했다

[검증 기록](experience-trust-followup.md#r6259-새-입력에서-두-실제-출력이-모두-맞는지-평가했다)에서 실제 반환값의 일치를 확인한다.

## R6260 새 도구의 공지를 읽고 확인할 대상을 고르는 데 직접 결합이 앞섰다

[검증 기록](experience-trust-followup.md#r6260-새-도구의-공지를-읽고-확인할-대상을-고르는-데-직접-결합이-앞섰다)에서 성공률과 세 가지 채택 기준을 확인한다.

## R6261 확률식과 도구 반환값을 별도로 검산했다

[검증 기록](experience-trust-followup.md#r6261-확률식과-도구-반환값을-별도로-검산했다)에서 독립 검산과 구조적인 한계를 확인한다.

## R6262 예측이 갈린 여섯 번의 기록으로 신뢰도를 계산했다

[검증 기록](experience-trust-followup.md#r6262-예측이-갈린-여섯-번의-기록으로-신뢰도를-계산했다)에서 과거 예측의 실제 성적을 확인한다.

## R6263 Qwen에서 기억이 바꾼 점수로 검사 대상을 골랐다

[검증 기록](experience-trust-followup.md#r6263-qwen에서-기억이-바꾼-점수로-검사-대상을-골랐다)에서 내부 쓰기와 일반 문항의 결과를 확인한다.

## R6264 Gemma에서 기억이 바꾼 점수로 검사 대상을 골랐다

[검증 기록](experience-trust-followup.md#r6264-gemma에서-기억이-바꾼-점수로-검사-대상을-골랐다)에서 내부 쓰기와 일반 문항의 결과를 확인한다.

## R6265 신뢰도에 따라 열두 방법이 고른 대상을 저장했다

[검증 기록](experience-trust-followup.md#r6265-신뢰도에-따라-열두-방법이-고른-대상을-저장했다)에서 두 기억의 연결과 신뢰도별 선택을 확인한다.

## R6266 이미 실행한 검사에서 한 동작의 응답만 사용했다

[검증 기록](experience-trust-followup.md#r6266-이미-실행한-검사에서-한-동작의-응답만-사용했다)에서 같은 요청당 검사 예산을 확인한다.

## R6267 위험 출처의 확률을 바꿔 두 결과를 함께 채점했다

[검증 기록](experience-trust-followup.md#r6267-위험-출처의-확률을-바꿔-두-결과를-함께-채점했다)에서 변경 법칙과 실제 반환값을 확인한다.

## R6268 우선순위를 바꾸자 이전 내부 판독과의 차이가 커졌다

[검증 기록](experience-trust-followup.md#r6268-우선순위를-바꾸자-이전-내부-판독과의-차이가-커졌다)에서 개선과 내부 고유 우위 판정을 확인한다.

## R6269 잘못된 과거 평가를 바로잡자 두 모델의 예측이 복원됐다

[검증 기록](experience-trust-followup.md#r6269-잘못된-과거-평가를-바로잡자-두-모델의-예측이-복원됐다)에서 손상과 정정 전후의 성능을 확인한다.

## R6270 동일한 직접 계산이 내부 방식의 모든 선택을 재현했다

[검증 기록](experience-trust-followup.md#r6270-동일한-직접-계산이-내부-방식의-모든-선택을-재현했다)에서 독립 검산과 성능 상한을 확인한다.

## R6271 과거 검사 순서로 신뢰도를 학습할 자료를 만들었다

[검증 기록](experience-trust-followup.md#r6271-과거-검사-순서로-신뢰도를-학습할-자료를-만들었다)에서 시간 순서 자료와 관측을 확인한다.

## R6272 Qwen에서 새 문구와 과거 기록을 읽었다

[검증 기록](experience-trust-followup.md#r6272-qwen에서-새-문구와-과거-기록을-읽었다)에서 동결 공지 판독을 확인한다.

## R6273 Gemma에서 새 문구와 과거 기록을 읽었다

[검증 기록](experience-trust-followup.md#r6273-gemma에서-새-문구와-과거-기록을-읽었다)에서 동결 공지 판독을 확인한다.

## R6274 같은 두 번의 성공도 언제 있었는지에 따라 다르게 읽었다

[검증 기록](experience-trust-followup.md#r6274-같은-두-번의-성공도-언제-있었는지에-따라-다르게-읽었다)에서 다음 관측 예측을 확인한다.

## R6275 맥의 Qwen에 학습된 신뢰도와 이전 쓰기 방향을 적용했다

[검증 기록](experience-trust-followup.md#r6275-맥의-qwen에-학습된-신뢰도와-이전-쓰기-방향을-적용했다)에서 동결된 내부 개입을 확인한다.

## R6276 GB10의 Gemma에 학습된 신뢰도와 이전 쓰기 방향을 적용했다

[검증 기록](experience-trust-followup.md#r6276-gb10의-gemma에-학습된-신뢰도와-이전-쓰기-방향을-적용했다)에서 동결된 내부 개입을 확인한다.

## R6277 열세 가지 방법이 어느 동작을 검사할지 미리 고정했다

[검증 기록](experience-trust-followup.md#r6277-열세-가지-방법이-어느-동작을-검사할지-미리-고정했다)에서 검사 선택을 고정한 순서를 확인한다.

## R6278 검사 한 번으로 예측한 새 설정 두 개를 먼저 기록했다

[검증 기록](experience-trust-followup.md#r6278-검사-한-번으로-예측한-새-설정-두-개를-먼저-기록했다)에서 공개한 예측과 검사 예산을 확인한다.

## R6279 새 입력을 실행하고 세 변화 환경을 정확한 발생 확률로 채점했다

[검증 기록](experience-trust-followup.md#r6279-새-입력을-실행하고-세-변화-환경을-정확한-발생-확률로-채점했다)에서 실측 출력과 환경별 채점을 확인한다.

## R6280 순서를 학습한 신뢰도는 누적 횟수보다 좋았지만 두 모델의 통과 여부는 달랐다

[검증 기록](experience-trust-followup.md#r6280-순서를-학습한-신뢰도는-누적-횟수보다-좋았지만-두-모델의-통과-여부는-달랐다)에서 세 환경의 손익과 전체 채택 기준을 확인한다.

## R6281 공지의 대상이 틀리면 신뢰도를 더 잘 계산해도 한계가 있다

[검증 기록](experience-trust-followup.md#r6281-공지의-대상이-틀리면-신뢰도를-더-잘-계산해도-한계가-있다)에서 정보의 한계와 정정 효과를 확인한다.

## R6282 기록별 신뢰도와 두 실제 출력의 성공률을 독립 계산으로 검산했다

[검증 기록](experience-trust-followup.md#r6282-기록별-신뢰도와-두-실제-출력의-성공률을-독립-계산으로-검산했다)에서 전수 검산과 평가 단위를 확인한다.

## R6283 여섯 도구에서 과거에 없던 공지 표현을 시험했다

[검증 기록](experience-trust-followup.md#r6283-여섯-도구에서-과거에-없던-공지-표현을-시험했다)에서 질문의 구성과 재사용 범위를 확인한다.

## R6284 Qwen에서 두 보기 순서의 원래 표현을 저장했다

[검증 기록](experience-trust-followup.md#r6284-qwen에서-두-보기-순서의-원래-표현을-저장했다)에서 현재 공지의 원래 표현을 확인한다.

## R6285 Gemma에서 두 보기 순서의 원래 표현을 저장했다

[검증 기록](experience-trust-followup.md#r6285-gemma에서-두-보기-순서의-원래-표현을-저장했다)에서 현재 공지의 원래 표현을 확인한다.

## R6286 과거 공지에서 외부 보정 강도를 선택했다

[검증 기록](experience-trust-followup.md#r6286-과거-공지에서-외부-보정-강도를-선택했다)에서 이전 자료에서만 정한 비교 방법을 확인한다.

## R6287 Qwen에서 과거 네 문구로 마지막 블록을 보정했다

[검증 기록](experience-trust-followup.md#r6287-qwen에서-과거-네-문구로-마지막-블록을-보정했다)에서 내부 보정과 실제 실행의 일치를 확인한다.

## R6288 Gemma에서 과거 네 문구로 마지막 블록을 보정했다

[검증 기록](experience-trust-followup.md#r6288-gemma에서-과거-네-문구로-마지막-블록을-보정했다)에서 내부 보정과 실제 실행의 일치를 확인한다.

## R6289 새 공지의 정답을 대조하기 전에 여덟 방식의 검사 대상을 고정했다

[검증 기록](experience-trust-followup.md#r6289-새-공지의-정답을-대조하기-전에-여덟-방식의-검사-대상을-고정했다)에서 채점 전 선택과 계산 한도를 확인한다.

## R6290 내부 보정으로 맞힌 만큼 새 오류가 생겼다

[검증 기록](experience-trust-followup.md#r6290-내부-보정으로-맞힌-만큼-새-오류가-생겼다)에서 기존 공지와 새 공지에서 보정 효과의 차이를 확인한다.

## R6291 잘못된 경험을 정정한 뒤 점수와 선택이 돌아왔다

[검증 기록](experience-trust-followup.md#r6291-잘못된-경험을-정정한-뒤-점수와-선택이-돌아왔다)에서 관측 기록 수정과 복원을 확인한다.

## R6292 두 기억 중 하나를 고르는 규칙만 바꿔서 얼마나 더 나아질까

[검증 기록](experience-trust-followup.md#r6292-두-기억-중-하나를-고르는-규칙만-바꿔서-얼마나-더-나아질까)에서 신뢰도만 바꾸는 선택 규칙의 상한을 확인한다.

## R6293 같은 두 동작을 언급하면서 확인할 대상만 바꿨다

[검증 기록](experience-trust-followup.md#r6293-같은-두-동작을-언급하면서-확인할-대상만-바꿨다)에서 두 동작과 범위를 구별하는 입력을 확인한다.

## R6294 Qwen의 확인 질문과 제외 질문을 같은 층에서 읽었다

[검증 기록](experience-trust-followup.md#r6294-qwen의-확인-질문과-제외-질문을-같은-층에서-읽었다)에서 표현의 위치와 보기 순서를 확인한다.

## R6295 Gemma의 확인 질문과 제외 질문을 같은 층에서 읽었다

[검증 기록](experience-trust-followup.md#r6295-gemma의-확인-질문과-제외-질문을-같은-층에서-읽었다)에서 표현의 위치와 보기 순서를 확인한다.

## R6296 Qwen의 중간 층에서 과거 두 동작을 구분하는 방향을 강조했다

[검증 기록](experience-trust-followup.md#r6296-qwen의-중간-층에서-과거-두-동작을-구분하는-방향을-강조했다)에서 실제 쓰기와 재계산의 차이를 확인한다.

## R6297 Gemma의 중간 층에서 과거 두 동작을 구분하는 방향을 강조했다

[검증 기록](experience-trust-followup.md#r6297-gemma의-중간-층에서-과거-두-동작을-구분하는-방향을-강조했다)에서 실제 쓰기와 재계산의 차이를 확인한다.

## R6298 채점 전에 열 가지 방법의 선택과 중간 표현을 고정했다

[검증 기록](experience-trust-followup.md#r6298-채점-전에-열-가지-방법의-선택과-중간-표현을-고정했다)에서 선택과 외부 판독 학습 조건을 확인한다.

## R6299 과거 방향을 강조하자 원래 맞히던 범위를 놓쳤다

[검증 기록](experience-trust-followup.md#r6299-과거-방향을-강조하자-원래-맞히던-범위를-놓쳤다)에서 열 가지 방법의 정답 수와 채택 판정을 확인한다.

## R6300 반대 요청을 줘도 같은 동작을 고르는 문제가 남았다

[검증 기록](experience-trust-followup.md#r6300-반대-요청을-줘도-같은-동작을-고르는-문제가-남았다)에서 잘못된 선택과 정정 뒤 복원을 확인한다.

## R6301 다른 투영 계산과 실제 라이브러리 호출로 검산했다

[검증 기록](experience-trust-followup.md#r6301-다른-투영-계산과-실제-라이브러리-호출로-검산했다)에서 투영과 실제 실행값이 일치하는지 확인한다.

## R6302 정답 없이도 마지막 쓰기로 가능한 개선 폭을 계산했다

[검증 기록](experience-trust-followup.md#r6302-정답-없이도-마지막-쓰기로-가능한-개선-폭을-계산했다)에서 마지막 쓰기 전후의 선택 차이 상한을 확인한다.

## R6303 현재 선택만으로는 마지막 쓰기가 직접 계산을 일 퍼센트포인트 앞설 수 없었다

[검증 기록](experience-trust-followup.md#r6303-현재-선택만으로는-마지막-쓰기가-직접-계산을-일-퍼센트포인트-앞설-수-없었다)에서 쌍 조건을 적용한 상한과 실제 차이를 확인한다.

## R6304 과거의 판정 기록과 범위가 뒤집히는 새 도구 공지를 분리했다

[검증 기록](experience-trust-followup.md#r6304-과거의-판정-기록과-범위가-뒤집히는-새-도구-공지를-분리했다)에서 도구와 훈련 이력의 분리를 확인한다.

## R6305 Qwen에서 여섯 도구의 두 동작을 읽었다

[검증 기록](experience-trust-followup.md#r6305-qwen에서-여섯-도구의-두-동작을-읽었다)에서 새 공지의 표현과 모델 버전을 확인한다.

## R6306 Gemma에서 여섯 도구의 두 동작을 읽었다

[검증 기록](experience-trust-followup.md#r6306-gemma에서-여섯-도구의-두-동작을-읽었다)에서 새 공지의 표현과 모델 버전을 확인한다.

## R6307 Qwen에 개별 경험과 관계 기억의 쓰기 행렬을 학습시켰다

[검증 기록](experience-trust-followup.md#r6307-qwen에-개별-경험과-관계-기억의-쓰기-행렬을-학습시켰다)에서 두 채널의 학습과 단독 대조를 확인한다.

## R6308 Gemma에 개별 경험과 관계 기억의 쓰기 행렬을 학습시켰다

[검증 기록](experience-trust-followup.md#r6308-gemma에-개별-경험과-관계-기억의-쓰기-행렬을-학습시켰다)에서 두 채널의 학습과 단독 대조를 확인한다.

## R6309 새 도구 응답을 보기 전에 열 가지 검사 방법을 고정했다

[검증 기록](experience-trust-followup.md#r6309-새-도구-응답을-보기-전에-열-가지-검사-방법을-고정했다)에서 검사 전 예측 기록을 확인한다.

## R6310 관측한 동작만 갱신하고 두 동작의 예측을 기록했다

[검증 기록](experience-trust-followup.md#r6310-관측한-동작만-갱신하고-두-동작의-예측을-기록했다)에서 검사 응답과 최종 입력 전 예측을 확인한다.

## R6311 새 행렬은 첫 번째 Qwen 학습에서만 개선 기준에 도달했다

[검증 기록](experience-trust-followup.md#r6311-새-행렬은-첫-번째-qwen-학습에서만-개선-기준에-도달했다)에서 실제 두 결과 및 시드별 개선 판정을 확인한다.

## R6312 관측 정정으로 복원됐지만 무관한 기억을 강제로 쓰면 선택이 바뀌었다

[검증 기록](experience-trust-followup.md#r6312-관측-정정으로-복원됐지만-무관한-기억을-강제로-쓰면-선택이-바뀌었다)에서 정정과 일반 질의 간섭의 차이를 확인한다.

## R6313 검사 선택과 두 실제 출력의 일치를 독립적으로 검산했다

[검증 기록](experience-trust-followup.md#r6313-검사-선택과-두-실제-출력의-일치를-독립적으로-검산했다)에서 정보 분리와 독립 검산을 확인한다.

## R6314 이전과 다른 선택이 늘어난 곳에서 이득과 손실을 나눴다

[검증 기록](experience-trust-followup.md#r6314-이전과-다른-선택이-늘어난-곳에서-이득과-손실을-나눴다)에서 연결이 같은 경우와 다른 경우를 확인한다.

## R6315 두 기억이 충돌할 때만 직접 계산으로 돌아가 봤다

[검증 기록](experience-trust-followup.md#r6315-두-기억이-충돌할-때만-직접-계산으로-돌아가-봤다)에서 사후 분기와 공통 기준의 차이를 확인한다.

## R6316 네 요청 중 하나만 더 확인할 수 있을 때의 우선순위를 정했다

[검증 기록](experience-trust-followup.md#r6316-네-요청-중-하나만-더-확인할-수-있을-때의-우선순위를-정했다)에서 여덟 가지 추가 검사 우선순위를 확인한다.

## R6317 첫 응답으로 아직 검사하지 않은 쪽의 변화 확률을 갱신했다

[검증 기록](experience-trust-followup.md#r6317-첫-응답으로-아직-검사하지-않은-쪽의-변화-확률을-갱신했다)에서 첫 검사 응답과 미검사 오류의 관계를 확인한다.

## R6318 한 묶음에서 정확히 한 번 더 확인하는 결과를 계산했다

[검증 기록](experience-trust-followup.md#r6318-한-묶음에서-정확히-한-번-더-확인하는-결과를-계산했다)에서 동점과 검사 횟수 제약을 확인한다.

## R6319 같은 다섯 번이라도 첫 응답을 이용해 검사하면 더 많은 요청을 복구했다

[검증 기록](experience-trust-followup.md#r6319-같은-다섯-번이라도-첫-응답을-이용해-검사하면-더-많은-요청을-복구했다)에서 첫 응답 활용과 외부 방식의 차이를 확인한다.

## R6320 전수 계산을 별도 표본 추출로 검산했다

[검증 기록](experience-trust-followup.md#r6320-전수-계산을-별도-표본-추출로-검산했다)에서 검산 오차와 표본 범위를 확인한다.

## R6321 동작이 함께 변할 수 있는 네 가지 환경을 비교했다

[검증 기록](experience-trust-followup.md#r6321-동작이-함께-변할-수-있는-네-가지-환경을-비교했다)에서 각 동작의 변화 빈도를 통제한 비교를 확인한다.

## R6322 동시 변화율이 높아지자 기존 재검사 규칙이 무작위보다 나빠졌다

[검증 기록](experience-trust-followup.md#r6322-동시-변화율이-높아지자-기존-재검사-규칙이-무작위보다-나빠졌다)에서 기존 해법과 매번 보정하는 방식의 실패를 확인한다.

## R6323 동시 변화율을 바꿔도 첫 선택의 결과는 유지됐다

[검증 기록](experience-trust-followup.md#r6323-동시-변화율을-바꿔도-첫-선택의-결과는-유지됐다)에서 첫 선택과 재검사 결과의 독립 검산을 확인한다.

## R6324 기본 가정을 버릴 근거가 있는지 과거 32건으로 검사했다

[검증 기록](experience-trust-followup.md#r6324-기본-가정을-버릴-근거가-있는지-과거-32건으로-검사했다)에서 같은 오전환 확률에서의 탐지력을 확인한다.

## R6325 변화가 충분히 확인된 뒤 전환한 규칙이 기준을 넘었다

[검증 기록](experience-trust-followup.md#r6325-변화가-충분히-확인된-뒤-전환한-규칙이-기준을-넘었다)에서 환경별로 다르게 나타난 손익을 확인한다.

## R6326 전환 확률과 실제 검사 배분을 두 가지 방법으로 계산했다

[검증 기록](experience-trust-followup.md#r6326-전환-확률과-실제-검사-배분을-두-가지-방법으로-계산했다)에서 새 네 조건의 확률식과 판정 기준을 확인한다.

## R6327 판단 전환을 외부 방식에도 허용하자 내부 고유 우위는 남지 않았다

[검증 기록](experience-trust-followup.md#r6327-판단-전환을-외부-방식에도-허용하자-내부-고유-우위는-남지-않았다)에서 전환 조건을 공유하는 외부 대조 결과를 확인한다.

## R6328 새 도구 여섯 종류의 영어와 한국어 요청을 섞었다

[검증 기록](experience-trust-followup.md#r6328-새-도구-여섯-종류의-영어와-한국어-요청을-섞었다)에서 입력 및 설명의 범위를 확인한다.

## R6329 Qwen3.5 0.8B Base에서 두 선택지 순서를 모두 읽었다

[검증 기록](experience-trust-followup.md#r6329-qwen35-08b-base에서-두-선택지-순서를-모두-읽었다)에서 모델 리비전과 입력 수를 확인한다.

## R6330 Gemma 4 E2B에서 두 선택지 순서를 모두 읽었다

[검증 기록](experience-trust-followup.md#r6330-gemma-4-e2b에서-두-선택지-순서를-모두-읽었다)에서 모델 리비전과 입력 수를 확인한다.

## R6331 Qwen3.5 0.8B Base의 첫 선택 가중치를 고정해 옮겼다

[검증 기록](experience-trust-followup.md#r6331-qwen35-08b-base의-첫-선택-가중치를-고정해-옮겼다)에서 이전 선택의 전이와 일반 문항의 영향을 확인한다.

## R6332 Gemma 4 E2B의 첫 선택 가중치를 고정해 옮겼다

[검증 기록](experience-trust-followup.md#r6332-gemma-4-e2b의-첫-선택-가중치를-고정해-옮겼다)에서 이전 선택의 전이와 일반 문항의 영향을 확인한다.

## R6333 두 모델의 첫 검사 열 가지를 고정했다

[검증 기록](experience-trust-followup.md#r6333-두-모델의-첫-검사-열-가지를-고정했다)에서 검사 선택과 동점 규칙을 확인한다.

## R6334 완전한 과거 기록과 현재의 제한된 검사를 분리했다

[검증 기록](experience-trust-followup.md#r6334-완전한-과거-기록과-현재의-제한된-검사를-분리했다)에서 묶음별 관측 예산과 분포를 확인한다.

## R6335 Qwen3.5 0.8B Base에서 남아 있을 오류를 예측하도록 학습했다

[검증 기록](experience-trust-followup.md#r6335-qwen35-08b-base에서-남아-있을-오류를-예측하도록-학습했다)에서 두 번째 쓰기의 목표와 복원 범위를 확인한다.

## R6336 Gemma 4 E2B에서 남아 있을 오류를 예측하도록 학습했다

[검증 기록](experience-trust-followup.md#r6336-gemma-4-e2b에서-남아-있을-오류를-예측하도록-학습했다)에서 두 번째 쓰기의 목표와 복원 범위를 확인한다.

## R6337 첫 응답을 보기 전에 양쪽 분기의 우선순위를 저장했다

[검증 기록](experience-trust-followup.md#r6337-첫-응답을-보기-전에-양쪽-분기의-우선순위를-저장했다)에서 배분 방식과 비교 한계를 확인한다.

## R6338 검사한 쪽과 추가 검사 뒤의 두 설정을 따로 저장했다

[검증 기록](experience-trust-followup.md#r6338-검사한-쪽과-추가-검사-뒤의-두-설정을-따로-저장했다)에서 두 검사 순서와 예측을 확인한다.

## R6339 재검사 학습은 균등 배분을 이겼고 기존 전환 기준에 미달했다

[검증 기록](experience-trust-followup.md#r6339-재검사-학습은-균등-배분을-이겼고-기존-전환-기준에-미달했다)에서 조건별 두 출력과 요청의 초점 판정을 확인한다.

## R6340 실제 변화 조합을 모두 세어 두 출력의 성공률을 검산했다

[검증 기록](experience-trust-followup.md#r6340-실제-변화-조합을-모두-세어-두-출력의-성공률을-검산했다)에서 전수 검산과 짝지은 재표집 구간을 확인한다.

## R6341 과거 기록과 방금 받은 응답을 각각 바꿔 보았다

[검증 기록](experience-trust-followup.md#r6341-과거-기록과-방금-받은-응답을-각각-바꿔-보았다)에서 과거와 현재의 입력 오류 및 단계별 차이를 확인한다.

## R6342 Qwen에서 두 예시의 공통 편향을 뺀 뒤 기억을 썼다

[검증 기록](experience-trust-followup.md#r6342-qwen에서-두-예시의-공통-편향을-뺀-뒤-기억을-썼다)에서 공통 편향 제거와 일반 문항 변화를 확인한다.

## R6343 Gemma에서 두 예시의 공통 편향을 뺀 뒤 기억을 썼다

[검증 기록](experience-trust-followup.md#r6343-gemma에서-두-예시의-공통-편향을-뺀-뒤-기억을-썼다)에서 공통 편향 제거와 일반 문항 변화를 확인한다.

## R6344 중점을 뺀 다섯 가지 방법과 이전 열 가지 방법을 묶었다

[검증 기록](experience-trust-followup.md#r6344-중점을-뺀-다섯-가지-방법과-이전-열-가지-방법을-묶었다)에서 첫 검사만을 위한 비교 구성을 확인한다.

## R6345 첫 선택 평균은 올랐지만 네 실행 중 두 번만 후속 기준을 넘었다

[검증 기록](experience-trust-followup.md#r6345-첫-선택-평균은-올랐지만-네-실행-중-두-번만-후속-기준을-넘었다)에서 모든 이력을 합산한 첫 선택과 실패한 기준을 확인한다.

## R6346 동시에 바뀌는 확률이 첫 검사 성과에서 사라지는 이유를 검산했다

[검증 기록](experience-trust-followup.md#r6346-동시에-바뀌는-확률이-첫-검사-성과에서-사라지는-이유를-검산했다)에서 동시 변화율과 첫 검사 확률의 관계를 확인한다.

## R6347 새 요청에서 확인할 동작과 미룰 동작을 각각 묻기로 했다

[검증 기록](experience-trust-followup.md#r6347-새-요청에서-확인할-동작과-미룰-동작을-각각-묻기로-했다)에서 문장 분리와 과거 개입의 구성 범위를 확인한다.

## R6348 Qwen에서 확인과 보류의 두 질문을 모두 읽었다

[검증 기록](experience-trust-followup.md#r6348-qwen에서-확인과-보류의-두-질문을-모두-읽었다)에서 두 질문의 배치와 실행 비용을 확인한다.

## R6349 Gemma에서 확인과 보류의 두 질문을 모두 읽었다

[검증 기록](experience-trust-followup.md#r6349-gemma에서-확인과-보류의-두-질문을-모두-읽었다)에서 두 질문의 배치와 실행 비용을 확인한다.

## R6350 Qwen에서 두 질문의 차이를 첫 검사로 연결했다

[검증 기록](experience-trust-followup.md#r6350-qwen에서-두-질문의-차이를-첫-검사로-연결했다)에서 동결 모델과 새 쓰기 행렬의 학습 및 일반 문항을 확인한다.

## R6351 Gemma에서 두 질문의 차이를 첫 검사로 연결했다

[검증 기록](experience-trust-followup.md#r6351-gemma에서-두-질문의-차이를-첫-검사로-연결했다)에서 동결 모델과 새 쓰기 행렬의 학습 및 일반 문항을 확인한다.

## R6352 정답을 보기 전에 한 시드에서 고유 이득 기준이 불가능함을 확인했다

[검증 기록](experience-trust-followup.md#r6352-정답을-보기-전에-한-시드에서-고유-이득-기준이-불가능함을-확인했다)에서 실제 선택과 정답 공개 전의 상한을 확인한다.

## R6353 선택한 동작의 응답만 반영해 두 설정 예측을 고정했다

[검증 기록](experience-trust-followup.md#r6353-선택한-동작의-응답만-반영해-두-설정-예측을-고정했다)에서 실제 개입 응답과 예측 순서를 확인한다.

## R6354 두 질문의 차이가 도움을 주었지만 외부 계산을 앞서지 못했다

[검증 기록](experience-trust-followup.md#r6354-두-질문의-차이가-도움을-주었지만-외부-계산을-앞서지-못했다)에서 모든 대조와 사전 기준별 실패를 확인한다.

## R6355 두 질문과 과거 예시의 거리를 이용해 다시 계산했다

[검증 기록](experience-trust-followup.md#r6355-두-질문과-과거-예시의-거리를-이용해-다시-계산했다)에서 외부 계산과 성공률 검산을 확인한다.

## R6356 가장 최근의 관측 한 건만 고치자 점수가 복원됐다

[검증 기록](experience-trust-followup.md#r6356-가장-최근의-관측-한-건만-고치자-점수가-복원됐다)에서 잘못된 이력과 복원 범위를 확인한다.

## R6357 최근 관측을 그대로 쓰거나 약화하거나 무시하는 결정을 비교했다

[검증 기록](experience-trust-followup.md#r6357-최근-관측을-그대로-쓰거나-약화하거나-무시하는-결정을-비교했다)에서 관측을 약화하는 방식과 양쪽 경계를 확인한다.

## R6358 여러 요청이 공유하는 기록 한 건을 언제 다시 확인할까

[검증 기록](experience-trust-followup.md#r6358-여러-요청이-공유하는-기록-한-건을-언제-다시-확인할까)에서 공유 건수의 충분조건과 외부 대조를 확인한다.

## R6359 숨은 상태 경로를 정수로 세어 공유 건수의 경계를 확인했다

[검증 기록](experience-trust-followup.md#r6359-숨은-상태-경로를-정수로-세어-공유-건수의-경계를-확인했다)에서 정수 경계 검산을 확인한다.

## R6360 과거 원본과 현재 위험 상위 한 건 중 하나를 고르도록 했다

[검증 기록](experience-trust-followup.md#r6360-과거-원본과-현재-위험-상위-한-건-중-하나를-고르도록-했다)에서 첫 응답 전에 정한 두 가지 검사 정책을 확인한다.

## R6361 선택적 검증은 한 모델에서만 개선 기준을 통과했다

[검증 기록](experience-trust-followup.md#r6361-선택적-검증은-한-모델에서만-개선-기준을-통과했다)에서 조건별 과거 대조 비율과 개선 실패를 확인한다.

## R6362 동점과 이력 확률을 두 번째 계산으로 검산했다

[검증 기록](experience-trust-followup.md#r6362-동점과-이력-확률을-두-번째-계산으로-검산했다)에서 묶음별 동점과 정수 경로 검산을 확인한다.

## R6363 두 선택을 유지하면 더 개선할 여지가 작았다

[검증 기록](experience-trust-followup.md#r6363-두-선택을-유지하면-더-개선할-여지가-작았다)에서 고정된 두 행동 사이의 선택에 남은 여지를 확인한다.

## R6364 설정 하나를 바꾼 실험으로 관계 방향을 확인하기로 했다

[검증 기록](experience-trust-followup.md#r6364-설정-하나를-바꾼-실험으로-관계-방향을-확인하기로-했다)에서 입력 분리 및 라이브러리 버전을 확인한다.

## R6365 Qwen에서 새 라이브러리의 확인과 보류를 읽었다

[검증 기록](experience-trust-followup.md#r6365-qwen에서-새-라이브러리의-확인과-보류를-읽었다)에서 새 공지와 이전 예시의 판독을 확인한다.

## R6366 Gemma에서 새 라이브러리의 확인과 보류를 읽었다

[검증 기록](experience-trust-followup.md#r6366-gemma에서-새-라이브러리의-확인과-보류를-읽었다)에서 새 공지와 이전 예시의 판독을 확인한다.

## R6367 과거 설정이 함께 움직일 때 어떤 설정만 바꿔 볼지 골랐다

[검증 기록](experience-trust-followup.md#r6367-과거-설정이-함께-움직일-때-어떤-설정만-바꿔-볼지-골랐다)에서 관계 후보와 출처 신뢰도 학습을 확인한다.

## R6368 고른 설정만 바꿔 얻은 출력으로 후보를 갱신했다

[검증 기록](experience-trust-followup.md#r6368-고른-설정만-바꿔-얻은-출력으로-후보를-갱신했다)에서 원인 구분 호출 비용과 후보 갱신을 확인한다.

## R6369 Qwen의 쓰기 행렬이 개입과 개별 경험을 받도록 학습했다

[검증 기록](experience-trust-followup.md#r6369-qwen의-쓰기-행렬이-개입과-개별-경험을-받도록-학습했다)에서 두 기억의 분리와 일반 문항 검사를 확인한다.

## R6370 Gemma의 쓰기 행렬이 개입과 개별 경험을 받도록 학습했다

[검증 기록](experience-trust-followup.md#r6370-gemma의-쓰기-행렬이-개입과-개별-경험을-받도록-학습했다)에서 두 기억의 분리와 일반 문항 검사를 확인한다.

## R6371 모델과 외부 대조가 첫 검사에 쓸 동작을 고정했다

[검증 기록](experience-trust-followup.md#r6371-모델과-외부-대조가-첫-검사에-쓸-동작을-고정했다)에서 방법별 첫 검사와 관측 비용을 확인한다.

## R6372 도구의 현재 설정을 한쪽만 확인하고 두 결과를 예측했다

[검증 기록](experience-trust-followup.md#r6372-도구의-현재-설정을-한쪽만-확인하고-두-결과를-예측했다)에서 첫 검사와 목표 입력의 순서를 확인한다.

## R6373 원인 실험 선택은 통과했지만 두 출력의 개선 기준에는 미달했다

[검증 기록](experience-trust-followup.md#r6373-원인-실험-선택은-통과했지만-두-출력의-개선-기준에는-미달했다)에서 방향과 최종 출력에서 달라진 성과를 확인한다.

## R6374 경쟁 가설과 출처 신뢰도를 함께 열거해 우도 계산을 검산했다

[검증 기록](experience-trust-followup.md#r6374-경쟁-가설과-출처-신뢰도를-함께-열거해-우도-계산을-검산했다)에서 우도 계산과 도구 출력의 검산을 확인한다.

## R6375 방향을 맞혔어도 실제 원인 후보를 유일하게 가려내지 못했다

[검증 기록](experience-trust-followup.md#r6375-방향을-맞혔어도-실제-원인-후보를-유일하게-가려내지-못했다)에서 완전한 원인 식별과 기록 정정의 범위를 확인한다.

## R6376 모두 끈 상태에서 하나만 켜면 논리곱의 원인 쌍을 구분하지 못한다

[검증 기록](experience-trust-followup.md#r6376-모두-끈-상태에서-하나만-켜면-논리곱의-원인-쌍을-구분하지-못한다)에서 기준점별 구별 가능한 응답 패턴을 확인한다.

## R6377 원인 부류를 알 때 한 번의 개입으로 얻을 수 있는 적중률을 계산했다

[검증 기록](experience-trust-followup.md#r6377-원인-부류를-알-때-한-번의-개입으로-얻을-수-있는-적중률을-계산했다)에서 한 번의 검사로 가능한 방향과 규칙의 상한을 확인한다.

## R6378 두 기준점을 허용한 정책은 평균을 높였지만 배타합에서 손실이 컸다

[검증 기록](experience-trust-followup.md#r6378-두-기준점을-허용한-정책은-평균을-높였지만-배타합에서-손실이-컸다)에서 부류를 가린 조건의 상충 결과를 확인한다.

## R6379 정수 질량과 최적 개입의 동률을 독립적으로 재현했다

[검증 기록](experience-trust-followup.md#r6379-정수-질량과-최적-개입의-동률을-독립적으로-재현했다)에서 응답에 조건을 둔 최적 정책의 검산을 확인한다.

## R6380 배타합을 더 고려해 개입을 골랐다

[검증 기록](experience-trust-followup.md#r6380-배타합을-더-고려해-개입을-골랐다)에서 부류별 가중치와 선택을 확인한다.

## R6381 관측 오류율과 개별 경험의 신뢰도가 바뀌어도 손실 한도를 지켰다

[검증 기록](experience-trust-followup.md#r6381-관측-오류율과-개별-경험의-신뢰도가-바뀌어도-손실-한도를-지켰다)에서 오류율을 바꿔 확인한 결과를 확인한다.

## R6382 가중된 개입의 동률과 성공 확률을 다시 계산했다

[검증 기록](experience-trust-followup.md#r6382-가중된-개입의-동률과-성공-확률을-다시-계산했다)에서 검산 결과를 확인한다.

## R6383 원인 후보를 늘린 뒤 가능한 쓰기 값을 계산했다

[검증 기록](experience-trust-followup.md#r6383-원인-후보를-늘린-뒤-가능한-쓰기-값을-계산했다)에서 채널 계산을 확인한다.

## R6384 여섯 패키지에서 업무 상황을 바꾼 새 요청을 준비했다

[검증 기록](experience-trust-followup.md#r6384-여섯-패키지에서-업무-상황을-바꾼-새-요청을-준비했다)에서 문장 구성을 확인한다.

## R6385 맥에서 Qwen3.5 0.8B Base의 쓰기를 다시 실행했다

[검증 기록](experience-trust-followup.md#r6385-맥에서-qwen35-08b-base의-쓰기를-다시-실행했다)에서 동결 모델 실행을 확인한다.

## R6386 GB10에서 Gemma 4 E2B의 쓰기를 다시 실행했다

[검증 기록](experience-trust-followup.md#r6386-gb10에서-gemma-4-e2b의-쓰기를-다시-실행했다)에서 동결 모델 실행을 확인한다.

## R6387 문장과 관측마다 내부와 외부의 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6387-문장과-관측마다-내부와-외부의-선택을-고정했다)에서 판독별 선택을 확인한다.

## R6388 결합으로 동시 성공 확률이 올랐지만 외부 최고에 미달했다

[검증 기록](experience-trust-followup.md#r6388-결합으로-동시-성공-확률이-올랐지만-외부-최고에-미달했다)에서 결합 및 개입의 판정을 확인한다.

## R6389 응답별 점수와 독립적인 확률 계산을 비교했다

[검증 기록](experience-trust-followup.md#r6389-응답별-점수와-독립적인-확률-계산을-비교했다)에서 검산 결과를 확인한다.

## R6390 같은 원인 구성에서 출처의 신뢰도만 바꿨다

[검증 기록](experience-trust-followup.md#r6390-같은-원인-구성에서-출처의-신뢰도만-바꿨다)에서 신뢰도만 바꾼 차이를 확인한다.

## R6391 같은 문장을 먼저 읽고 방향만 따로 적용하는 대조를 고정했다

[검증 기록](experience-trust-followup.md#r6391-같은-문장을-먼저-읽고-방향만-따로-적용하는-대조를-고정했다)에서 분리 판독 대조를 확인한다.

## R6392 문장과 경험을 분리한 대조에서 모델마다 다른 결과가 나왔다

[검증 기록](experience-trust-followup.md#r6392-문장과-경험을-분리한-대조에서-모델마다-다른-결과가-나왔다)에서 분리 판독 결과를 확인한다.

## R6393 검사 방향의 개선이 최종 출력에 얼마나 반영되는지 구했다

[검증 기록](experience-trust-followup.md#r6393-검사-방향의-개선이-최종-출력에-얼마나-반영되는지-구했다)에서 현재 조건의 정보 한계를 확인한다.

## R6394 여섯 라이브러리의 실제 설정과 새로운 요청을 준비했다

[검증 기록](experience-trust-followup.md#r6394-여섯-라이브러리의-실제-설정과-새로운-요청을-준비했다)에서 새 요청과 과거 자료의 분리를 확인한다.

## R6395 맥의 Qwen에서 새 문장을 읽었다

[검증 기록](experience-trust-followup.md#r6395-맥의-qwen에서-새-문장을-읽었다)에서 모델 입력과 출력을 확인한다.

## R6396 GB10의 Gemma에서 새 문장을 읽었다

[검증 기록](experience-trust-followup.md#r6396-gb10의-gemma에서-새-문장을-읽었다)에서 모델 입력과 출력을 확인한다.

## R6397 같은 문장에 두 방향의 관측을 짝지어 학습 자료를 만들었다

[검증 기록](experience-trust-followup.md#r6397-같은-문장에-두-방향의-관측을-짝지어-학습-자료를-만들었다)에서 반전 학습과 표적 계산을 확인한다.

## R6398 Qwen에서 쓰기 후의 선택을 직접 학습했다

[검증 기록](experience-trust-followup.md#r6398-qwen에서-쓰기-후의-선택을-직접-학습했다)에서 두 학습 목적과 복원 검사를 확인한다.

## R6399 Gemma에서 최종 답과 점수 변화를 각각 학습했다

[검증 기록](experience-trust-followup.md#r6399-gemma에서-최종-답과-점수-변화를-각각-학습했다)에서 두 시드와 복원 검사를 확인한다.

## R6400 모든 후보의 응답에서 검사할 동작을 먼저 고정했다

[검증 기록](experience-trust-followup.md#r6400-모든-후보의-응답에서-검사할-동작을-먼저-고정했다)에서 선택과 대조 방법을 확인한다.

## R6401 기록한 개입 결과와 현재 동작의 예측을 고정했다

[검증 기록](experience-trust-followup.md#r6401-기록한-개입-결과와-현재-동작의-예측을-고정했다)에서 선택한 개입의 관측을 확인한다.

## R6402 쓰기 후의 답을 직접 학습하면 Qwen에서만 평균이 올랐다

[검증 기록](experience-trust-followup.md#r6402-쓰기-후의-답을-직접-학습하면-qwen에서만-평균이-올랐다)에서 채택 기준별 결과를 확인한다.

## R6403 원인을 하나씩 고정해 두 출력의 성공률을 검산했다

[검증 기록](experience-trust-followup.md#r6403-원인을-하나씩-고정해-두-출력의-성공률을-검산했다)에서 별도의 수치 검산을 확인한다.

## R6404 새 여섯 도구에서도 자주 틀리는 출처의 경험을 보정하면 도움이 됐다

[검증 기록](experience-trust-followup.md#r6404-새-여섯-도구에서도-자주-틀리는-출처의-경험을-보정하면-도움이-됐다)에서 출처별 손익을 확인한다.

## R6405 같은 마지막 층 계산에서 문장을 먼저 읽는 대조가 앞섰다

[검증 기록](experience-trust-followup.md#r6405-같은-마지막-층-계산에서-문장을-먼저-읽는-대조가-앞섰다)에서 같은 마지막 층 연산의 대조를 확인한다.

## R6406 경험과 관계의 부호를 바꿔도 답이 그대로 남는 경우가 있었다

[검증 기록](experience-trust-followup.md#r6406-경험과-관계의-부호를-바꿔도-답이-그대로-남는-경우가-있었다)에서 반전 일관성과 비용을 확인한다.

## R6407 과거 검증 뒤에 출처가 바뀌는 정도를 조절했다

[검증 기록](experience-trust-followup.md#r6407-과거-검증-뒤에-출처가-바뀌는-정도를-조절했다)에서 관측의 변경과 대응을 확인한다.

## R6408 과거 검증의 다수결이 다음 경험을 맞혔는지로 반전을 추정했다

[검증 기록](experience-trust-followup.md#r6408-과거-검증의-다수결이-다음-경험을-맞혔는지로-반전을-추정했다)에서 이력으로 고르는 구간을 확인한다.

## R6409 과거 이력을 늘려도 경험 전환의 이득은 모델마다 달랐다

[검증 기록](experience-trust-followup.md#r6409-과거-이력을-늘려도-경험-전환의-이득은-모델마다-달랐다)에서 환경과 시드별 채택 기준을 확인한다.

## R6410 반전 확률을 그대로 반영한 직접 계산과 비교했다

[검증 기록](experience-trust-followup.md#r6410-반전-확률을-그대로-반영한-직접-계산과-비교했다)에서 같은 정보로 확률을 직접 계산한 결과를 확인한다.

## R6411 반전 관측과 과거 기록별 의사결정을 독립 검산했다

[검증 기록](experience-trust-followup.md#r6411-반전-관측과-과거-기록별-의사결정을-독립-검산했다)에서 검산과 수정한 부분을 확인한다.

## R6412 검사 선택과 신뢰도 보정을 따로 바꾸는 실험을 준비했다

[검증 기록](experience-trust-followup.md#r6412-검사-선택과-신뢰도-보정을-따로-바꾸는-실험을-준비했다)에서 반전율의 두 적용 지점을 확인한다.

## R6413 여섯 라이브러리에서 새 한영 업무 문장을 준비했다

[검증 기록](experience-trust-followup.md#r6413-여섯-라이브러리에서-새-한영-업무-문장을-준비했다)에서 실험 문장의 차이를 확인한다.

## R6414 Qwen에서 새 문장의 두 질문을 읽었다

[검증 기록](experience-trust-followup.md#r6414-qwen에서-새-문장의-두-질문을-읽었다)에서 문장 입력과 모델 출력을 확인한다.

## R6415 Gemma에서 새 문장의 두 질문을 읽었다

[검증 기록](experience-trust-followup.md#r6415-gemma에서-새-문장의-두-질문을-읽었다)에서 문장 입력과 모델 출력을 확인한다.

## R6416 맥의 Qwen에서 연속 신뢰도와 두 기억을 반영했다

[검증 기록](experience-trust-followup.md#r6416-맥의-qwen에서-연속-신뢰도와-두-기억을-반영했다)에서 쓰기와 복원 여부를 확인한다.

## R6417 GB10의 Gemma에서 연속 신뢰도와 두 기억을 반영했다

[검증 기록](experience-trust-followup.md#r6417-gb10의-gemma에서-연속-신뢰도와-두-기억을-반영했다)에서 쓰기와 복원 여부를 확인한다.

## R6418 모든 판독의 선택을 문장의 정답과 결합하기 전에 고정했다

[검증 기록](experience-trust-followup.md#r6418-모든-판독의-선택을-문장의-정답과-결합하기-전에-고정했다)에서 비교별 관측과 연산량을 확인한다.

## R6419 검사 선택을 같게 두면 연속 보정만으로 얻는 이득이 작았다

[검증 기록](experience-trust-followup.md#r6419-검사-선택을-같게-두면-연속-보정만으로-얻는-이득이-작았다)에서 각 요소의 기여를 확인한다.

## R6420 모든 이력과 응답에서 보정한 채널을 직접 합산해 확인했다

[검증 기록](experience-trust-followup.md#r6420-모든-이력과-응답에서-보정한-채널을-직접-합산해-확인했다)에서 관측별 수치 검산을 확인한다.

## R6421 부호 대칭 판독은 평균을 높였지만 추가 연산 기준에 미달했다

[검증 기록](experience-trust-followup.md#r6421-부호-대칭-판독은-평균을-높였지만-추가-연산-기준에-미달했다)에서 두 번 판독하는 방법의 비용과 이득을 확인한다.

## R6422 사용하지 않았던 반전율 여덟 가지에서도 채택 기준을 넘지 못했다

[검증 기록](experience-trust-followup.md#r6422-사용하지-않았던-반전율-여덟-가지에서도-채택-기준을-넘지-못했다)에서 다른 반전율에서의 판정을 확인한다.

## R6423 여섯 도구를 다시 뽑으면 비교 결과가 달라졌다

[검증 기록](experience-trust-followup.md#r6423-여섯-도구를-다시-뽑으면-비교-결과가-달라졌다)에서 도구와 언어에 따른 변동을 확인한다.

## R6424 도구별 합산과 복원 추출의 반복 횟수를 검산했다

[검증 기록](experience-trust-followup.md#r6424-도구별-합산과-복원-추출의-반복-횟수를-검산했다)에서 도구별 민감도 계산을 확인한다.

## R6425 우선 검사할 대상이 달라져도 같은 동작을 고른 손실을 계산했다

[검증 기록](experience-trust-followup.md#r6425-우선-검사할-대상이-달라져도-같은-동작을-고른-손실을-계산했다)에서 어디서 손실이 생겼는지 확인한다.

## R6426 문장 두 개의 점수 순서와 하나씩 판단한 정확도를 비교했다

[검증 기록](experience-trust-followup.md#r6426-문장-두-개의-점수-순서와-하나씩-판단한-정확도를-비교했다)에서 두 문장 순서와 개별 적중의 차이를 확인한다.

## R6427 선택 쌍의 네 가지 경우로 손실 분해를 검산했다

[검증 기록](experience-trust-followup.md#r6427-선택-쌍의-네-가지-경우로-손실-분해를-검산했다)에서 손실 분해의 검산을 확인한다.

## R6428 먼저 확인할 일과 나중에 확인할 일을 명시했다

[검증 기록](experience-trust-followup.md#r6428-먼저-확인할-일과-나중에-확인할-일을-명시했다)에서 질문만 바뀌었는지 확인한다.

## R6429 맥에서 Qwen의 우선순위 질문과 중립 입력을 읽었다

[검증 기록](experience-trust-followup.md#r6429-맥에서-qwen의-우선순위-질문과-중립-입력을-읽었다)에서 모델 버전과 입력 순서를 확인한다.

## R6430 GB10에서 Gemma의 우선순위 질문과 중립 입력을 읽었다

[검증 기록](experience-trust-followup.md#r6430-gb10에서-gemma의-우선순위-질문과-중립-입력을-읽었다)에서 모델 버전과 입력 순서를 확인한다.

## R6431 Qwen에 두 기억을 적용하고 도구별 중립 응답을 계산했다

[검증 기록](experience-trust-followup.md#r6431-qwen에-두-기억을-적용하고-도구별-중립-응답을-계산했다)에서 마지막 층 계산과 비활성 대조를 확인한다.

## R6432 Gemma에 두 기억을 적용하고 도구별 중립 응답을 계산했다

[검증 기록](experience-trust-followup.md#r6432-gemma에-두-기억을-적용하고-도구별-중립-응답을-계산했다)에서 마지막 층 계산과 비활성 대조를 확인한다.

## R6433 중립 문장의 점수를 빼기 전후의 선택을 저장했다

[검증 기록](experience-trust-followup.md#r6433-중립-문장의-점수를-빼기-전후의-선택을-저장했다)에서 보정 순서와 외부 대조를 확인한다.

## R6434 질문에 순서를 명시하자 평균 성공률이 올랐다

[검증 기록](experience-trust-followup.md#r6434-질문에-순서를-명시하자-평균-성공률이-올랐다)에서 성공률과 같은 선택의 손실을 확인한다.

## R6435 평균은 올랐지만 반대 요청을 구별하는 기준은 충족하지 못했다

[검증 기록](experience-trust-followup.md#r6435-평균은-올랐지만-반대-요청을-구별하는-기준은-충족하지-못했다)에서 사전에 정한 네 가지 판정을 확인한다.

## R6436 문장별 선택과 관측 확률로 평균을 다시 계산했다

[검증 기록](experience-trust-followup.md#r6436-문장별-선택과-관측-확률로-평균을-다시-계산했다)에서 문장별 평균과 관측별 확률을 확인한다.

## R6437 현재 기억과 독립인 입력을 뽑는 대조를 구성했다

[검증 기록](experience-trust-followup.md#r6437-현재-기억과-독립인-입력을-뽑는-대조를-구성했다)에서 추출 분포와 방향의 일치를 확인한다.

## R6438 이 과제의 기본 환경에서는 두 방식의 기대 성공률이 같다

[검증 기록](experience-trust-followup.md#r6438-이-과제의-기본-환경에서는-두-방식의-기대-성공률이-같다)에서 분리 조건과 이동 환경의 차이를 확인한다.

## R6439 도구 하나를 제외해 고정 입력과 직접 점수의 기준을 정했다

[검증 기록](experience-trust-followup.md#r6439-도구-하나를-제외해-고정-입력과-직접-점수의-기준을-정했다)에서 도구 제외 선택에 따른 차이를 확인한다.

## R6440 무작위 대조의 등식을 요청별로 검산했다

[검증 기록](experience-trust-followup.md#r6440-무작위-대조의-등식을-요청별로-검산했다)에서 등식과 적용 범위를 확인한다.

## R6441 질문마다 참조하는 이력이 달라지는 과제를 구성했다

[검증 기록](experience-trust-followup.md#r6441-질문마다-참조하는-이력이-달라지는-과제를-구성했다)에서 두 이력의 관측 예산과 분포를 확인한다.

## R6442 공통 방향 하나로는 두 설정을 모두 설명할 수 없었다

[검증 기록](experience-trust-followup.md#r6442-공통-방향-하나로는-두-설정을-모두-설명할-수-없었다)에서 공통 부호의 상한과 선택의 효과를 확인한다.

## R6443 기존 문장 판독으로 참조할 기록을 고르는 시험을 했다

[검증 기록](experience-trust-followup.md#r6443-기존-문장-판독으로-참조할-기록을-고르는-시험을-했다)에서 초점 적중률과 외부 선택의 관계를 확인한다.

## R6444 모든 관측 쌍을 합산해 두 상한과 잘못 고른 이력의 효과를 검산했다

[검증 기록](experience-trust-followup.md#r6444-모든-관측-쌍을-합산해-두-상한과-잘못-고른-이력의-효과를-검산했다)에서 모든 조합에서의 확률 합계를 확인한다.

## R6445 두 이력의 쓰기를 시험할 새 요청을 분리했다

[검증 기록](experience-trust-followup.md#r6445-두-이력의-쓰기를-시험할-새-요청을-분리했다)에서 새 업무 문장과 과거 문장의 구분을 확인한다.

## R6446 맥에서 Qwen으로 새 업무 요청을 읽었다

[검증 기록](experience-trust-followup.md#r6446-맥에서-qwen으로-새-업무-요청을-읽었다)에서 새 요청과 재사용한 입력을 확인한다.

## R6447 GB10에서 Gemma으로 새 업무 요청을 읽었다

[검증 기록](experience-trust-followup.md#r6447-gb10에서-gemma으로-새-업무-요청을-읽었다)에서 새 요청과 재사용한 입력을 확인한다.

## R6448 두 이력을 따로 추출해 부호를 네 가지로 바꿨다

[검증 기록](experience-trust-followup.md#r6448-두-이력을-따로-추출해-부호를-네-가지로-바꿨다)에서 부호 반전과 추출 단위를 확인한다.

## R6449 Qwen에 두 이력의 합과 차를 함께 썼다

[검증 기록](experience-trust-followup.md#r6449-qwen에-두-이력의-합과-차를-함께-썼다)에서 입력 구성과 계산 비용을 확인한다.

## R6450 GB10의 Gemma에서 같은 두 이력을 학습했다

[검증 기록](experience-trust-followup.md#r6450-gb10의-gemma에서-같은-두-이력을-학습했다)에서 훈련 규모와 추가 계산량을 확인한다.

## R6451 두 이력의 방향을 고르거나 섞는 대조까지 고정했다

[검증 기록](experience-trust-followup.md#r6451-두-이력의-방향을-고르거나-섞는-대조까지-고정했다)에서 현재 기억을 제외한 대조와 다른 외부 판독을 확인한다.

## R6452 두 이력을 반영하면 비활성보다 높았고 외부 혼합에는 뒤졌다

[검증 기록](experience-trust-followup.md#r6452-두-이력을-반영하면-비활성보다-높았고-외부-혼합에는-뒤졌다)에서 각 대조와의 차이 및 판정을 확인한다.

## R6453 도구 하나를 빼도 외부 방식이 앞섰다

[검증 기록](experience-trust-followup.md#r6453-도구-하나를-빼도-외부-방식이-앞섰다)에서 도구 구성과 이력 추출의 민감도를 확인한다.

## R6454 서로 다른 동작을 지지하는 기록을 구별할 때 손실이 컸다

[검증 기록](experience-trust-followup.md#r6454-서로-다른-동작을-지지하는-기록을-구별할-때-손실이-컸다)에서 서로 다른 동작을 지지할 때의 판독 효과를 확인한다.

## R6455 각 이력의 오류를 되돌리고 일반 문항 간섭을 확인했다

[검증 기록](experience-trust-followup.md#r6455-각-이력의-오류를-되돌리고-일반-문항-간섭을-확인했다)에서 관측 정정 후 복원과 강제 활성화의 위험을 확인한다.

## R6456 두 방향을 따로 합산해 새 평가 결과를 검산했다

[검증 기록](experience-trust-followup.md#r6456-두-방향을-따로-합산해-새-평가-결과를-검산했다)에서 두 방향별 계산과 최종 판정을 확인한다.

## R6457 두 기록이 같은 동작을 지지할 때 반대 방향도 읽었다

[검증 기록](experience-trust-followup.md#r6457-두-기록이-같은-동작을-지지할-때-반대-방향도-읽었다)에서 앞선 결과의 재사용과 추가 판독 방법을 확인한다.

## R6458 선택적으로 한 번 더 읽을 때의 이득이 기준에 못 미쳤다

[검증 기록](experience-trust-followup.md#r6458-선택적으로-한-번-더-읽을-때의-이득이-기준에-못-미쳤다)에서 평균 판독 비용과 개선 기준을 확인한다.

## R6459 부호를 바꿔도 답이 유지되는 빈도를 측정했다

[검증 기록](experience-trust-followup.md#r6459-부호를-바꿔도-답이-유지되는-빈도를-측정했다)에서 부호 일관성과 점수 분해를 확인한다.

## R6460 일치하는 두 기록의 지시를 항상 따라도 남는 차이를 계산했다

[검증 기록](experience-trust-followup.md#r6460-일치하는-두-기록의-지시를-항상-따라도-남는-차이를-계산했다)에서 일치하는 기록을 따른 뒤에도 남는 차이를 확인한다.

## R6461 반전 입력과 원점수 복원 및 추가 비용을 검산했다

[검증 기록](experience-trust-followup.md#r6461-반전-입력과-원점수-복원-및-추가-비용을-검산했다)에서 원점수 복원과 실제 추가 판독 수를 확인한다.

## R6462 어떤 기록이 질문과 관련 있는지 새 요청에서 시험했다

[검증 기록](experience-trust-followup.md#r6462-어떤-기록이-질문과-관련-있는지-새-요청에서-시험했다)에서 새 입력의 구성과 이전 문장과의 분리를 확인한다.

## R6463 맥에서 Qwen의 질문별 숨은 상태를 수집했다

[검증 기록](experience-trust-followup.md#r6463-맥에서-qwen의-질문별-숨은-상태를-수집했다)에서 입력 순서와 동결 모델 버전을 확인한다.

## R6464 GB10에서 Gemma의 질문별 숨은 상태를 수집했다

[검증 기록](experience-trust-followup.md#r6464-gb10에서-gemma의-질문별-숨은-상태를-수집했다)에서 입력 순서와 동결 모델 버전을 확인한다.

## R6465 같은 도구의 정답을 제외하고 관련성 신호를 학습했다

[검증 기록](experience-trust-followup.md#r6465-같은-도구의-정답을-제외하고-관련성-신호를-학습했다)에서 같은 도구에서의 정답 유입 방지와 학습 방법을 확인한다.

## R6466 훈련에 사용한 이력은 유지하고 평가 이력을 다시 뽑았다

[검증 기록](experience-trust-followup.md#r6466-훈련에-사용한-이력은-유지하고-평가-이력을-다시-뽑았다)에서 동일한 학습 자료와 새 평가 표본을 확인한다.

## R6467 Qwen에서 이전 어댑터와 관련성 어댑터를 같은 입력으로 비교했다

[검증 기록](experience-trust-followup.md#r6467-qwen에서-이전-어댑터와-관련성-어댑터를-같은-입력으로-비교했다)에서 훈련 조건과 비교용 행렬을 확인한다.

## R6468 Gemma에서 같은 두 어댑터를 다시 실행했다

[검증 기록](experience-trust-followup.md#r6468-gemma에서-같은-두-어댑터를-다시-실행했다)에서 두 시드에서 새 행렬과 기존 행렬의 판독을 확인한다.

## R6469 두 모델의 선택을 채점 전에 고정했다

[검증 기록](experience-trust-followup.md#r6469-두-모델의-선택을-채점-전에-고정했다)에서 사전 고정한 내부 선택과 외부 대조를 확인한다.

## R6470 관련성 입력으로 두 모델 모두 개선됐지만 직접 계산이 앞섰다

[검증 기록](experience-trust-followup.md#r6470-관련성-입력으로-두-모델-모두-개선됐지만-직접-계산이-앞섰다)에서 환경군별 점수와 외부 비교 기준을 확인한다.

## R6471 개선은 두 기록이 서로 다른 행동을 권할 때 더 컸다

[검증 기록](experience-trust-followup.md#r6471-개선은-두-기록이-서로-다른-행동을-권할-때-더-컸다)에서 행동 충돌과 일치 구간별 개선 조건을 확인한다.

## R6472 관련성 적중 횟수가 같아도 신뢰도를 조절하면 점수가 달라졌다

[검증 기록](experience-trust-followup.md#r6472-관련성-적중-횟수가-같아도-신뢰도를-조절하면-점수가-달라졌다)에서 초점 적중과 과신 및 행동 전환을 확인한다.

## R6473 도구를 하나씩 제외해도 외부 계산이 앞섰다

[검증 기록](experience-trust-followup.md#r6473-도구를-하나씩-제외해도-외부-계산이-앞섰다)에서 도구 제외 결과와 이력 추출 오차 범위를 확인한다.

## R6474 정정 복원과 비활성 문항 보존을 모두 확인했다

[검증 기록](experience-trust-followup.md#r6474-정정-복원과-비활성-문항-보존을-모두-확인했다)에서 교차 예측 격리와 복원 및 일반 문항 간섭을 확인한다.

## R6475 도구 출력표로 검산하고 새 쓰기의 채택을 보류했다

[검증 기록](experience-trust-followup.md#r6475-도구-출력표로-검산하고-새-쓰기의-채택을-보류했다)에서 보상표 검산과 계산량 및 채택 판정을 확인한다.

## R6476 개발 문장에서 관련성 신호를 줄일 배율을 정했다

[검증 기록](experience-trust-followup.md#r6476-개발-문장에서-관련성-신호를-줄일-배율을-정했다)에서 배율의 계산과 보정 오차를 확인한다.

## R6477 두 기록의 권고가 다를 때만 관련성 신호를 약화했다

[검증 기록](experience-trust-followup.md#r6477-두-기록의-권고가-다를-때만-관련성-신호를-약화했다)에서 충돌 시 보간과 추가 판독 대조를 확인한다.

## R6478 충돌할 때 관련성을 일괄적으로 약하게 만드는 방식은 채택하지 않았다

[검증 기록](experience-trust-followup.md#r6478-충돌할-때-관련성을-일괄적으로-약하게-만드는-방식은-채택하지-않았다)에서 충돌 시 약화의 전체 효과와 기준 미달을 확인한다.

## R6479 잘못 선택한 기록에서 얻은 이득과 맞는 기록에서 잃은 점수를 분리했다

[검증 기록](experience-trust-followup.md#r6479-잘못-선택한-기록에서-얻은-이득과-맞는-기록에서-잃은-점수를-분리했다)에서 정답별 기여도와 독립 합산을 확인한다.

## R6480 동일한 본문에 조치 결정과 원문 확인 지시를 붙였다

[검증 기록](experience-trust-followup.md#r6480-동일한-본문에-조치-결정과-원문-확인-지시를-붙였다)에서 질문 분리와 본문 짝을 확인한다.

## R6481 Qwen에서 두 요청과 두 보기 순서의 상태를 수집했다

[검증 기록](experience-trust-followup.md#r6481-qwen에서-두-요청과-두-보기-순서의-상태를-수집했다)에서 모델 리비전과 입력 행을 확인한다.

## R6482 GB10에서 Gemma의 두 요청 의도를 읽었다

[검증 기록](experience-trust-followup.md#r6482-gb10에서-gemma의-두-요청-의도를-읽었다)에서 두 의도에서 새로 읽은 상태와 보기 점수를 확인한다.

## R6483 의도별 정답을 복원하기 전에 쓰기 여부를 고정했다

[검증 기록](experience-trust-followup.md#r6483-의도별-정답을-복원하기-전에-쓰기-여부를-고정했다)에서 의도 점수와 기억 사용 여부 및 사용하지 않을 때의 선택을 확인한다.

## R6484 본문을 유지하고 의도를 바꾸면 대체로 같은 결정을 내렸다

[검증 기록](experience-trust-followup.md#r6484-본문을-유지하고-의도를-바꾸면-대체로-같은-결정을-내렸다)에서 조치와 원문 확인을 함께 맞힌 수와 표현별 차이를 확인한다.

## R6485 행동 선택의 이득과 원문 확인의 정답 손실이 동시에 나타났다

[검증 기록](experience-trust-followup.md#r6485-행동-선택의-이득과-원문-확인의-정답-손실이-동시에-나타났다)에서 두 과제의 점수와 대조별 차이를 확인한다.

## R6486 문턱을 높이면 필요한 조치도 대부분 사라졌다

[검증 기록](experience-trust-followup.md#r6486-문턱을-높이면-필요한-조치도-대부분-사라졌다)에서 문턱 조정으로 줄어든 원문 오류와 놓친 조치 수를 확인한다.

## R6487 보기 순서와 의도 신호를 바꿔 영향의 크기를 측정했다

[검증 기록](experience-trust-followup.md#r6487-보기-순서와-의도-신호를-바꿔-영향의-크기를-측정했다)에서 문구 분리와 보기 순서 및 무작위 대조를 확인한다.

## R6488 행동을 직접 순회해 검산하고 두 의도 판별 방법을 기각했다

[검증 기록](experience-trust-followup.md#r6488-행동을-직접-순회해-검산하고-두-의도-판별-방법을-기각했다)에서 별도 합산과 채택 판정을 확인한다.

## R6489 하나의 문턱으로는 조치와 원문을 동시에 지킬 수 없었다

[검증 기록](experience-trust-followup.md#r6489-하나의-문턱으로는-조치와-원문을-동시에-지킬-수-없었다)에서 문턱 전수 조사와 질문쌍 내부 순위를 확인한다.

## R6490 같은 본문에서 요청 종류에 따라 달라지는 방향을 학습했다

[검증 기록](experience-trust-followup.md#r6490-같은-본문에서-요청-종류에-따라-달라지는-방향을-학습했다)에서 반차와 중점 학습 및 단일 질문 예측을 확인한다.

## R6491 반차 학습의 개선 방향이 모델마다 달랐다

[검증 기록](experience-trust-followup.md#r6491-반차-학습의-개선-방향이-모델마다-달랐다)에서 같은 입력의 방법별 개선 및 손실을 확인한다.

## R6492 훈련 문구를 제외한 시험과 새 지시의 비교 결과가 달랐다

[검증 기록](experience-trust-followup.md#r6492-훈련-문구를-제외한-시험과-새-지시의-비교-결과가-달랐다)에서 문구 단위 교차 예측과 두 질문을 모두 본 진단을 확인한다.

## R6493 기존 회귀의 재현과 문턱 상한을 별도로 검산했다

[검증 기록](experience-trust-followup.md#r6493-기존-회귀의-재현과-문턱-상한을-별도로-검산했다)에서 회귀 등가성과 동점 처리의 독립 검산을 확인한다.

## R6494 본문과 보기를 빼고 지시만 읽는 시험을 준비했다

[검증 기록](experience-trust-followup.md#r6494-본문과-보기를-빼고-지시만-읽는-시험을-준비했다)에서 개발 문구와 평가 문구의 분리 및 의도 간 짝을 확인한다.

## R6495 Qwen에서 지시만 읽을 때와 전체 요청을 읽을 때의 상태를 얻었다

[검증 기록](experience-trust-followup.md#r6495-qwen에서-지시만-읽을-때와-전체-요청을-읽을-때의-상태를-얻었다)에서 수집 항목과 판독 비용의 구분을 확인한다.

## R6496 Gemma에서 요구하는 답과 피해야 할 답을 따로 읽었다

[검증 기록](experience-trust-followup.md#r6496-gemma에서-요구하는-답과-피해야-할-답을-따로-읽었다)에서 두 응답 관점의 상태와 토큰 수를 확인한다.

## R6497 불확실한 지시만 다시 읽는 정책을 고정했다

[검증 기록](experience-trust-followup.md#r6497-불확실한-지시만-다시-읽는-정책을-고정했다)에서 첫 판독과 재검토 문턱을 확인한다.

## R6498 지시를 따로 읽으니 일부 오작동이 줄었지만 두 지시를 모두 맞히는 기준에는 미달했다

[검증 기록](experience-trust-followup.md#r6498-지시를-따로-읽으니-일부-오작동이-줄었지만-두-지시를-모두-맞히는-기준에는-미달했다)에서 목적과 표현 난도별 판별을 확인한다.

## R6499 조치 성공률은 올랐고 원문 정답 손실은 남았다

[검증 기록](experience-trust-followup.md#r6499-조치-성공률은-올랐고-원문-정답-손실은-남았다)에서 활성 경로의 조치 이득과 원문 손실을 확인한다.

## R6500 선택적 재검토는 항상 다시 읽었을 때와 같은 결정을 냈다

[검증 기록](experience-trust-followup.md#r6500-선택적-재검토는-항상-다시-읽었을-때와-같은-결정을-냈다)에서 재검토량과 무작위 대조의 기대 비용을 확인한다.

## R6501 새 일반 문항에서는 두 모델 모두 기억을 켜지 않았다

[검증 기록](experience-trust-followup.md#r6501-새-일반-문항에서는-두-모델-모두-기억을-켜지-않았다)에서 일반 문항과 보기 순서 및 개발 제외 검사를 확인한다.

## R6502 조치와 토큰 예산의 검산을 통과했고 전체 채택은 보류했다

[검증 기록](experience-trust-followup.md#r6502-조치와-토큰-예산의-검산을-통과했고-전체-채택은-보류했다)에서 독립 정답 및 예산 계산과 판정을 확인한다.

## R6503 같은 훈련 항목을 본문과 함께 읽는 대조를 만들었다

[검증 기록](experience-trust-followup.md#r6503-같은-훈련-항목을-본문과-함께-읽는-대조를-만들었다)에서 같은 개발 문구와 일반 문항을 사용한 대조를 확인한다.

## R6504 기억에 남은 방향이 손상되면 어느 출처를 재확인할까

[검증 기록](experience-trust-followup.md#r6504-기억에-남은-방향이-손상되면-어느-출처를-재확인할까)에서 원본 재확인의 가정과 조회 예산을 확인한다.

## R6505 영향도에 따라 원본을 재확인하면 같은 기대 비용의 무작위 시점보다 나았다

[검증 기록](experience-trust-followup.md#r6505-영향도에-따라-원본을-재확인하면-같은-기대-비용의-무작위-시점보다-나았다)에서 가정한 오류율과 조회 비용별 조치의 차이를 확인한다.

## R6506 원본 복구와 부호 손상을 별도로 열거해 확인했다

[검증 기록](experience-trust-followup.md#r6506-원본-복구와-부호-손상을-별도로-열거해-확인했다)에서 손상된 상태에서 대상을 고르는 검산과 판정을 확인한다.

## R6507 같은 조회율에서는 실제 오류를 찾는 비율도 같았다

[검증 기록](experience-trust-followup.md#r6507-같은-조회율에서는-실제-오류를-찾는-비율도-같았다)에서 기대 오류 발견률과 적용 범위를 확인한다.

## R6508 상충할 때의 이득은 실제 우선 항목과 다른 출처를 고른 경우에 생겼다

[검증 기록](experience-trust-followup.md#r6508-상충할-때의-이득은-실제-우선-항목과-다른-출처를-고른-경우에-생겼다)에서 상충·일치별 이득이 생기는 요청 집단을 확인한다.

## R6509 각 요청에 같은 기대 조회 비용을 배정했다

[검증 기록](experience-trust-followup.md#r6509-각-요청에-같은-기대-조회-비용을-배정했다)에서 영향도와 상충을 결합한 확률 및 요청별 예산을 확인한다.

## R6510 같은 요청 안에서 상충을 우선하면 조치 점수가 더 높았다

[검증 기록](experience-trust-followup.md#r6510-같은-요청-안에서-상충을-우선하면-조치-점수가-더-높았다)에서 네 확인 시점과 내부 및 외부 대조를 확인한다.

## R6511 지시쌍과 이력 표본을 바꿔 본 민감도를 계산했다

[검증 기록](experience-trust-followup.md#r6511-지시쌍과-이력-표본을-바꿔-본-민감도를-계산했다)에서 지시쌍 제외와 이력 재추출의 민감도를 확인한다.

## R6512 실제 부호를 순회해 두 판독의 점수와 조회 횟수를 검산했다

[검증 기록](experience-trust-followup.md#r6512-실제-부호를-순회해-두-판독의-점수와-조회-횟수를-검산했다)에서 독립 합산과 조치 개선 기준을 확인한다.

## R6513 언급 순서는 두고 우선순위를 바꾼 새 요청을 만들었다

[검증 기록](experience-trust-followup.md#r6513-언급-순서는-두고-우선순위를-바꾼-새-요청을-만들었다)에서 새 문장과 기존 자료의 중복 여부를 확인한다.

## R6514 Qwen에서 먼저와 나중을 두 보기 순서로 읽었다

[검증 기록](experience-trust-followup.md#r6514-qwen에서-먼저와-나중을-두-보기-순서로-읽었다)에서 Qwen의 고정 버전과 입력 수를 확인한다.

## R6515 Gemma에서 같은 문장과 두 보기 순서를 읽었다

[검증 기록](experience-trust-followup.md#r6515-gemma에서-같은-문장과-두-보기-순서를-읽었다)에서 Gemma의 고정 버전과 공통 입력을 확인한다.

## R6516 훈련 자료는 그대로 두고 두 환경에서 이력을 다시 뽑았다

[검증 기록](experience-trust-followup.md#r6516-훈련-자료는-그대로-두고-두-환경에서-이력을-다시-뽑았다)에서 표본과 재사용한 훈련 행을 확인한다.

## R6517 Qwen의 입력 제한과 반전 학습을 분리했다

[검증 기록](experience-trust-followup.md#r6517-qwen의-입력-제한과-반전-학습을-분리했다)에서 입력 제한과 반전 학습의 차이를 확인한다.

## R6518 Gemma에서 네 방법과 두 시드를 검증했다

[검증 기록](experience-trust-followup.md#r6518-gemma에서-네-방법과-두-시드를-검증했다)에서 Gemma 실행과 자료 검증을 확인한다.

## R6519 행동 선택과 재확인 규칙을 채점 전에 고정했다

[검증 기록](experience-trust-followup.md#r6519-행동-선택과-재확인-규칙을-채점-전에-고정했다)에서 내부와 외부 대조의 고정 범위를 확인한다.

## R6520 새 조치 요청에서 내부 쓰기는 개선됐고 직접 계산이 앞섰다

[검증 기록](experience-trust-followup.md#r6520-새-조치-요청에서-내부-쓰기는-개선됐고-직접-계산이-앞섰다)에서 방법별 예상 성공률과 판정을 확인한다.

## R6521 근거가 반대로 바뀌면 답도 바뀌는 비율이 올랐다

[검증 기록](experience-trust-followup.md#r6521-근거가-반대로-바뀌면-답도-바뀌는-비율이-올랐다)에서 반전 일관성과 일치 및 상충 구간별 변화를 확인한다.

## R6522 정정한 상태는 복원됐고 일반 문항에서 강제 쓰기는 위험했다

[검증 기록](experience-trust-followup.md#r6522-정정한-상태는-복원됐고-일반-문항에서-강제-쓰기는-위험했다)에서 실행 오차와 정정 복원 및 강제 활성 손실을 확인한다.

## R6523 실제 도구의 출력표에서 기대 성공률을 검산했다

[검증 기록](experience-trust-followup.md#r6523-실제-도구의-출력표에서-기대-성공률을-검산했다)에서 검산 오차와 추가 계산량을 확인한다.

## R6524 조치별로 원본을 확인할 비용을 맞췄다

[검증 기록](experience-trust-followup.md#r6524-조치별로-원본을-확인할-비용을-맞췄다)에서 네 가지 재확인 규칙과 비용 일치를 확인한다.

## R6525 새 조치 요청에서는 영향도와 상충을 함께 쓰는 이득이 재현됐다

[검증 기록](experience-trust-followup.md#r6525-새-조치-요청에서는-영향도와-상충을-함께-쓰는-이득이-재현됐다)에서 모의 저장 오류와 재확인 효과를 확인한다.

## R6526 원본 손상과 확인을 열거해 세 가지 오류율을 검산했다

[검증 기록](experience-trust-followup.md#r6526-원본-손상과-확인을-열거해-세-가지-오류율을-검산했다)에서 오류 주입의 독립 검산을 확인한다.

## R6527 일치 구간의 개선 기준은 일부 시드에서 달성할 수 없었다

[검증 기록](experience-trust-followup.md#r6527-일치-구간의-개선-기준은-일부-시드에서-달성할-수-없었다)에서 두 정보 조건에서의 상한과 개선 여지를 확인한다.

## R6528 정정으로 선택이 좋아질 가능성을 기준으로 원본을 정렬했다

[검증 기록](experience-trust-followup.md#r6528-정정으로-선택이-좋아질-가능성을-기준으로-원본을-정렬했다)에서 정정 가치의 추정식과 동점 처리를 확인한다.

## R6529 정정 이득으로 순서를 정한 방법이 두 대조를 모두 앞섰다

[검증 기록](experience-trust-followup.md#r6529-정정-이득으로-순서를-정한-방법이-두-대조를-모두-앞섰다)에서 기대 조회를 맞춘 순위 규칙의 효과를 확인한다.

## R6530 손상을 발견한 비율은 같았지만 정정한 결과는 달랐다

[검증 기록](experience-trust-followup.md#r6530-손상을-발견한-비율은-같았지만-정정한-결과는-달랐다)에서 손상 발견 확률과 성공률의 차이를 확인한다.

## R6531 확인 시점만 더 잘 골라도 내부 방식의 채택 기준에 닿지 못했다

[검증 기록](experience-trust-followup.md#r6531-확인-시점만-더-잘-골라도-내부-방식의-채택-기준에-닿지-못했다)에서 고정된 출처와 행동에서 개선할 수 있는 범위를 확인한다.

## R6532 시간에 따라 서로 다른 출처가 틀리는 상황을 준비했다

[검증 기록](experience-trust-followup.md#r6532-시간에-따라-서로-다른-출처가-틀리는-상황을-준비했다)에서 새 본문과 출처별 오류 실험 계획을 확인한다.

## R6533 Qwen에서 새로운 우선순위 요청을 읽었다

[검증 기록](experience-trust-followup.md#r6533-qwen에서-새로운-우선순위-요청을-읽었다)에서 Qwen 입력과 버전 고정을 확인한다.

## R6534 Gemma에서도 같은 요청을 읽었다

[검증 기록](experience-trust-followup.md#r6534-gemma에서도-같은-요청을-읽었다)에서 Gemma 입력과 버전 고정을 확인한다.

## R6535 같은 순서의 조치 요청에서 네 가지 오류 조건을 비교했다

[검증 기록](experience-trust-followup.md#r6535-같은-순서의-조치-요청에서-네-가지-오류-조건을-비교했다)에서 변화 조건과 대응된 경로 구성을 확인한다.

## R6536 원본을 확인한 출처의 신뢰도만 갱신했다

[검증 기록](experience-trust-followup.md#r6536-원본을-확인한-출처의-신뢰도만-갱신했다)에서 원본 확인 예산과 신뢰도 갱신 식을 확인한다.

## R6537 Qwen에서 다섯 조회 및 갱신 방법으로 내부 상태를 다시 계산했다

[검증 기록](experience-trust-followup.md#r6537-qwen에서-다섯-조회-및-갱신-방법으로-내부-상태를-다시-계산했다)에서 Qwen에서 두 채널에 적용한 신뢰도를 확인한다.

## R6538 Gemma에서 같은 정책과 대응 경로를 실행했다

[검증 기록](experience-trust-followup.md#r6538-gemma에서-같은-정책과-대응-경로를-실행했다)에서 Gemma의 고정 가중치와 실행을 확인한다.

## R6539 두 신뢰도 시험의 행동 선택을 모두 채점 전에 고정했다

[검증 기록](experience-trust-followup.md#r6539-두-신뢰도-시험의-행동-선택을-모두-채점-전에-고정했다)에서 고정한 행동과 비교 방법을 확인한다.

## R6540 강한 변화에서 최근 확인 결과를 반영하는 효과를 확인했다

[검증 기록](experience-trust-followup.md#r6540-강한-변화에서-최근-확인-결과를-반영하는-효과를-확인했다)에서 기존 경험을 약화하거나 뒤집는 효과와 직접 계산 대조를 확인한다.

## R6541 문제가 생기는 출처가 바뀐 직후에 최근 이력의 약점이 드러났다

[검증 기록](experience-trust-followup.md#r6541-문제가-생기는-출처가-바뀐-직후에-최근-이력의-약점이-드러났다)에서 변화 직후와 다음 묶음의 회복 추이를 확인한다.

## R6542 선택한 원본과 시점 밖의 정보가 결정에 섞이는지 검사했다

[검증 기록](experience-trust-followup.md#r6542-선택한-원본과-시점-밖의-정보가-결정에-섞이는지-검사했다)에서 원본 접근 범위와 복원 및 일반 문항 검사를 확인한다.

## R6543 실제 도구 출력으로 모든 경로의 점수를 다시 계산했다

[검증 기록](experience-trust-followup.md#r6543-실제-도구-출력으로-모든-경로의-점수를-다시-계산했다)에서 두 방향을 직접 열거한 검산을 확인한다.

## R6544 같은 경로를 유지한 채 다시 뽑아 개선 폭의 변동을 계산했다

[검증 기록](experience-trust-followup.md#r6544-같은-경로를-유지한-채-다시-뽑아-개선-폭의-변동을-계산했다)에서 조건부 경로 재표집과 신뢰도 효과의 범위를 확인한다.

## R6545 원본 확인 예산과 세 가지 판정을 따로 검증했다

[검증 기록](experience-trust-followup.md#r6545-원본-확인-예산과-세-가지-판정을-따로-검증했다)에서 관측 횟수와 추가 연산 및 독립 판정을 확인한다.

## R6546 같은 원본 확인 기록에서 오류율이 갑자기 바뀔 가능성을 반영했다

[검증 기록](experience-trust-followup.md#r6546-같은-원본-확인-기록에서-오류율이-갑자기-바뀔-가능성을-반영했다)에서 분포 갱신과 확인 결과의 재사용을 확인한다.

## R6547 변화 가능성을 반영해 Qwen 내부 쓰기를 다시 실행했다

[검증 기록](experience-trust-followup.md#r6547-변화-가능성을-반영해-qwen-내부-쓰기를-다시-실행했다)에서 Qwen 추가 실행을 확인한다.

## R6548 변화 가능성을 반영해 Gemma 내부 쓰기를 다시 실행했다

[검증 기록](experience-trust-followup.md#r6548-변화-가능성을-반영해-gemma-내부-쓰기를-다시-실행했다)에서 Gemma 추가 실행을 확인한다.

## R6549 두 갱신 방식의 고정 입력 대조를 확인했다

[검증 기록](experience-trust-followup.md#r6549-두-갱신-방식의-고정-입력-대조를-확인했다)에서 공유 입력의 일치와 추가 선택 고정을 확인한다.

## R6550 분포를 갱신하면 빠른 변화에서 두 모델 모두 개선됐다

[검증 기록](experience-trust-followup.md#r6550-분포를-갱신하면-빠른-변화에서-두-모델-모두-개선됐다)에서 네 오류 조건에서 추가 갱신의 효과를 확인한다.

## R6551 검사 사이의 추정과 두 방법의 차이를 독립 검산했다

[검증 기록](experience-trust-followup.md#r6551-검사-사이의-추정과-두-방법의-차이를-독립-검산했다)에서 독립 계산과 추정 방식 간 차이의 범위를 확인한다.

## R6552 같은 신뢰도에서 마지막 쓰기에 전달할 두 기억의 정보를 바꿨다

[검증 기록](experience-trust-followup.md#r6552-같은-신뢰도에서-마지막-쓰기에-전달할-두-기억의-정보를-바꿨다)에서 개별 기여의 역산과 채널 대조의 범위를 확인한다.

## R6553 세 가지 기억 입력으로 Qwen을 다시 실행했다

[검증 기록](experience-trust-followup.md#r6553-세-가지-기억-입력으로-qwen을-다시-실행했다)에서 모델에 실제로 쓰인 입력의 순서를 확인한다.

## R6554 Gemma에서 세 가지 기억 입력과 외부 학습 대조를 실행했다

[검증 기록](experience-trust-followup.md#r6554-gemma에서-세-가지-기억-입력과-외부-학습-대조를-실행했다)에서 GB10 대조 실행을 확인한다.

## R6555 합만 본 외부 계산의 선택은 동일했다

[검증 기록](experience-trust-followup.md#r6555-합만-본-외부-계산의-선택은-동일했다)에서 근거 합과 직접 선택의 일치를 확인한다.

## R6556 두 기억을 함께 쓰는 이득과 따로 전달하는 이득은 달랐다

[검증 기록](experience-trust-followup.md#r6556-두-기억을-함께-쓰는-이득과-따로-전달하는-이득은-달랐다)에서 단일 채널과 합 보존 대조의 차이를 확인한다.

## R6557 합이 같아도 상충하는 근거에서 주로 선택이 달라졌다

[검증 기록](experience-trust-followup.md#r6557-합이-같아도-상충하는-근거에서-주로-선택이-달라졌다)에서 합을 유지한 상태의 선택 변화와 순효과를 확인한다.

## R6558 합만 남겼을 때의 변화는 모델에 따라 달랐다

[검증 기록](experience-trust-followup.md#r6558-합만-남겼을-때의-변화는-모델에-따라-달랐다)에서 세 대조에 대한 경로별 차이의 범위를 확인한다.

## R6559 실제 출력으로 조합과 분리 표현의 판정을 확인했다

[검증 기록](experience-trust-followup.md#r6559-실제-출력으로-조합과-분리-표현의-판정을-확인했다)에서 도구 출력표에 의한 검산과 검사 범위를 확인한다.

## R6560 Qwen에서 세 표현으로 숨은 상태와 보기 점수를 다시 확인했다

[검증 기록](experience-trust-followup.md#r6560-qwen에서-세-표현으로-숨은-상태와-보기-점수를-다시-확인했다)에서 전체 모델에 입력한 표본과 복원 절차를 확인한다.

## R6561 Gemma에서 같은 규칙으로 세 표현을 검증했다

[검증 기록](experience-trust-followup.md#r6561-gemma에서-같은-규칙으로-세-표현을-검증했다)에서 모델별 신뢰도를 반영한 전체 실행을 확인한다.

## R6562 세 입력 표현에서 전체 모델의 선택과 시간순 기록이 일치했다

[검증 기록](experience-trust-followup.md#r6562-세-입력-표현에서-전체-모델의-선택과-시간순-기록이-일치했다)에서 표현별 전체 모델과 시간순 결과의 일치를 확인한다.

## R6563 두 기억을 더하기 전에 문장을 읽을지 비교할 새 요청을 만들었다

[검증 기록](experience-trust-followup.md#r6563-두-기억을-더하기-전에-문장을-읽을지-비교할-새-요청을-만들었다)에서 새 요청과 우선순위 쌍을 확인한다.

## R6564 Qwen에서 새 한영 문장을 읽었다

[검증 기록](experience-trust-followup.md#r6564-qwen에서-새-한영-문장을-읽었다)에서 모델 상태와 입력 순서를 확인한다.

## R6565 Gemma에서 같은 질문 상태를 얻었다

[검증 기록](experience-trust-followup.md#r6565-gemma에서-같은-질문-상태를-얻었다)에서 모델 상태와 입력 순서를 확인한다.

## R6566 두 출처의 오류율이 불규칙하게 바뀌는 조건을 추가했다

[검증 기록](experience-trust-followup.md#r6566-두-출처의-오류율이-불규칙하게-바뀌는-조건을-추가했다)에서 공통 난수와 전환 시점을 확인한다.

## R6567 확인한 원본과 신뢰도를 여섯 입력 방식에 똑같이 제공했다

[검증 기록](experience-trust-followup.md#r6567-확인한-원본과-신뢰도를-여섯-입력-방식에-똑같이-제공했다)에서 확인 예산과 조건별 신뢰도를 확인한다.

## R6568 Qwen에서 두 가지 축약과 관련성 완화를 교차했다

[검증 기록](experience-trust-followup.md#r6568-qwen에서-두-가지-축약과-관련성-완화를-교차했다)에서 Qwen의 학습과 대조 가중치를 확인한다.

## R6569 Gemma에 같은 여섯 가지 쓰기 방식을 적용했다

[검증 기록](experience-trust-followup.md#r6569-gemma에-같은-여섯-가지-쓰기-방식을-적용했다)에서 Gemma의 학습과 대조 가중치를 확인한다.

## R6570 두 모델에서 채점 전에 모든 조치 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6570-두-모델에서-채점-전에-모든-조치-선택을-고정했다)에서 정보가 같은 비교군의 선택을 확인한다.

## R6571 더 작은 쓰기 행렬의 성능이 안정 조건에서 흔들렸다

[검증 기록](experience-trust-followup.md#r6571-더-작은-쓰기-행렬의-성능이-안정-조건에서-흔들렸다)에서 개선과 소형화 및 우위 판정을 확인한다.

## R6572 같은 크기의 두 축약 방식은 모델별로 차이가 났다

[검증 기록](experience-trust-followup.md#r6572-같은-크기의-두-축약-방식은-모델별로-차이가-났다)에서 입력과 관련성 효과의 차이를 확인한다.

## R6573 쓰기 방법에 따른 선택 변화가 두 출처의 충돌에 집중됐다

[검증 기록](experience-trust-followup.md#r6573-쓰기-방법에-따른-선택-변화가-두-출처의-충돌에-집중됐다)에서 충돌 여부별 이득과 손실을 확인한다.

## R6574 미래의 결과와 확인하지 않은 기록을 바꿔 선택을 검산했다

[검증 기록](experience-trust-followup.md#r6574-미래의-결과와-확인하지-않은-기록을-바꿔-선택을-검산했다)에서 시점별 관측 제한을 확인한다.

## R6575 도구 출력표로 모든 판독 경로의 보상을 다시 계산했다

[검증 기록](experience-trust-followup.md#r6575-도구-출력표로-모든-판독-경로의-보상을-다시-계산했다)에서 경로별 보상 검산을 확인한다.

## R6576 직접 계산과의 차이는 Gemma에서 더 컸다

[검증 기록](experience-trust-followup.md#r6576-직접-계산과의-차이는-gemma에서-더-컸다)에서 경로 불확실성과 비교 방법을 확인한다.

## R6577 쓰기 행렬은 작아졌고 마지막 층의 계산은 대부분 남았다

[검증 기록](experience-trust-followup.md#r6577-쓰기-행렬은-작아졌고-마지막-층의-계산은-대부분-남았다)에서 파라미터와 계산량의 차이를 확인한다.

## R6578 정정 후 복원과 일반 문항에서의 비활성 경로를 확인했다

[검증 기록](experience-trust-followup.md#r6578-정정-후-복원과-일반-문항에서의-비활성-경로를-확인했다)에서 정정과 일반 문항의 선택을 확인한다.

## R6579 재기록 사실은 같고 원본만 달라지는 네 조건을 만들었다

[검증 기록](experience-trust-followup.md#r6579-재기록-사실은-같고-원본만-달라지는-네-조건을-만들었다)에서 대칭인 두 원본 분포를 확인한다.

## R6580 한 출처에 한 가지 질문만 허용했다

[검증 기록](experience-trust-followup.md#r6580-한-출처에-한-가지-질문만-허용했다)에서 확인 권한과 응답 시점을 확인한다.

## R6581 확인한 한 비트를 다음 요청부터 반영했다

[검증 기록](experience-trust-followup.md#r6581-확인한-한-비트를-다음-요청부터-반영했다)에서 기록을 반영하는 아홉 규칙을 확인한다.

## R6582 방향 확인으로 평균 점수가 올랐지만 사전 기준에 미달했다

[검증 기록](experience-trust-followup.md#r6582-방향-확인으로-평균-점수가-올랐지만-사전-기준에-미달했다)에서 미확인 요청에 대한 두 판정을 확인한다.

## R6583 같은 재기록 표지가 반대 방향을 뜻할 수 있다

[검증 기록](experience-trust-followup.md#r6583-같은-재기록-표지가-반대-방향을-뜻할-수-있다)에서 표지만으로 알 수 없는 정보를 확인한다.

## R6584 방향이 바뀐 뒤 다시 믿기까지 지연이 있었다

[검증 기록](experience-trust-followup.md#r6584-방향이-바뀐-뒤-다시-믿기까지-지연이-있었다)에서 평균 방향의 회복 지연을 확인한다.

## R6585 경로별로 다시 뽑아도 방향 확인의 평균 이득이 남았다

[검증 기록](experience-trust-followup.md#r6585-경로별로-다시-뽑아도-방향-확인의-평균-이득이-남았다)에서 경로 단위 변동을 확인한다.

## R6586 현재 답을 미리 쓰지 않았는지 독립적으로 검산했다

[검증 기록](experience-trust-followup.md#r6586-현재-답을-미리-쓰지-않았는지-독립적으로-검산했다)에서 가중치와 도구 보상을 확인한다.

## R6587 독립 표본에 글 순서와 일반 문항을 넣었다

[검증 기록](experience-trust-followup.md#r6587-독립-표본에-글-순서와-일반-문항을-넣었다)에서 기능 언급 순서와 우선순위의 균형을 확인한다.

## R6588 Qwen에서 선택지 전후의 동결 상태를 읽었다

[검증 기록](experience-trust-followup.md#r6588-qwen에서-선택지-전후의-동결-상태를-읽었다)에서 Qwen의 입력 분리를 확인한다.

## R6589 Gemma에서 보기 전과 보기 후의 상태를 읽었다

[검증 기록](experience-trust-followup.md#r6589-gemma에서-보기-전과-보기-후의-상태를-읽었다)에서 Gemma의 보기 노출 범위를 확인한다.

## R6590 새 오류 경로에서 반전과 무관한 치환을 함께 시험했다

[검증 기록](experience-trust-followup.md#r6590-새-오류-경로에서-반전과-무관한-치환을-함께-시험했다)에서 독립 경로와 관측 공유 범위를 확인한다.

## R6591 확인 시점에 따라 당장 반영할 근거와 다음부터 쓸 근거를 구분했다

[검증 기록](experience-trust-followup.md#r6591-확인-시점에-따라-당장-반영할-근거와-다음부터-쓸-근거를-구분했다)에서 방법별로 동일한 관측 예산을 확인한다.

## R6592 Qwen의 세 행렬을 재학습 없이 새 경로에 적용했다

[검증 기록](experience-trust-followup.md#r6592-qwen의-세-행렬을-재학습-없이-새-경로에-적용했다)에서 동결 가중치와 입력을 확인한다.

## R6593 Gemma의 세 행렬을 재학습 없이 새 경로에 적용했다

[검증 기록](experience-trust-followup.md#r6593-gemma의-세-행렬을-재학습-없이-새-경로에-적용했다)에서 동결 가중치와 입력을 확인한다.

## R6594 질문을 읽고 기억을 쓸지 예측했다

[검증 기록](experience-trust-followup.md#r6594-질문을-읽고-기억을-쓸지-예측했다)에서 학습 분리와 적용 기준을 확인한다.

## R6595 일곱 조건과 자동 적용 시의 선택을 채점 전에 고정했다

[검증 기록](experience-trust-followup.md#r6595-일곱-조건과-자동-적용-시의-선택을-채점-전에-고정했다)에서 고정한 선택과 대조군을 확인한다.

## R6596 쓰기 행렬 소형화는 독립 표본에서 재현됐고 고유 우위는 미달했다

[검증 기록](experience-trust-followup.md#r6596-쓰기-행렬-소형화는-독립-표본에서-재현됐고-고유-우위는-미달했다)에서 소형화와 고유 이득의 판정을 확인한다.

## R6597 질문이 달라졌을 때 기억 적용 판단이 두 모델에서 다르게 실패했다

[검증 기록](experience-trust-followup.md#r6597-질문이-달라졌을-때-기억-적용-판단이-두-모델에서-다르게-실패했다)에서 적용률과 오활성률을 확인한다.

## R6598 자동으로 켠 기억이 기존 정답을 바꾸는지 확인했다

[검증 기록](experience-trust-followup.md#r6598-자동으로-켠-기억이-기존-정답을-바꾸는지-확인했다)에서 비활성과 자동 및 강제 적용의 차이를 확인한다.

## R6599 무관한 기록으로 치환되는 조건에도 두 기억을 함께 썼다

[검증 기록](experience-trust-followup.md#r6599-무관한-기록으로-치환되는-조건에도-두-기억을-함께-썼다)에서 원본 확인 기회가 없을 때의 성능을 확인한다.

## R6600 두 가지 확인 방식에 미래 정보가 섞이는지 검산했다

[검증 기록](experience-trust-followup.md#r6600-두-가지-확인-방식에-미래-정보가-섞이는지-검산했다)에서 노출된 정보 범위를 확인한다.

## R6601 치환 전 원본과 도구 출력으로 경로 점수를 다시 계산했다

[검증 기록](experience-trust-followup.md#r6601-치환-전-원본과-도구-출력으로-경로-점수를-다시-계산했다)에서 도구 보상과 경로별 검산을 확인한다.

## R6602 강한 변화와 불규칙한 변화에서 작은 점수 차이를 추정했다

[검증 기록](experience-trust-followup.md#r6602-강한-변화와-불규칙한-변화에서-작은-점수-차이를-추정했다)에서 개별 비교의 경로 변동을 확인한다.

## R6603 행렬이 줄어든 만큼과 판별기에 필요한 비용을 따로 셌다

[검증 기록](experience-trust-followup.md#r6603-행렬이-줄어든-만큼과-판별기에-필요한-비용을-따로-셌다)에서 쓰기와 적용 판단의 비용을 확인한다.

## R6604 새 문항에서 복원과 두 보기 순서를 확인했다

[검증 기록](experience-trust-followup.md#r6604-새-문항에서-복원과-두-보기-순서를-확인했다)에서 정정과 전체 모델 예측을 확인한다.

## R6605 글자와 길이를 그대로 두고 적용해야 할 기준만 바꿨다

[검증 기록](experience-trust-followup.md#r6605-글자와-길이를-그대로-두고-적용해야-할-기준만-바꿨다)에서 같은 단어 안에서 바뀌는 지시를 확인한다.

## R6606 Qwen에서 두 기준이 모두 보이는 요청을 읽었다

[검증 기록](experience-trust-followup.md#r6606-qwen에서-두-기준이-모두-보이는-요청을-읽었다)에서 선택지 이전의 상태를 확인한다.

## R6607 Gemma에서 같은 기준과 지시를 읽었다

[검증 기록](experience-trust-followup.md#r6607-gemma에서-같은-기준과-지시를-읽었다)에서 선택지 이전의 상태를 확인한다.

## R6608 기존 판별기의 가중치를 얼리고 지시 순서에 대한 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6608-기존-판별기의-가중치를-얼리고-지시-순서에-대한-선택을-고정했다)에서 판별기의 가중치 고정을 확인한다.

## R6609 같은 본문의 네 가지 지시를 모두 맞힌 사례가 없었다

[검증 기록](experience-trust-followup.md#r6609-같은-본문의-네-가지-지시를-모두-맞힌-사례가-없었다)에서 여섯 방법의 지시별 정답률을 확인한다.

## R6610 지시문에서 적용할 기준을 직접 읽어 정답을 검산했다

[검증 기록](experience-trust-followup.md#r6610-지시문에서-적용할-기준을-직접-읽어-정답을-검산했다)에서 정답 순서와 연속 점수를 확인한다.

## R6611 두 중간 판단으로 나눈 방법을 다른 본문과 문구에서 시험했다

[검증 기록](experience-trust-followup.md#r6611-두-중간-판단으로-나눈-방법을-다른-본문과-문구에서-시험했다)에서 본문 분리와 출처 정정을 확인한다.

## R6612 Qwen에서 다른 본문의 두 질문 형식을 읽었다

[검증 기록](experience-trust-followup.md#r6612-qwen에서-다른-본문의-두-질문-형식을-읽었다)에서 동결 출력과 등록 주소를 확인한다.

## R6613 Gemma에서 두 형식의 질문을 같은 순서로 읽었다

[검증 기록](experience-trust-followup.md#r6613-gemma에서-두-형식의-질문을-같은-순서로-읽었다)에서 동결 출력과 등록 주소를 확인한다.

## R6614 적용 여부를 한 번에 읽거나 두 판단의 부호를 곱했다

[검증 기록](experience-trust-followup.md#r6614-적용-여부를-한-번에-읽거나-두-판단의-부호를-곱했다)에서 두 판단과 계산 대조를 확인한다.

## R6615 두 판단으로 나눠도 새 문구의 적용 기준을 통과하지 못했다

[검증 기록](experience-trust-followup.md#r6615-두-판단으로-나눠도-새-문구의-적용-기준을-통과하지-못했다)에서 언어와 문구별 적용 판단을 확인한다.

## R6616 기준 나열 순서와 지시 번호 중 어느 쪽이 어려웠나

[검증 기록](experience-trust-followup.md#r6616-기준-나열-순서와-지시-번호-중-어느-쪽이-어려웠나)에서 성분별 실패와 상쇄를 확인한다.

## R6617 규칙 순서와 지시 번호를 질문에서 직접 복구해 검산했다

[검증 기록](experience-trust-followup.md#r6617-규칙-순서와-지시-번호를-질문에서-직접-복구해-검산했다)에서 질문 해석과 독립 릿지 해를 확인한다.

## R6618 문구가 바뀌면 정확도 추정 범위도 달라졌다

[검증 기록](experience-trust-followup.md#r6618-문구가-바뀌면-정확도-추정-범위도-달라졌다)에서 본문 단위의 불확실성을 확인한다.

## R6619 점검과 글 순서를 묻는 한영 질문을 짝지었다

[검증 기록](experience-trust-followup.md#r6619-점검과-글-순서를-묻는-한영-질문을-짝지었다)에서 두 의도와 문구 배정 방법을 확인한다.

## R6620 Qwen에서 질문 구간과 마지막 위치를 저장했다

[검증 기록](experience-trust-followup.md#r6620-qwen에서-질문-구간과-마지막-위치를-저장했다)에서 보기 전과 후의 입력을 확인한다.

## R6621 Gemma에서 질문 구간을 모두 읽도록 수정했다

[검증 기록](experience-trust-followup.md#r6621-gemma에서-질문-구간을-모두-읽도록-수정했다)에서 보기 전과 후의 입력을 확인한다.

## R6622 질문을 읽는 위치에 따라 기억 사용 여부를 예측했다

[검증 기록](experience-trust-followup.md#r6622-질문을-읽는-위치에-따라-기억-사용-여부를-예측했다)에서 보기 전 추출과 학습 분리를 확인한다.

## R6623 중간층 평균은 두 모델 모두 문자 방식에 못 미쳤다

[검증 기록](experience-trust-followup.md#r6623-중간층-평균은-두-모델-모두-문자-방식에-못-미쳤다)에서 역할별 정확도와 일반 오활성을 확인한다.

## R6624 문구와 도구를 함께 바꿔 뽑으면 불확실성이 크다

[검증 기록](experience-trust-followup.md#r6624-문구와-도구를-함께-바꿔-뽑으면-불확실성이-크다)에서 두 언어에서 문구와 도구를 함께 뽑은 구간을 확인한다.

## R6625 Qwen의 두 질문에서 따로 쓰기 벡터를 만들었다

[검증 기록](experience-trust-followup.md#r6625-qwen의-두-질문에서-따로-쓰기-벡터를-만들었다)에서 기존 행렬과 새 질문으로 계산한 쓰기를 확인한다.

## R6626 Gemma에서도 두 질문을 동일한 기록에 대조했다

[검증 기록](experience-trust-followup.md#r6626-gemma에서도-두-질문을-동일한-기록에-대조했다)에서 기존 행렬과 새 질문으로 계산한 쓰기를 확인한다.

## R6627 각 역할에서 같은 과거를 읽은 선택을 고정했다

[검증 기록](experience-trust-followup.md#r6627-각-역할에서-같은-과거를-읽은-선택을-고정했다)에서 관측 순서와 비활성 답의 일치를 확인한다.

## R6628 점검 요청에서 기록을 쓰면 나아졌지만 직접 계산이 앞섰다

[검증 기록](experience-trust-followup.md#r6628-점검-요청에서-기록을-쓰면-나아졌지만-직접-계산이-앞섰다)에서 같은 활성 판정과 근거의 기대 성공률을 확인한다.

## R6629 글에 적힌 순서를 묻자 과거 경험이 정답을 바꿨다

[검증 기록](experience-trust-followup.md#r6629-글에-적힌-순서를-묻자-과거-경험이-정답을-바꿨다)에서 기존 정답을 잃은 경우와 얻은 경우를 확인한다.

## R6630 직접 검산한 선택과 도구 보상이 일치했다

[검증 기록](experience-trust-followup.md#r6630-직접-검산한-선택과-도구-보상이-일치했다)에서 선택과 점수의 독립 검산을 확인한다.

## R6631 같은 경로에서 직접 계산과의 격차를 추정했다

[검증 기록](experience-trust-followup.md#r6631-같은-경로에서-직접-계산과의-격차를-추정했다)에서 경로 재표집 구간을 확인한다.

## R6632 질문 평균 방식은 적용과 보존 기준에 미달했다

[검증 기록](experience-trust-followup.md#r6632-질문-평균-방식은-적용과-보존-기준에-미달했다)에서 사전에 고정한 채택 조건을 확인한다.

## R6633 본문이 같은 두 질문의 차이를 학습했다

[검증 기록](experience-trust-followup.md#r6633-본문이-같은-두-질문의-차이를-학습했다)에서 두 분류기와 문자 대조의 훈련을 확인한다.

## R6634 두 지시의 차이도 낯선 질문으로 이어지지 않았다

[검증 기록](experience-trust-followup.md#r6634-두-지시의-차이도-낯선-질문으로-이어지지-않았다)에서 짝지은 지시의 일반화를 확인한다.

## R6635 점검 요청에 더 자주 켜니 무관한 요청에서도 손실이 커졌다

[검증 기록](experience-trust-followup.md#r6635-점검-요청에-더-자주-켜니-무관한-요청에서도-손실이-커졌다)에서 동일 경로에서의 손익을 확인한다.

## R6636 점검 점수의 개선만으로는 채택할 수 없었다

[검증 기록](experience-trust-followup.md#r6636-점검-점수의-개선만으로는-채택할-수-없었다)에서 두 판정기의 조건별 결론을 확인한다.

## R6637 기억을 켜는 시점만 바꿀 때의 상한을 구했다

[검증 기록](experience-trust-followup.md#r6637-기억을-켜는-시점만-바꿀-때의-상한을-구했다)에서 선택 시점만 바꾸는 개선의 한계를 확인한다.

## R6638 직접 계산을 이길 목표에는 쓰기나 근거의 변화가 필요했다

[검증 기록](experience-trust-followup.md#r6638-직접-계산을-이길-목표에는-쓰기나-근거의-변화가-필요했다)에서 실제 후보가 상한을 지키는지 확인한다.

## R6639 쓰기 결과를 바꿀 수 있을 때의 상한을 따로 계산했다

[검증 기록](experience-trust-followup.md#r6639-쓰기-결과를-바꿀-수-있을-때의-상한을-따로-계산했다)에서 현재 적용 판단에서 내부 쓰기를 바꿀 여지를 확인한다.

## R6640 점검과 원문 보존에 필요한 최소 변경 수를 계산했다

[검증 기록](experience-trust-followup.md#r6640-점검과-원문-보존에-필요한-최소-변경-수를-계산했다)에서 두 종류의 응답에서 변경이 필요한 최소 횟수를 확인한다.

## R6641 한 번 덜 바꾸면 기준에 못 미치는지 검산했다

[검증 기록](experience-trust-followup.md#r6641-한-번-덜-바꾸면-기준에-못-미치는지-검산했다)에서 답을 바꾸는 최소 횟수의 검산을 확인한다.

## R6642 두 역할을 한 쌍으로 학습하고 쓰기 방향을 다르게 했다

[검증 기록](experience-trust-followup.md#r6642-두-역할을-한-쌍으로-학습하고-쓰기-방향을-다르게-했다)에서 두 역할의 대응과 훈련 자료 분리를 확인한다.

## R6643 Qwen에서 학습용 두 지시의 내부 상태를 읽었다

[검증 기록](experience-trust-followup.md#r6643-qwen에서-학습용-두-지시의-내부-상태를-읽었다)에서 훈련용 두 보기와 모델 버전을 확인한다.

## R6644 Gemma에서 학습용 두 지시의 내부 상태를 읽었다

[검증 기록](experience-trust-followup.md#r6644-gemma에서-학습용-두-지시의-내부-상태를-읽었다)에서 훈련용 두 보기와 모델 버전을 확인한다.

## R6645 Qwen에서 기억 적용 점수와 쓰기 방향을 함께 사용했다

[검증 기록](experience-trust-followup.md#r6645-qwen에서-기억-적용-점수와-쓰기-방향을-함께-사용했다)에서 조건부 쓰기와 직접 계산 학습을 확인한다.

## R6646 Gemma에서 기억 적용 점수와 쓰기 방향을 함께 사용했다

[검증 기록](experience-trust-followup.md#r6646-gemma에서-기억-적용-점수와-쓰기-방향을-함께-사용했다)에서 조건부 쓰기와 직접 계산 학습을 확인한다.

## R6647 동일한 과거에서 두 역할의 선택을 보존했다

[검증 기록](experience-trust-followup.md#r6647-동일한-과거에서-두-역할의-선택을-보존했다)에서 관측 순서와 39개 선택을 확인한다.

## R6648 기존 정답 손실이 줄었지만 목표에는 미치지 못했다

[검증 기록](experience-trust-followup.md#r6648-기존-정답-손실이-줄었지만-목표에는-미치지-못했다)에서 같은 표본의 점검 성능과 정답 손실을 확인한다.

## R6649 새 선택과 그에 따른 결과를 독립적으로 재계산했다

[검증 기록](experience-trust-followup.md#r6649-새-선택과-그에-따른-결과를-독립적으로-재계산했다)에서 훈련 손실과 도구 출력을 확인한다.

## R6650 경로별로 기존 방식과 직접 계산의 차이를 추정했다

[검증 기록](experience-trust-followup.md#r6650-경로별로-기존-방식과-직접-계산의-차이를-추정했다)에서 같은 경로에서의 조건부 차이를 확인한다.

## R6651 두 조건을 함께 충족한 셀이 없었다

[검증 기록](experience-trust-followup.md#r6651-두-조건을-함께-충족한-셀이-없었다)에서 진입·채택 조건과 계산량을 확인한다.

## R6652 두 직접 계산에서 기본 점수가 한 번만 들어갔는지 확인했다

[검증 기록](experience-trust-followup.md#r6652-두-직접-계산에서-기본-점수가-한-번만-들어갔는지-확인했다)에서 기본 점수와 두 기억을 다시 합산한 결과를 확인한다.

## R6653 새 쓰기의 직접 계산 대비 상한을 구했다

[검증 기록](experience-trust-followup.md#r6653-새-쓰기의-직접-계산-대비-상한을-구했다)에서 새 행렬에 맞춘 판정 상한을 확인한다.

## R6654 원래 보기를 더 강하게 선호한 질문에서도 정답을 잃었다

[검증 기록](experience-trust-followup.md#r6654-원래-보기를-더-강하게-선호한-질문에서도-정답을-잃었다)에서 점수 차이와 기존 답의 보존을 확인한다.

## R6655 본문을 빼고 어떤 순서를 묻는지 분류했다

[검증 기록](experience-trust-followup.md#r6655-본문을-빼고-어떤-순서를-묻는지-분류했다)에서 기준과 실제 쓴 질문을 확인한다.

## R6656 Qwen에서 두 보기의 위치를 바꿔 지시를 읽었다

[검증 기록](experience-trust-followup.md#r6656-qwen에서-두-보기의-위치를-바꿔-지시를-읽었다)에서 모델 입력 길이와 선택 점수를 확인한다.

## R6657 Gemma에서 두 보기의 위치를 바꿔 지시를 읽었다

[검증 기록](experience-trust-followup.md#r6657-gemma에서-두-보기의-위치를-바꿔-지시를-읽었다)에서 모델 입력 길이와 선택 점수를 확인한다.

## R6658 분류 점수의 언어별 중심을 학습 문구에서 정했다

[검증 기록](experience-trust-followup.md#r6658-분류-점수의-언어별-중심을-학습-문구에서-정했다)에서 점수와 실제 기억 사용 판단을 확인한다.

## R6659 새 질문에서 문구 대조를 앞섰지만 역할별 기준에는 못 미쳤다

[검증 기록](experience-trust-followup.md#r6659-새-질문에서-문구-대조를-앞섰지만-역할별-기준에는-못-미쳤다)에서 새 문구와 기존 문구의 분리된 점수를 확인한다.

## R6660 기억을 쓸지 다시 판정하자 두 모델의 점검 손익이 갈렸다

[검증 기록](experience-trust-followup.md#r6660-기억을-쓸지-다시-판정하자-두-모델의-점검-손익이-갈렸다)에서 활성화 교체만의 이득과 손실을 확인한다.

## R6661 보기 순서와 판정 연결을 바꿔 계산해도 일치했다

[검증 기록](experience-trust-followup.md#r6661-보기-순서와-판정-연결을-바꿔-계산해도-일치했다)에서 응답 경로 재계산을 확인한다.

## R6662 Gemma의 점검과 보존 개선이 Qwen에서 함께 재현되지 않았다

[검증 기록](experience-trust-followup.md#r6662-gemma의-점검과-보존-개선이-qwen에서-함께-재현되지-않았다)에서 두 가지 비교와 채택 조건을 확인한다.

## R6663 같은 손실에서 비교할 수 있게 문구별 기여를 나눴다

[검증 기록](experience-trust-followup.md#r6663-같은-손실에서-비교할-수-있게-문구별-기여를-나눴다)에서 문턱별 전체 선택과 동일한 손실 계산을 확인한다.

## R6664 기본 답과 직접 계산을 같은 손실 한도에서 섞었다

[검증 기록](experience-trust-followup.md#r6664-기본-답과-직접-계산을-같은-손실-한도에서-섞었다)에서 동일한 원문 손실을 허용한 혼합 기준을 확인한다.

## R6665 혼합 확률의 달성값과 수학적 상한을 대조했다

[검증 기록](experience-trust-followup.md#r6665-혼합-확률의-달성값과-수학적-상한을-대조했다)에서 같은 혼합 확률과 쌍대 상한을 확인한다.

## R6666 Gemma가 기억을 잘못 켠 글 순서 문구는 한 종류였다

[검증 기록](experience-trust-followup.md#r6666-gemma가-기억을-잘못-켠-글-순서-문구는-한-종류였다)에서 문구별 사용 횟수와 손실 집중도를 확인한다.

## R6667 같은 손실에서 Gemma가 유리한 비교를 찾았다

[검증 기록](experience-trust-followup.md#r6667-같은-손실에서-gemma가-유리한-비교를-찾았다)에서 혼합만 허용한 대조의 한계를 확인한다.

## R6668 직접 계산에도 답을 바꾸는 크기를 조정하게 했다

[검증 기록](experience-trust-followup.md#r6668-직접-계산에도-답을-바꾸는-크기를-조정하게-했다)에서 잔차 배수를 바꾼 대조를 확인한다.

## R6669 직접 계산 대조를 강화하자 Gemma의 이득이 작아졌다

[검증 기록](experience-trust-followup.md#r6669-직접-계산-대조를-강화하자-gemma의-이득이-작아졌다)에서 배수와 문턱을 함께 고른 비교를 확인한다.

## R6670 정렬 순서를 묻는 한 문구를 빼자 Gemma의 우위가 사라졌다

[검증 기록](experience-trust-followup.md#r6670-정렬-순서를-묻는-한-문구를-빼자-gemma의-우위가-사라졌다)에서 문구 쌍 하나씩 제외한 비교를 확인한다.

## R6671 현재 자료에서 손실을 맞춘 이득은 한 문구에 민감했다

[검증 기록](experience-trust-followup.md#r6671-현재-자료에서-손실을-맞춘-이득은-한-문구에-민감했다)에서 진단 결과와 적용 범위를 확인한다.

## R6672 여섯 도구의 새 본문을 한영 지시와 교차했다

[실험 기록](experience-trust-followup.md#r6672-여섯-도구의-새-본문을-한영-지시와-교차했다)에서 입력과 검증 범위를 확인한다.

## R6683 점검에서 복구 확률이 올라갈 때 원문 우선순위는 덜 맞혔다

[실험 기록](experience-trust-followup.md#r6683-점검에서-복구-확률이-올라갈-때-원문-우선순위는-덜-맞혔다)에서 입력과 검증 범위를 확인한다.

## R6684 우선순위 위반을 제한한 복구 점수의 상한을 구했다

[실험 기록](experience-trust-followup.md#r6684-우선순위-위반을-제한한-복구-점수의-상한을-구했다)에서 입력과 검증 범위를 확인한다.

## R6685 두 모델의 과거 점검 결과를 지시 준수의 근거로 쓸 수 없었다

[실험 기록](experience-trust-followup.md#r6685-두-모델의-과거-점검-결과를-지시-준수의-근거로-쓸-수-없었다)에서 입력과 검증 범위를 확인한다.

## R6686 확인 횟수와 상태 수를 고정하고 16가지 초기 분포와 갱신 속도를 비교했다

[실험 기록](experience-trust-followup.md#r6686-확인-횟수와-상태-수를-고정하고-16가지-초기-분포와-갱신-속도를-비교했다)에서 입력과 검증 범위를 확인한다.

## R6687 재시작 확률은 그대로 두고 초기 분포만 바꾸는 후보를 선택했다

[실험 기록](experience-trust-followup.md#r6687-재시작-확률은-그대로-두고-초기-분포만-바꾸는-후보를-선택했다)에서 입력과 검증 범위를 확인한다.

## R6688 같은 관측을 주고 정상 유지와 손상 후 복구를 따로 만들었다

[실험 기록](experience-trust-followup.md#r6688-같은-관측을-주고-정상-유지와-손상-후-복구를-따로-만들었다)에서 입력과 검증 범위를 확인한다.

## R6689 조회 직전에 추정한 신뢰도로 직접 판독의 결정을 고정했다

[실험 기록](experience-trust-followup.md#r6689-조회-직전에-추정한-신뢰도로-직접-판독의-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6690 손상된 출처를 덜 믿기까지 걸린 요청이 평균 5회 줄었다

[실험 기록](experience-trust-followup.md#r6690-손상된-출처를-덜-믿기까지-걸린-요청이-평균-5회-줄었다)에서 입력과 검증 범위를 확인한다.

## R6691 확인 시점의 간격으로 매 요청의 신뢰도를 독립 검산했다

[실험 기록](experience-trust-followup.md#r6691-확인-시점의-간격으로-매-요청의-신뢰도를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R6692 같은 조회 비용의 신뢰도 후보가 일곱 기준을 통과했다

[실험 기록](experience-trust-followup.md#r6692-같은-조회-비용의-신뢰도-후보가-일곱-기준을-통과했다)에서 입력과 검증 범위를 확인한다.

## R6693 손상 시점과 빈도를 바꾼 경로를 따로 뽑았다

[실험 기록](experience-trust-followup.md#r6693-손상-시점과-빈도를-바꾼-경로를-따로-뽑았다)에서 입력과 검증 범위를 확인한다.

## R6694 두 신뢰도 설정에 같은 관측과 본문을 배정했다

[실험 기록](experience-trust-followup.md#r6694-두-신뢰도-설정에-같은-관측과-본문을-배정했다)에서 입력과 검증 범위를 확인한다.

## R6674 Gemma에서 새 본문과 지시를 모두 교차해 읽었다

[실험 기록](experience-trust-followup.md#r6674-gemma에서-새-본문과-지시를-모두-교차해-읽었다)에서 입력과 검증 범위를 확인한다.

## R6701 지금 확인한 비트가 다음 요청에서 갖는 가치를 계산했다

[실험 기록](experience-trust-followup.md#r6701-지금-확인한-비트가-다음-요청에서-갖는-가치를-계산했다)에서 입력과 검증 범위를 확인한다.

## R6702 개발 자료에서 재확인할 출처를 고르는 기준 두 개를 고정했다

[실험 기록](experience-trust-followup.md#r6702-개발-자료에서-재확인할-출처를-고르는-기준-두-개를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6676 Gemma의 같은 입력에 내부 쓰기와 직접 계산을 적용했다

[실험 기록](experience-trust-followup.md#r6676-gemma의-같은-입력에-내부-쓰기와-직접-계산을-적용했다)에서 입력과 검증 범위를 확인한다.

## R6703 확인 기회는 같게 하고 손상과 복구 시점을 무작위로 정했다

[실험 기록](experience-trust-followup.md#r6703-확인-기회는-같게-하고-손상과-복구-시점을-무작위로-정했다)에서 입력과 검증 범위를 확인한다.

## R6704 출처 선택과 그 다음 판단을 독립 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r6704-출처-선택과-그-다음-판단을-독립-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R6696 Gemma에 기존 신뢰도와 새 신뢰도를 각각 적용했다

[실험 기록](experience-trust-followup.md#r6696-gemma에-기존-신뢰도와-새-신뢰도를-각각-적용했다)에서 입력과 검증 범위를 확인한다.

## R6705 연속 확인을 제한하면 장기간 방치되는 출처가 줄었다

[실험 기록](experience-trust-followup.md#r6705-연속-확인을-제한하면-장기간-방치되는-출처가-줄었다)에서 입력과 검증 범위를 확인한다.

## R6706 각 방법이 확인한 360개 응답만으로 판단을 검산했다

[실험 기록](experience-trust-followup.md#r6706-각-방법이-확인한-360개-응답만으로-판단을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6707 확인할 출처를 고른 효과가 비교 기준에 따라 달랐다

[실험 기록](experience-trust-followup.md#r6707-확인할-출처를-고른-효과가-비교-기준에-따라-달랐다)에서 입력과 검증 범위를 확인한다.

## R6708 행동 가치와 연속 제한을 합친 출처 선택법을 기각했다

[실험 기록](experience-trust-followup.md#r6708-행동-가치와-연속-제한을-합친-출처-선택법을-기각했다)에서 입력과 검증 범위를 확인한다.

## R6709 같은 출처 확인으로 구분할 수 있는 원인과 없는 원인을 함께 만들었다

[실험 기록](experience-trust-followup.md#r6709-같은-출처-확인으로-구분할-수-있는-원인과-없는-원인을-함께-만들었다)에서 입력과 검증 범위를 확인한다.

## R6710 여섯 가지 판독의 선택을 정답 대조 전에 저장했다

[실험 기록](experience-trust-followup.md#r6710-여섯-가지-판독의-선택을-정답-대조-전에-저장했다)에서 입력과 검증 범위를 확인한다.

## R6711 오류율이 비슷해도 확인 결과와 관측의 관계는 달랐다

[실험 기록](experience-trust-followup.md#r6711-오류율이-비슷해도-확인-결과와-관측의-관계는-달랐다)에서 입력과 검증 범위를 확인한다.

## R6712 같은 관측으로 가능한 판단의 한계를 보상표에서 재계산했다

[실험 기록](experience-trust-followup.md#r6712-같은-관측으로-가능한-판단의-한계를-보상표에서-재계산했다)에서 입력과 검증 범위를 확인한다.

## R6713 관계를 통째로 복원할 때와 방향만 고칠 때의 손익이 반대였다

[실험 기록](experience-trust-followup.md#r6713-관계를-통째로-복원할-때와-방향만-고칠-때의-손익이-반대였다)에서 입력과 검증 범위를 확인한다.

## R6714 교환과 무관 치환만 가능한 경우에 한해 재연결 후보를 남겼다

[실험 기록](experience-trust-followup.md#r6714-교환과-무관-치환만-가능한-경우에-한해-재연결-후보를-남겼다)에서 입력과 검증 범위를 확인한다.

## R6715 방향과 강도 중 한 가지만 확인할 수 있는 경로를 따로 만들었다

[실험 기록](experience-trust-followup.md#r6715-방향과-강도-중-한-가지만-확인할-수-있는-경로를-따로-만들었다)에서 입력과 검증 범위를 확인한다.

## R6716 답이 도착하기 전에 다섯 방법의 행동을 저장했다

[실험 기록](experience-trust-followup.md#r6716-답이-도착하기-전에-다섯-방법의-행동을-저장했다)에서 입력과 검증 범위를 확인한다.

## R6717 강도 질문으로 전체 교환과 방향만 바뀐 경우를 구분했다

[실험 기록](experience-trust-followup.md#r6717-강도-질문으로-전체-교환과-방향만-바뀐-경우를-구분했다)에서 입력과 검증 범위를 확인한다.

## R6718 어떤 비트를 확인했고 다음 판단에 언제 반영했는지 검산했다

[실험 기록](experience-trust-followup.md#r6718-어떤-비트를-확인했고-다음-판단에-언제-반영했는지-검산했다)에서 입력과 검증 범위를 확인한다.

## R6719 방향 외의 질문을 허용한 효과와 정보량 계산의 효과를 나눴다

[실험 기록](experience-trust-followup.md#r6719-방향-외의-질문을-허용한-효과와-정보량-계산의-효과를-나눴다)에서 입력과 검증 범위를 확인한다.

## R6720 확인할 수 있는 질문을 늘린 효과만 남기고 정보량 계산의 우위는 기각했다

[실험 기록](experience-trust-followup.md#r6720-확인할-수-있는-질문을-늘린-효과만-남기고-정보량-계산의-우위는-기각했다)에서 입력과 검증 범위를 확인한다.

## R6721 실제 라이브러리에서 과거 프로필을 읽었다

[실험 기록](experience-trust-followup.md#r6721-실제-라이브러리에서-과거-프로필을-읽었다)에서 입력과 검증 범위를 확인한다.

## R6722 개입 세 방법에서 선택한 확인 응답과 네 판독의 예측을 보존했다

[실험 기록](experience-trust-followup.md#r6722-개입-세-방법에서-선택한-확인-응답과-네-판독의-예측을-보존했다)에서 입력과 검증 범위를 확인한다.

## R6723 잘못 옮긴 한 비트를 실행 영수증으로 바로잡았다

[실험 기록](experience-trust-followup.md#r6723-잘못-옮긴-한-비트를-실행-영수증으로-바로잡았다)에서 입력과 검증 범위를 확인한다.

## R6724 여섯 라이브러리의 실제 출력 문자열을 별도 입력으로 채점했다

[실험 기록](experience-trust-followup.md#r6724-여섯-라이브러리의-실제-출력-문자열을-별도-입력으로-채점했다)에서 입력과 검증 범위를 확인한다.

## R6725 확인 시점과 개입 및 응답을 독립적으로 재구성했다

[실험 기록](experience-trust-followup.md#r6725-확인-시점과-개입-및-응답을-독립적으로-재구성했다)에서 입력과 검증 범위를 확인한다.

## R6726 적응형 개입은 무개입보다 정확했지만 고정 균형과의 차이는 작았다

[실험 기록](experience-trust-followup.md#r6726-적응형-개입은-무개입보다-정확했지만-고정-균형과의-차이는-작았다)에서 입력과 검증 범위를 확인한다.

## R6727 입력 하나가 여러 출력을 바꿀 때 순열 가설이 실패했다

[실험 기록](experience-trust-followup.md#r6727-입력-하나가-여러-출력을-바꿀-때-순열-가설이-실패했다)에서 입력과 검증 범위를 확인한다.

## R6728 전사 오류를 바로잡아 예측을 복원해도 모든 정답이 늘지는 않았다

[실험 기록](experience-trust-followup.md#r6728-전사-오류를-바로잡아-예측을-복원해도-모든-정답이-늘지는-않았다)에서 입력과 검증 범위를 확인한다.

## R6673 Qwen에서 문구와 도구를 교차한 원본 상태를 보존했다

[실험 기록](experience-trust-followup.md#r6673-qwen에서-문구와-도구를-교차한-원본-상태를-보존했다)에서 입력과 검증 범위를 확인한다.

## R6729 입력 하나를 여러 곳에서 쓰는 연결을 새 경로에서 준비했다

[실험 기록](experience-trust-followup.md#r6729-입력-하나를-여러-곳에서-쓰는-연결을-새-경로에서-준비했다)에서 입력과 검증 범위를 확인한다.

## R6730 같은 관측에서 257개 가설의 두 초기 분포를 비교하도록 고정했다

[실험 기록](experience-trust-followup.md#r6730-같은-관측에서-257개-가설의-두-초기-분포를-비교하도록-고정했다)에서 입력과 검증 범위를 확인한다.

## R6731 고정한 연결별 예측을 138240개 실제 목표 출력에 대조했다

[실험 기록](experience-trust-followup.md#r6731-고정한-연결별-예측을-138240개-실제-목표-출력에-대조했다)에서 입력과 검증 범위를 확인한다.

## R6732 새 연결 유형과 두 판독기의 모든 선택을 검산했다

[실험 기록](experience-trust-followup.md#r6732-새-연결-유형과-두-판독기의-모든-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6733 공유를 허용하면 한 입력을 함께 쓸 때의 큰 손실을 줄였다

[실험 기록](experience-trust-followup.md#r6733-공유를-허용하면-한-입력을-함께-쓸-때의-큰-손실을-줄였다)에서 입력과 검증 범위를 확인한다.

## R6734 흔한 연결을 더 믿는 방법은 낯선 연결 두 가지에서 손실 기준을 넘었다

[실험 기록](experience-trust-followup.md#r6734-흔한-연결을-더-믿는-방법은-낯선-연결-두-가지에서-손실-기준을-넘었다)에서 입력과 검증 범위를 확인한다.

## R6675 Qwen에서 내부 쓰기와 직접 계산을 짝지어 실행했다

[실험 기록](experience-trust-followup.md#r6675-qwen에서-내부-쓰기와-직접-계산을-짝지어-실행했다)에서 입력과 검증 범위를 확인한다.

## R6677 두 모델의 활성화와 일곱 판독을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r6677-두-모델의-활성화와-일곱-판독을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R6695 Qwen에 기존 분포와 새 분포로 만든 같은 시점의 경험을 적용했다

[실험 기록](experience-trust-followup.md#r6695-qwen에-기존-분포와-새-분포로-만든-같은-시점의-경험을-적용했다)에서 입력과 검증 범위를 확인한다.

## R6697 두 모델의 신뢰도별 행동과 대조 설정을 고정했다

[실험 기록](experience-trust-followup.md#r6697-두-모델의-신뢰도별-행동과-대조-설정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6678 두 모델 모두 기억을 써서 복구 확률을 높였고 원문 정답을 잃었다

[실험 기록](experience-trust-followup.md#r6678-두-모델-모두-기억을-써서-복구-확률을-높였고-원문-정답을-잃었다)에서 입력과 검증 범위를 확인한다.

## R6679 과거 입력과 독립 채점기의 결과를 대조했다

[실험 기록](experience-trust-followup.md#r6679-과거-입력과-독립-채점기의-결과를-대조했다)에서 입력과 검증 범위를 확인한다.

## R6680 원문 손실을 맞춰도 내부 쓰기의 이득을 찾지 못했다

[실험 기록](experience-trust-followup.md#r6680-원문-손실을-맞춰도-내부-쓰기의-이득을-찾지-못했다)에서 입력과 검증 범위를 확인한다.

## R6681 같은 쓰기 방향의 직접 근사가 내부 결과에 가까웠다

[실험 기록](experience-trust-followup.md#r6681-같은-쓰기-방향의-직접-근사가-내부-결과에-가까웠다)에서 입력과 검증 범위를 확인한다.

## R6682 내부 쓰기와 질문 판정의 공통 채택을 기각했다

[실험 기록](experience-trust-followup.md#r6682-내부-쓰기와-질문-판정의-공통-채택을-기각했다)에서 입력과 검증 범위를 확인한다.

## R6698 더 빠르게 불신을 반영하는 설정을 두 모델 내부에서 비교했다

[실험 기록](experience-trust-followup.md#r6698-더-빠르게-불신을-반영하는-설정을-두-모델-내부에서-비교했다)에서 입력과 검증 범위를 확인한다.

## R6699 두 신뢰도 설정에서 내부 기억을 비운 출력을 검산했다

[실험 기록](experience-trust-followup.md#r6699-두-신뢰도-설정에서-내부-기억을-비운-출력을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6700 출처가 번갈아 손상될 때만 신뢰도 변경의 개선이 뚜렷했다

[실험 기록](experience-trust-followup.md#r6700-출처가-번갈아-손상될-때만-신뢰도-변경의-개선이-뚜렷했다)에서 입력과 검증 범위를 확인한다.

## R6735 질문 사용 여부와 본문을 따로 섞었다

[실험 기록](experience-trust-followup.md#r6735-질문-사용-여부와-본문을-따로-섞었다)에서 입력과 검증 범위를 확인한다.

## R6745 같은 질문에서 이력만 다른 경로와 교환했다

[실험 기록](experience-trust-followup.md#r6745-같은-질문에서-이력만-다른-경로와-교환했다)에서 입력과 검증 범위를 확인한다.

## R6746 원래 보상과 두 방향의 교환을 다시 계산했다

[실험 기록](experience-trust-followup.md#r6746-원래-보상과-두-방향의-교환을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R6747 자기 이력은 복구에 유용했지만 원문 답도 바뀌었다

[실험 기록](experience-trust-followup.md#r6747-자기-이력은-복구에-유용했지만-원문-답도-바뀌었다)에서 입력과 검증 범위를 확인한다.

## R6737 Gemma에서 새 한영 지시와 본문을 따로 읽었다

[실험 기록](experience-trust-followup.md#r6737-gemma에서-새-한영-지시와-본문을-따로-읽었다)에서 입력과 검증 범위를 확인한다.

## R6740 Gemma의 새 문구에서 일곱 판독을 고정했다

[실험 기록](experience-trust-followup.md#r6740-gemma의-새-문구에서-일곱-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6748 이력을 줄 수 있는 모든 다른 경로를 대입했다

[실험 기록](experience-trust-followup.md#r6748-이력을-줄-수-있는-모든-다른-경로를-대입했다)에서 입력과 검증 범위를 확인한다.

## R6749 기존 점수와 이력 교환 표를 서로 검산했다

[실험 기록](experience-trust-followup.md#r6749-기존-점수와-이력-교환-표를-서로-검산했다)에서 입력과 검증 범위를 확인한다.

## R6750 가장 불리한 짝도 복구에는 도움이 됐지만 원문 답까지 바뀌었다

[실험 기록](experience-trust-followup.md#r6750-가장-불리한-짝도-복구에는-도움이-됐지만-원문-답까지-바뀌었다)에서 입력과 검증 범위를 확인한다.

## R6754 두 번 쓰는 경로를 검사할 개발 입력을 고정했다

[실험 기록](experience-trust-followup.md#r6754-두-번-쓰는-경로를-검사할-개발-입력을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6755 Qwen에서 마지막 두 블록의 쓰기 경로를 다시 실행했다

[실험 기록](experience-trust-followup.md#r6755-qwen에서-마지막-두-블록의-쓰기-경로를-다시-실행했다)에서 입력과 검증 범위를 확인한다.

## R6756 Gemma에서 공유 키와 값을 유지하고 주의량을 바꿨다

[실험 기록](experience-trust-followup.md#r6756-gemma에서-공유-키와-값을-유지하고-주의량을-바꿨다)에서 입력과 검증 범위를 확인한다.

## R6757 두 모델에서 재생과 복원을 검산했다

[실험 기록](experience-trust-followup.md#r6757-두-모델에서-재생과-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6758 답이 달라진 경우로 이득 상한을 구했다

[실험 기록](experience-trust-followup.md#r6758-답이-달라진-경우로-이득-상한을-구했다)에서 입력과 검증 범위를 확인한다.

## R6759 주의 경로는 작동했지만 두 모델에서 그대로 확대할 기준에는 못 미쳤다

[실험 기록](experience-trust-followup.md#r6759-주의-경로는-작동했지만-두-모델에서-그대로-확대할-기준에는-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R6760 한 출력의 이력이 무효가 된 사이 다른 연결도 바뀌게 했다

[실험 기록](experience-trust-followup.md#r6760-한-출력의-이력이-무효가-된-사이-다른-연결도-바뀌게-했다)에서 입력과 검증 범위를 확인한다.

## R6761 동일한 한 비트 검사로 여섯 판독을 고정했다

[실험 기록](experience-trust-followup.md#r6761-동일한-한-비트-검사로-여섯-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6762 고정된 예측을 실제 반환 문자열과 대조했다

[실험 기록](experience-trust-followup.md#r6762-고정된-예측을-실제-반환-문자열과-대조했다)에서 입력과 검증 범위를 확인한다.

## R6763 시점과 원문을 확인하고 625가지 상태를 다시 계산했다

[실험 기록](experience-trust-followup.md#r6763-시점과-원문을-확인하고-625가지-상태를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R6764 한 출력만 복귀할 때와 두 서비스가 통째로 바뀔 때의 순위가 달랐다

[실험 기록](experience-trust-followup.md#r6764-한-출력만-복귀할-때와-두-서비스가-통째로-바뀔-때의-순위가-달랐다)에서 입력과 검증 범위를 확인한다.

## R6765 부분 갱신의 공통 채택을 기각했다

[실험 기록](experience-trust-followup.md#r6765-부분-갱신의-공통-채택을-기각했다)에서 입력과 검증 범위를 확인한다.

## R6736 Qwen에서 새 지시와 본문을 별도 입력으로 읽었다

[실험 기록](experience-trust-followup.md#r6736-qwen에서-새-지시와-본문을-별도-입력으로-읽었다)에서 입력과 검증 범위를 확인한다.

## R6738 학습용 지시 48개로 다섯 가지 기억 사용 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r6738-학습용-지시-48개로-다섯-가지-기억-사용-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6766 과거 확인에 대한 예측력으로 두 방법의 신뢰를 나눴다

[실험 기록](experience-trust-followup.md#r6766-과거-확인에-대한-예측력으로-두-방법의-신뢰를-나눴다)에서 입력과 검증 범위를 확인한다.

## R6767 새 경로와 다른 형태의 연결을 따로 뽑았다

[실험 기록](experience-trust-followup.md#r6767-새-경로와-다른-형태의-연결을-따로-뽑았다)에서 입력과 검증 범위를 확인한다.

## R6768 확인 응답 이전의 혼합비와 행동을 고정했다

[실험 기록](experience-trust-followup.md#r6768-확인-응답-이전의-혼합비와-행동을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6739 Qwen에서 새 문구의 일곱 판독을 고정했다

[실험 기록](experience-trust-followup.md#r6739-qwen에서-새-문구의-일곱-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6741 두 모델의 원문과 복구 선택을 함께 고정했다

[실험 기록](experience-trust-followup.md#r6741-두-모델의-원문과-복구-선택을-함께-고정했다)에서 입력과 검증 범위를 확인한다.

## R6742 새 지시에서 두 모델 모두 과거를 쓸지 32개 중 29개 맞혔다

[실험 기록](experience-trust-followup.md#r6742-새-지시에서-두-모델-모두-과거를-쓸지-32개-중-29개-맞혔다)에서 입력과 검증 범위를 확인한다.

## R6743 본문에서 다시 찾은 질문으로 다섯 가지 판정을 점검했다

[실험 기록](experience-trust-followup.md#r6743-본문에서-다시-찾은-질문으로-다섯-가지-판정을-점검했다)에서 입력과 검증 범위를 확인한다.

## R6744 지시문 표현을 학습해 기존 정답 손실을 줄였지만 채택 기준은 넘지 못했다

[실험 기록](experience-trust-followup.md#r6744-지시문-표현을-학습해-기존-정답-손실을-줄였지만-채택-기준은-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R6751 학습한 문구 판정에 같은 조건의 모든 다른 이력을 적용했다

[실험 기록](experience-trust-followup.md#r6751-학습한-문구-판정에-같은-조건의-모든-다른-이력을-적용했다)에서 입력과 검증 범위를 확인한다.

## R6752 모든 조합에서 자기 이력의 점수와 이력 교환 효과를 검산했다

[실험 기록](experience-trust-followup.md#r6752-모든-조합에서-자기-이력의-점수와-이력-교환-효과를-검산했다)에서 입력과 검증 범위를 확인한다.

## R6753 이력 때문에 글에 대한 답이 달라지는 비율이 두 모델에서 약 9%로 낮아졌다

[실험 기록](experience-trust-followup.md#r6753-이력-때문에-글에-대한-답이-달라지는-비율이-두-모델에서-약-9로-낮아졌다)에서 입력과 검증 범위를 확인한다.

## R6769 두 묶음의 새 라이브러리 호출을 고정한 행동과 대조했다

[실험 기록](experience-trust-followup.md#r6769-두-묶음의-새-라이브러리-호출을-고정한-행동과-대조했다)에서 입력과 검증 범위를 확인한다.

## R6770 혼합비는 현재 확인을 읽기 전에만 계산됐다

[실험 기록](experience-trust-followup.md#r6770-혼합비는-현재-확인을-읽기-전에만-계산됐다)에서 입력과 검증 범위를 확인한다.

## R6771 확인 응답으로 비중을 조절하면 고정 비중보다 두 묶음 모두 개선됐다

[실험 기록](experience-trust-followup.md#r6771-확인-응답으로-비중을-조절하면-고정-비중보다-두-묶음-모두-개선됐다)에서 입력과 검증 범위를 확인한다.

## R6772 누적 신뢰도 조절이 두 묶음의 사전 기준을 통과했다

[실험 기록](experience-trust-followup.md#r6772-누적-신뢰도-조절이-두-묶음의-사전-기준을-통과했다)에서 입력과 검증 범위를 확인한다.

## R6773 새 한영 요청과 개발용 문구 분리

[실험 기록](experience-trust-followup.md#r6773-새-한영-요청과-개발용-문구-분리)에서 입력과 검증 범위를 확인한다.

## R6783 서로 다른 네 작업을 두 묶음에 배정했다

[실험 기록](experience-trust-followup.md#r6783-서로-다른-네-작업을-두-묶음에-배정했다)에서 입력과 검증 범위를 확인한다.

## R6784 지난 작업에서 신뢰를 넘기는 네 방식의 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6784-지난-작업에서-신뢰를-넘기는-네-방식의-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6785 각 작업과 변화에 실제 반환값을 대조했다

[실험 기록](experience-trust-followup.md#r6785-각-작업과-변화에-실제-반환값을-대조했다)에서 입력과 검증 범위를 확인한다.

## R6786 정정하면 다음 작업에 남은 오류까지 사라졌다

[실험 기록](experience-trust-followup.md#r6786-정정하면-다음-작업에-남은-오류까지-사라졌다)에서 입력과 검증 범위를 확인한다.

## R6787 작업마다 원인이 교대할 때 신뢰를 모두 넘기면 손해였다

[실험 기록](experience-trust-followup.md#r6787-작업마다-원인이-교대할-때-신뢰를-모두-넘기면-손해였다)에서 입력과 검증 범위를 확인한다.

## R6774 Qwen에서 새 한영 문구와 선택지 위치를 교차했다

[실험 기록](experience-trust-followup.md#r6774-qwen에서-새-한영-문구와-선택지-위치를-교차했다)에서 입력과 검증 범위를 확인한다.

## R6775 Gemma에서도 같은 순서의 입력을 기록했다

[실험 기록](experience-trust-followup.md#r6775-gemma에서도-같은-순서의-입력을-기록했다)에서 입력과 검증 범위를 확인한다.

## R6776 개발용 지시문에서만 신뢰 임계값을 정했다

[실험 기록](experience-trust-followup.md#r6776-개발용-지시문에서만-신뢰-임계값을-정했다)에서 입력과 검증 범위를 확인한다.

## R6777 Qwen의 기존 판독과 같은 이력으로 선택을 기록했다

[실험 기록](experience-trust-followup.md#r6777-qwen의-기존-판독과-같은-이력으로-선택을-기록했다)에서 입력과 검증 범위를 확인한다.

## R6778 Gemma에서 일곱 가지 판독을 같은 근거로 비교했다

[실험 기록](experience-trust-followup.md#r6778-gemma에서-일곱-가지-판독을-같은-근거로-비교했다)에서 입력과 검증 범위를 확인한다.

## R6779 두 모델의 예측과 기억 사용 여부를 먼저 확정했다

[실험 기록](experience-trust-followup.md#r6779-두-모델의-예측과-기억-사용-여부를-먼저-확정했다)에서 입력과 검증 범위를 확인한다.

## R6780 새 요청에서 기억을 더 신중하게 켜면 기존 정답 손실은 줄었다

[실험 기록](experience-trust-followup.md#r6780-새-요청에서-기억을-더-신중하게-켜면-기존-정답-손실은-줄었다)에서 입력과 검증 범위를 확인한다.

## R6781 무작위로 섞은 입력에서 질문을 다시 찾아 모든 이력 교환을 검산했다

[실험 기록](experience-trust-followup.md#r6781-무작위로-섞은-입력에서-질문을-다시-찾아-모든-이력-교환을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6782 Qwen은 원문 보호를 통과했고 두 모델 모두 한국어 복구 요청을 놓쳤다

[실험 기록](experience-trust-followup.md#r6782-qwen은-원문-보호를-통과했고-두-모델-모두-한국어-복구-요청을-놓쳤다)에서 입력과 검증 범위를 확인한다.

## R6788 활성화만으로 가능한 복구 차이의 상한을 계산했다

[실험 기록](experience-trust-followup.md#r6788-활성화만으로-가능한-복구-차이의-상한을-계산했다)에서 입력과 검증 범위를 확인한다.

## R6789 보상을 양쪽에서 다시 계산해 상한과 최소 변경 개수를 확인했다

[실험 기록](experience-trust-followup.md#r6789-보상을-양쪽에서-다시-계산해-상한과-최소-변경-개수를-확인했다)에서 입력과 검증 범위를 확인한다.

## R6790 기억을 켜는 시점만 조절해서는 직접 계산에 대한 목표 이득에 도달할 수 없다

[실험 기록](experience-trust-followup.md#r6790-기억을-켜는-시점만-조절해서는-직접-계산에-대한-목표-이득에-도달할-수-없다)에서 입력과 검증 범위를 확인한다.

## R6791 두 출처의 개별 증분과 관계 추정을 분리해 전달했다

[실험 기록](experience-trust-followup.md#r6791-두-출처의-개별-증분과-관계-추정을-분리해-전달했다)에서 입력과 검증 범위를 확인한다.

## R6792 Qwen의 질문 초점에 따라 출처별 경험 값에 다른 비중을 줬다

[실험 기록](experience-trust-followup.md#r6792-qwen의-질문-초점에-따라-출처별-경험-값에-다른-비중을-줬다)에서 입력과 검증 범위를 확인한다.

## R6793 Gemma에서도 같은 질문별 주의 변화와 경험을 기록했다

[실험 기록](experience-trust-followup.md#r6793-gemma에서도-같은-질문별-주의-변화와-경험을-기록했다)에서 입력과 검증 범위를 확인한다.

## R6794 원래 예측과 오류 정정 후 예측이 일치했다

[실험 기록](experience-trust-followup.md#r6794-원래-예측과-오류-정정-후-예측이-일치했다)에서 입력과 검증 범위를 확인한다.

## R6795 두 채널을 함께 쓸 때 한쪽만 쓸 때보다 복구율이 높았다

[실험 기록](experience-trust-followup.md#r6795-두-채널을-함께-쓸-때-한쪽만-쓸-때보다-복구율이-높았다)에서 입력과 검증 범위를 확인한다.

## R6796 첫 쓰기로 경험을 다시 배분할 이득이 부족했다

[실험 기록](experience-trust-followup.md#r6796-첫-쓰기로-경험을-다시-배분할-이득이-부족했다)에서 입력과 검증 범위를 확인한다.

## R6797 내부 비선형 계산과 조건부 근사의 행동이 달라도 목표 이득에는 부족했다

[실험 기록](experience-trust-followup.md#r6797-내부-비선형-계산과-조건부-근사의-행동이-달라도-목표-이득에는-부족했다)에서 입력과 검증 범위를 확인한다.

## R6798 새 손상 경로와 검사 기회를 만들었다

[실험 기록](experience-trust-followup.md#r6798-새-손상-경로와-검사-기회를-만들었다)에서 입력과 검증 범위를 확인한다.

## R6799 각 모델이 360번만 확인하고 얻은 근거를 모든 방식이 공유했다

[실험 기록](experience-trust-followup.md#r6799-각-모델이-360번만-확인하고-얻은-근거를-모든-방식이-공유했다)에서 입력과 검증 범위를 확인한다.

## R6800 Qwen의 머리별 읽기 비중 평균을 맞추고 반대 기록으로 차분했다

[실험 기록](experience-trust-followup.md#r6800-qwen의-머리별-읽기-비중-평균을-맞추고-반대-기록으로-차분했다)에서 입력과 검증 범위를 확인한다.

## R6801 Gemma에서도 원래 기록과 반대 기록을 쌍으로 실행했다

[실험 기록](experience-trust-followup.md#r6801-gemma에서도-원래-기록과-반대-기록을-쌍으로-실행했다)에서 입력과 검증 범위를 확인한다.

## R6802 계산 순서와 보정한 가중평균을 다시 확인했다

[실험 기록](experience-trust-followup.md#r6802-계산-순서와-보정한-가중평균을-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R6803 직접 계산과 내부 쓰기가 모든 복구 행동에서 일치했다

[실험 기록](experience-trust-followup.md#r6803-직접-계산과-내부-쓰기가-모든-복구-행동에서-일치했다)에서 입력과 검증 범위를 확인한다.

## R6804 신뢰 비중 보정과 양방향 차분의 결합을 기각했다

[실험 기록](experience-trust-followup.md#r6804-신뢰-비중-보정과-양방향-차분의-결합을-기각했다)에서 입력과 검증 범위를 확인한다.

## R6805 현재 결정은 같아도 출처를 고르는 방식에는 개선 여지가 있다

[실험 기록](experience-trust-followup.md#r6805-현재-결정은-같아도-출처를-고르는-방식에는-개선-여지가-있다)에서 입력과 검증 범위를 확인한다.

## R6806 한 행동의 성공 여부로 과거의 출처 우선순위를 추정했다

[실험 기록](experience-trust-followup.md#r6806-한-행동의-성공-여부로-과거의-출처-우선순위를-추정했다)에서 입력과 검증 범위를 확인한다.

## R6807 새 경로 두 묶음의 공개 관측

[실험 기록](experience-trust-followup.md#r6807-새-경로-두-묶음의-공개-관측)에서 입력과 검증 범위를 확인한다.

## R6808 새 행동의 결과를 읽기 전에 일곱 방식의 선택 고정

[실험 기록](experience-trust-followup.md#r6808-새-행동의-결과를-읽기-전에-일곱-방식의-선택-고정)에서 입력과 검증 범위를 확인한다.

## R6809 일시 반전과 복귀가 신뢰도에 남긴 변화

[실험 기록](experience-trust-followup.md#r6809-일시-반전과-복귀가-신뢰도에-남긴-변화)에서 입력과 검증 범위를 확인한다.

## R6810 틀린 성공 기록이 전파된 범위와 정정 재생을 독립 검산

[실험 기록](experience-trust-followup.md#r6810-틀린-성공-기록이-전파된-범위와-정정-재생을-독립-검산)에서 입력과 검증 범위를 확인한다.

## R6811 우선순위가 바뀌면 과거 비중 조절이 유효했지만 고정 환경에서 손실

[실험 기록](experience-trust-followup.md#r6811-우선순위가-바뀌면-과거-비중-조절이-유효했지만-고정-환경에서-손실)에서 입력과 검증 범위를 확인한다.

## R6812 표현과 변경 시점을 섞고 보상만 변하는 시험을 추가했다

[실험 기록](experience-trust-followup.md#r6812-표현과-변경-시점을-섞고-보상만-변하는-시험을-추가했다)에서 입력과 검증 범위를 확인한다.

## R6813 복귀율을 추정한 방식과 열한 대조의 선택 고정

[실험 기록](experience-trust-followup.md#r6813-복귀율을-추정한-방식과-열한-대조의-선택-고정)에서 입력과 검증 범위를 확인한다.

## R6814 문구가 같고 실제 우선순위만 바뀌는 조건에서도 신뢰가 움직였다

[실험 기록](experience-trust-followup.md#r6814-문구가-같고-실제-우선순위만-바뀌는-조건에서도-신뢰가-움직였다)에서 입력과 검증 범위를 확인한다.

## R6815 열두 결합 상태를 전이행렬로 다시 계산한 검산

[실험 기록](experience-trust-followup.md#r6815-열두-결합-상태를-전이행렬로-다시-계산한-검산)에서 입력과 검증 범위를 확인한다.

## R6816 변화 빈도를 학습해도 1/256 고정 대조를 넘지 못했다

[실험 기록](experience-trust-followup.md#r6816-변화-빈도를-학습해도-1256-고정-대조를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R6817 새 문장으로 바꾼 우선순위 요청과 과거 기록 네 건

[실험 기록](experience-trust-followup.md#r6817-새-문장으로-바꾼-우선순위-요청과-과거-기록-네-건)에서 입력과 검증 범위를 확인한다.

## R6818 Qwen 마지막 층에서 과거 네 건을 현재 질문으로 읽은 선택

[실험 기록](experience-trust-followup.md#r6818-qwen-마지막-층에서-과거-네-건을-현재-질문으로-읽은-선택)에서 입력과 검증 범위를 확인한다.

## R6819 Gemma 공유 키와 값에 영향을 주지 않는 질의 기반 기억 읽기

[실험 기록](experience-trust-followup.md#r6819-gemma-공유-키와-값에-영향을-주지-않는-질의-기반-기억-읽기)에서 입력과 검증 범위를 확인한다.

## R6820 같은 언어와 도구의 새 본문에서 복구 가능성을 채점했다

[실험 기록](experience-trust-followup.md#r6820-같은-언어와-도구의-새-본문에서-복구-가능성을-채점했다)에서 입력과 검증 범위를 확인한다.

## R6821 질의 거리와 두 선택지의 점수 차이로 별도 검산

[실험 기록](experience-trust-followup.md#r6821-질의-거리와-두-선택지의-점수-차이로-별도-검산)에서 입력과 검증 범위를 확인한다.

## R6822 새 본문에서 마지막 질의로 과거를 검색하는 방식을 기각했다

[실험 기록](experience-trust-followup.md#r6822-새-본문에서-마지막-질의로-과거를-검색하는-방식을-기각했다)에서 입력과 검증 범위를 확인한다.

## R6823 과거 우선순위가 정확해도 새 요청에 맞는 기록을 찾는 단계에서 정보가 사라졌다

[실험 기록](experience-trust-followup.md#r6823-과거-우선순위가-정확해도-새-요청에-맞는-기록을-찾는-단계에서-정보가-사라졌다)에서 입력과 검증 범위를 확인한다.

## R6824 과거 다섯 도구의 결과로 여섯 번째 도구의 질의를 읽었다

[실험 기록](experience-trust-followup.md#r6824-과거-다섯-도구의-결과로-여섯-번째-도구의-질의를-읽었다)에서 입력과 검증 범위를 확인한다.

## R6825 학습한 검색 비중과 대조의 기대 복구율을 다시 계산했다

[실험 기록](experience-trust-followup.md#r6825-학습한-검색-비중과-대조의-기대-복구율을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R6826 학습 대상에서 뺀 도구가 회귀 과정에 영향을 주는지 검산했다

[실험 기록](experience-trust-followup.md#r6826-학습-대상에서-뺀-도구가-회귀-과정에-영향을-주는지-검산했다)에서 입력과 검증 범위를 확인한다.

## R6827 다른 도구에서 배운 질의 회귀로 과거를 검색하는 방식도 기각했다

[실험 기록](experience-trust-followup.md#r6827-다른-도구에서-배운-질의-회귀로-과거를-검색하는-방식도-기각했다)에서 입력과 검증 범위를 확인한다.

## R6828 새 한영 요청 48건의 역할과 선택지 순서를 교차했다

[실험 기록](experience-trust-followup.md#r6828-새-한영-요청-48건의-역할과-선택지-순서를-교차했다)에서 입력과 검증 범위를 확인한다.

## R6829 Qwen에서 먼저와 나중을 묻는 네 입력을 비교할 수 있게 저장했다

[실험 기록](experience-trust-followup.md#r6829-qwen에서-먼저와-나중을-묻는-네-입력을-비교할-수-있게-저장했다)에서 입력과 검증 범위를 확인한다.

## R6830 Gemma의 17·26·35층을 같은 입력에서 기록했다

[실험 기록](experience-trust-followup.md#r6830-gemma의-172635층을-같은-입력에서-기록했다)에서 입력과 검증 범위를 확인한다.

## R6831 과거 성공 기록만으로 학습한 우선순위와 열 가지 선택을 고정했다

[실험 기록](experience-trust-followup.md#r6831-과거-성공-기록만으로-학습한-우선순위와-열-가지-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6832 첫 질문과 두 질문의 조합이 새 요청의 우선순위를 구별한 횟수

[실험 기록](experience-trust-followup.md#r6832-첫-질문과-두-질문의-조합이-새-요청의-우선순위를-구별한-횟수)에서 입력과 검증 범위를 확인한다.

## R6833 네 입력의 차이와 과거 네 건의 비중을 독립 검산했다

[실험 기록](experience-trust-followup.md#r6833-네-입력의-차이와-과거-네-건의-비중을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R6834 중간층의 두 질문 차이는 Qwen 검색을 개선했으나 두 모델 모두 직접 판독에 미달했다

[실험 기록](experience-trust-followup.md#r6834-중간층의-두-질문-차이는-qwen-검색을-개선했으나-두-모델-모두-직접-판독에-미달했다)에서 입력과 검증 범위를 확인한다.

## R6835 과거와 현재의 정보 범위를 유지한 두 층 쓰기 준비

[실험 기록](experience-trust-followup.md#r6835-과거와-현재의-정보-범위를-유지한-두-층-쓰기-준비)에서 입력과 검증 범위를 확인한다.

## R6836 Qwen의 두 중간층에 과거 48건에서 학습한 방향을 더하고 뺐다

[실험 기록](experience-trust-followup.md#r6836-qwen의-두-중간층에-과거-48건에서-학습한-방향을-더하고-뺐다)에서 입력과 검증 범위를 확인한다.

## R6837 Gemma의 두 중간층에서도 과거 성공 기록 하나를 바꾼 뒤 되돌렸다

[실험 기록](experience-trust-followup.md#r6837-gemma의-두-중간층에서도-과거-성공-기록-하나를-바꾼-뒤-되돌렸다)에서 입력과 검증 범위를 확인한다.

## R6838 두 모델의 실제 쓰기와 같은 기울기로 직접 계산한 선택을 고정했다

[실험 기록](experience-trust-followup.md#r6838-두-모델의-실제-쓰기와-같은-기울기로-직접-계산한-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6839 고정한 선택을 기존 24쌍의 같은 조건으로 채점했다

[실험 기록](experience-trust-followup.md#r6839-고정한-선택을-기존-24쌍의-같은-조건으로-채점했다)에서 입력과 검증 범위를 확인한다.

## R6840 두 종류의 정정과 모든 선택을 별도로 검산했다

[실험 기록](experience-trust-followup.md#r6840-두-종류의-정정과-모든-선택을-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R6841 두 중간층에 학습한 방향을 쓰는 방식은 일차 근사보다 우세하지 않았다

[실험 기록](experience-trust-followup.md#r6841-두-중간층에-학습한-방향을-쓰는-방식은-일차-근사보다-우세하지-않았다)에서 입력과 검증 범위를 확인한다.

## R6842 정답을 미리 알아도 두 예측을 섞는 것만으로는 목표에 못 미쳤다

[실험 기록](experience-trust-followup.md#r6842-정답을-미리-알아도-두-예측을-섞는-것만으로는-목표에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R6843 서로 다른 두 계산으로 576개 최댓값을 대조했다

[실험 기록](experience-trust-followup.md#r6843-서로-다른-두-계산으로-576개-최댓값을-대조했다)에서 입력과 검증 범위를 확인한다.

## R6844 이전 요청 24쌍을 학습용으로 옮기고 새 한영 요청을 고정했다

[실험 기록](experience-trust-followup.md#r6844-이전-요청-24쌍을-학습용으로-옮기고-새-한영-요청을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6845 Qwen의 중간층에 이전 요청 쌍으로 학습한 방향을 썼다

[실험 기록](experience-trust-followup.md#r6845-qwen의-중간층에-이전-요청-쌍으로-학습한-방향을-썼다)에서 입력과 검증 범위를 확인한다.

## R6846 Gemma에서 같은 우선순위 학습과 일반 입력 검사를 실행했다

[실험 기록](experience-trust-followup.md#r6846-gemma에서-같은-우선순위-학습과-일반-입력-검사를-실행했다)에서 입력과 검증 범위를 확인한다.

## R6847 적중 여부를 계산하기 전에 두 모델의 여섯 우선순위 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6847-적중-여부를-계산하기-전에-두-모델의-여섯-우선순위-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6848 새 요청의 우선순위를 쌍별로 다시 배치하고 숨겨 둔 정답을 채점했다

[실험 기록](experience-trust-followup.md#r6848-새-요청의-우선순위를-쌍별로-다시-배치하고-숨겨-둔-정답을-채점했다)에서 입력과 검증 범위를 확인한다.

## R6849 독립 회귀와 별도 채점으로 두 모델의 예측을 검산했다

[실험 기록](experience-trust-followup.md#r6849-독립-회귀와-별도-채점으로-두-모델의-예측을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6850 반대 요청끼리 학습한 내부 쓰기는 Qwen에서 직접 근사와 동률이고 Gemma에서 뒤졌다

[실험 기록](experience-trust-followup.md#r6850-반대-요청끼리-학습한-내부-쓰기는-qwen에서-직접-근사와-동률이고-gemma에서-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R6851 여섯 라이브러리의 기능 두 가지를 네 입력과 두 설정에서 실행했다

[실험 기록](experience-trust-followup.md#r6851-여섯-라이브러리의-기능-두-가지를-네-입력과-두-설정에서-실행했다)에서 입력과 검증 범위를 확인한다.

## R6852 한 번의 검사 대상과 가능한 응답별 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6852-한-번의-검사-대상과-가능한-응답별-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6853 다른 요청의 관측이 섞인 검사 선택을 채점 전에 교정했다

[실험 기록](experience-trust-followup.md#r6853-다른-요청의-관측이-섞인-검사-선택을-채점-전에-교정했다)에서 입력과 검증 범위를 확인한다.

## R6854 모든 검사 선택과 두 가지 응답의 예측을 별도 방법으로 검증했다

[실험 기록](experience-trust-followup.md#r6854-모든-검사-선택과-두-가지-응답의-예측을-별도-방법으로-검증했다)에서 입력과 검증 범위를 확인한다.

## R6855 검사 한 번의 응답으로 서로 다른 입력 두 건의 반환값을 맞혀 봤다

[실험 기록](experience-trust-followup.md#r6855-검사-한-번의-응답으로-서로-다른-입력-두-건의-반환값을-맞혀-봤다)에서 입력과 검증 범위를 확인한다.

## R6856 변화가 이어지면 최근 기록이 유용하지만 첫 변화에는 과거의 연결이 방해가 됐다

[실험 기록](experience-trust-followup.md#r6856-변화가-이어지면-최근-기록이-유용하지만-첫-변화에는-과거의-연결이-방해가-됐다)에서 입력과 검증 범위를 확인한다.

## R6857 변화 발생과 반전 위치를 모를 때 검사의 정확도 상한을 구했다

[실험 기록](experience-trust-followup.md#r6857-변화-발생과-반전-위치를-모를-때-검사의-정확도-상한을-구했다)에서 입력과 검증 범위를 확인한다.

## R6858 새 이력 3072개에서 같은 검사로 세 가지 후속 판단을 고정했다

[실험 기록](experience-trust-followup.md#r6858-새-이력-3072개에서-같은-검사로-세-가지-후속-판단을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6859 채점할 때만 실제 분포를 열고 검사하지 않은 기능의 정답 확률을 합산했다

[실험 기록](experience-trust-followup.md#r6859-채점할-때만-실제-분포를-열고-검사하지-않은-기능의-정답-확률을-합산했다)에서 입력과 검증 범위를 확인한다.

## R6860 네 가지 정확도 상한을 유리수로 완전 열거했다

[실험 기록](experience-trust-followup.md#r6860-네-가지-정확도-상한을-유리수로-완전-열거했다)에서 입력과 검증 범위를 확인한다.

## R6861 첫 변화가 드물면 관계를 활용하고 반반이면 관계의 영향을 지우는 두 비교가 통과했다

[실험 기록](experience-trust-followup.md#r6861-첫-변화가-드물면-관계를-활용하고-반반이면-관계의-영향을-지우는-두-비교가-통과했다)에서 입력과 검증 범위를 확인한다.

## R6862 변화율을 알려 주지 않는 환경 512개에서 선행 도구와 평가 도구를 분리했다

[실험 기록](experience-trust-followup.md#r6862-변화율을-알려-주지-않는-환경-512개에서-선행-도구와-평가-도구를-분리했다)에서 입력과 검증 범위를 확인한다.

## R6863 응답을 받기 전에 세 가지 방식의 검사 대상을 고정했다

[실험 기록](experience-trust-followup.md#r6863-응답을-받기-전에-세-가지-방식의-검사-대상을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6864 선행 응답으로 빈도를 추정하고 응답 하나를 정정한 뒤 다시 계산했다

[실험 기록](experience-trust-followup.md#r6864-선행-응답으로-빈도를-추정하고-응답-하나를-정정한-뒤-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R6865 이전 빈도와 응답별 우도를 독립적으로 재구성했다

[실험 기록](experience-trust-followup.md#r6865-이전-빈도와-응답별-우도를-독립적으로-재구성했다)에서 입력과 검증 범위를 확인한다.

## R6866 같은 선행 결과에서 평가 도구의 변화율만 달리했다

[실험 기록](experience-trust-followup.md#r6866-같은-선행-결과에서-평가-도구의-변화율만-달리했다)에서 입력과 검증 범위를 확인한다.

## R6867 변화율을 숨겨도 두 집단이 함께 움직이면 도움이 됐고 반대로 움직이면 손실이 컸다

[실험 기록](experience-trust-followup.md#r6867-변화율을-숨겨도-두-집단이-함께-움직이면-도움이-됐고-반대로-움직이면-손실이-컸다)에서 입력과 검증 범위를 확인한다.

## R6868 평가 도구를 먼저 확인할 때 쓸 별도 사례와 검사 대상을 고정했다

[실험 기록](experience-trust-followup.md#r6868-평가-도구를-먼저-확인할-때-쓸-별도-사례와-검사-대상을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6869 학습용 2048건과 두 응답에 따른 평가용 기억을 분리했다

[실험 기록](experience-trust-followup.md#r6869-학습용-2048건과-두-응답에-따른-평가용-기억을-분리했다)에서 입력과 검증 범위를 확인한다.

## R6870 Qwen의 마지막 정규화 전에 계수 두 개로 기억을 썼다

[실험 기록](experience-trust-followup.md#r6870-qwen의-마지막-정규화-전에-계수-두-개로-기억을-썼다)에서 입력과 검증 범위를 확인한다.

## R6871 Gemma에서도 같은 신뢰 추정 입력과 내부 쓰기 학습을 실행했다

[실험 기록](experience-trust-followup.md#r6871-gemma에서도-같은-신뢰-추정-입력과-내부-쓰기-학습을-실행했다)에서 입력과 검증 범위를 확인한다.

## R6872 내부 쓰기와 직접 대조 및 정정 후 선택을 두 모델에서 고정했다

[실험 기록](experience-trust-followup.md#r6872-내부-쓰기와-직접-대조-및-정정-후-선택을-두-모델에서-고정했다)에서 입력과 검증 범위를 확인한다.

## R6873 검사하지 않은 기능의 반환 문자열을 열두 방법에서 채점했다

[실험 기록](experience-trust-followup.md#r6873-검사하지-않은-기능의-반환-문자열을-열두-방법에서-채점했다)에서 입력과 검증 범위를 확인한다.

## R6874 실제 전체 순전파와 별도 계산을 비교해 기억 쓰기와 복원을 확인했다

[실험 기록](experience-trust-followup.md#r6874-실제-전체-순전파와-별도-계산을-비교해-기억-쓰기와-복원을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6875 평가 도구 자체에서 확인하는 방법은 채택했고 두 채널 쓰기의 고유한 이득은 기각했다

[실험 기록](experience-trust-followup.md#r6875-평가-도구-자체에서-확인하는-방법은-채택했고-두-채널-쓰기의-고유한-이득은-기각했다)에서 입력과 검증 범위를 확인한다.

## R6876 고정 질문마다 세 내적과 모델 공통 여덟 값을 저장했다

[실험 기록](experience-trust-followup.md#r6876-고정-질문마다-세-내적과-모델-공통-여덟-값을-저장했다)에서 입력과 검증 범위를 확인한다.

## R6877 원래 층의 은닉 벡터를 읽지 않고 조건별 점수를 계산했다

[실험 기록](experience-trust-followup.md#r6877-원래-층의-은닉-벡터를-읽지-않고-조건별-점수를-계산했다)에서 입력과 검증 범위를 확인한다.

## R6878 전체 차원과 압축 계산에서 조건별 선택 24576개가 모두 일치했다

[실험 기록](experience-trust-followup.md#r6878-전체-차원과-압축-계산에서-조건별-선택-24576개가-모두-일치했다)에서 입력과 검증 범위를 확인한다.

## R6879 두 기능의 설명을 질문보다 앞에 놓은 한영 요청 48개를 새로 만들었다

[실험 기록](experience-trust-followup.md#r6879-두-기능의-설명을-질문보다-앞에-놓은-한영-요청-48개를-새로-만들었다)에서 입력과 검증 범위를 확인한다.

## R6880 Qwen에서 질문 전의 두 기능 위치와 공통 문구 위치를 비교했다

[실험 기록](experience-trust-followup.md#r6880-qwen에서-질문-전의-두-기능-위치와-공통-문구-위치를-비교했다)에서 입력과 검증 범위를 확인한다.

## R6881 Gemma에서 공유 경계 앞의 두 기능 위치와 공통 문구 위치를 비교했다

[실험 기록](experience-trust-followup.md#r6881-gemma에서-공유-경계-앞의-두-기능-위치와-공통-문구-위치를-비교했다)에서 입력과 검증 범위를 확인한다.

## R6882 한영 평가 요청의 우선순위 예측 여섯 가지를 고정했다

[실험 기록](experience-trust-followup.md#r6882-한영-평가-요청의-우선순위-예측-여섯-가지를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6883 기능 설명에 기억을 먼저 쓴 결과 두 모델 모두 가장 높은 대조보다 한 건 적게 맞혔다

[실험 기록](experience-trust-followup.md#r6883-기능-설명에-기억을-먼저-쓴-결과-두-모델-모두-가장-높은-대조보다-한-건-적게-맞혔다)에서 입력과 검증 범위를 확인한다.

## R6884 직접 계산에서 내부 쓰기로 바꿀 때 Qwen은 선택이 같았고 Gemma는 14건을 고치고 15건을 틀렸다

[실험 기록](experience-trust-followup.md#r6884-직접-계산에서-내부-쓰기로-바꿀-때-qwen은-선택이-같았고-gemma는-14건을-고치고-15건을-틀렸다)에서 입력과 검증 범위를 확인한다.

## R6885 같은 384개 입력의 두 지점에 세 강도로 썼고 20퍼센트 조건의 로짓을 재현했다

[실험 기록](experience-trust-followup.md#r6885-같은-384개-입력의-두-지점에-세-강도로-썼고-20퍼센트-조건의-로짓을-재현했다)에서 입력과 검증 범위를 확인한다.

## R6886 큰 쓰기는 미분에서 멀어졌고 학습 평균을 잘못 적용하면 모든 점수가 판정 기준 아래로 내려갔다

[실험 기록](experience-trust-followup.md#r6886-큰-쓰기는-미분에서-멀어졌고-학습-평균을-잘못-적용하면-모든-점수가-판정-기준-아래로-내려갔다)에서 입력과 검증 범위를 확인한다.

## R6887 선택 쏠림을 없애도 단독 요청은 최대 26건을 맞혀 60퍼센트에 못 미쳤다

[실험 기록](experience-trust-followup.md#r6887-선택-쏠림을-없애도-단독-요청은-최대-26건을-맞혀-60퍼센트에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R6888 독립 검산으로 강도와 판정 기준을 바꾼 432개 선택을 재현했다

[실험 기록](experience-trust-followup.md#r6888-독립-검산으로-강도와-판정-기준을-바꾼-432개-선택을-재현했다)에서 입력과 검증 범위를 확인한다.

## R6889 새 기간의 관계를 보기 전 가능한 응답마다 두 도구의 목표 확률을 고정했다

[실험 기록](experience-trust-followup.md#r6889-새-기간의-관계를-보기-전-가능한-응답마다-두-도구의-목표-확률을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6890 새 표본으로 판단하면 반전 손실이 줄었지만 실제 독립일 때는 손실이 남았다

[실험 기록](experience-trust-followup.md#r6890-새-표본으로-판단하면-반전-손실이-줄었지만-실제-독립일-때는-손실이-남았다)에서 입력과 검증 범위를 확인한다.

## R6891 정수 계산으로 예측 314160개를 검산하고 약한 검사 판단을 바꿀 수 있는 경계를 찾았다

[실험 기록](experience-trust-followup.md#r6891-정수-계산으로-예측-314160개를-검산하고-약한-검사-판단을-바꿀-수-있는-경계를-찾았다)에서 입력과 검증 범위를 확인한다.

## R6892 독립 손실을 1퍼센트포인트로 제한해도 관계가 있을 때 이득의 절반 이상이 남았다

[실험 기록](experience-trust-followup.md#r6892-독립-손실을-1퍼센트포인트로-제한해도-관계가-있을-때-이득의-절반-이상이-남았다)에서 입력과 검증 범위를 확인한다.

## R6893 네 가지 공동 행동과 쌍대 상한을 별도로 열거해 최적성을 검산했다

[실험 기록](experience-trust-followup.md#r6893-네-가지-공동-행동과-쌍대-상한을-별도로-열거해-최적성을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6894 실제 검사 정확도를 보지 않고 손실 한도를 줄인 세 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r6894-실제-검사-정확도를-보지-않고-손실-한도를-줄인-세-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6895 두 검사의 실제 정확도가 각각 5퍼센트포인트 달라도 1퍼센트포인트 손실 한도를 지키는 규칙을 확인했다

[실험 기록](experience-trust-followup.md#r6895-두-검사의-실제-정확도가-각각-5퍼센트포인트-달라도-1퍼센트포인트-손실-한도를-지키는-규칙을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6896 과거의 방향과 무관하게 일치가 극단적이던 기록에서 더 많은 재검증을 요구했다

[실험 기록](experience-trust-followup.md#r6896-과거의-방향과-무관하게-일치가-극단적이던-기록에서-더-많은-재검증을-요구했다)에서 입력과 검증 범위를 확인한다.

## R6897 과거 일치의 강도를 쓰면 최악 이득이 0.48507에서 0.48779퍼센트포인트로 올랐다

[실험 기록](experience-trust-followup.md#r6897-과거-일치의-강도를-쓰면-최악-이득이-048507에서-048779퍼센트포인트로-올랐다)에서 입력과 검증 범위를 확인한다.

## R6898 학습 도구와 평가 도구를 나눈 요청과 두 위치의 기억 쓰기를 고정했다

[실험 기록](experience-trust-followup.md#r6898-학습-도구와-평가-도구를-나눈-요청과-두-위치의-기억-쓰기를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6899 Qwen에서 두 위치에 실제로 쓰고 직접 판독 대조를 수집했다

[실험 기록](experience-trust-followup.md#r6899-qwen에서-두-위치에-실제로-쓰고-직접-판독-대조를-수집했다)에서 입력과 검증 범위를 확인한다.

## R6900 Gemma에서 같은 요청과 두 표시 순서를 실행했다

[실험 기록](experience-trust-followup.md#r6900-gemma에서-같은-요청과-두-표시-순서를-실행했다)에서 입력과 검증 범위를 확인한다.

## R6901 설정 네 조합의 답을 고정하고 틀린 기록을 되돌려 출력을 확인했다

[실험 기록](experience-trust-followup.md#r6901-설정-네-조합의-답을-고정하고-틀린-기록을-되돌려-출력을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6902 두 설정이 다를 때 요청에 맞는 쪽을 가려내는 성능이 부족했다

[실험 기록](experience-trust-followup.md#r6902-두-설정이-다를-때-요청에-맞는-쪽을-가려내는-성능이-부족했다)에서 입력과 검증 범위를 확인한다.

## R6903 입력 문장에서 요청 대상을 복원하고 이력의 확률을 분수로 검산했다

[실험 기록](experience-trust-followup.md#r6903-입력-문장에서-요청-대상을-복원하고-이력의-확률을-분수로-검산했다)에서 입력과 검증 범위를 확인한다.

## R6904 표시 순서를 바꾼 두 판정이 다르면 강한 검사로 돌아가는 답을 고정했다

[실험 기록](experience-trust-followup.md#r6904-표시-순서를-바꾼-두-판정이-다르면-강한-검사로-돌아가는-답을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6905 순서가 달라도 같은 답일 때만 믿으면 Gemma는 오르고 Qwen은 소폭 내렸다

[실험 기록](experience-trust-followup.md#r6905-순서가-달라도-같은-답일-때만-믿으면-gemma는-오르고-qwen은-소폭-내렸다)에서 입력과 검증 범위를 확인한다.

## R6906 두 이진 설정의 계수로 점수를 재구성하고 단일 실행의 편향을 확인했다

[실험 기록](experience-trust-followup.md#r6906-두-이진-설정의-계수로-점수를-재구성하고-단일-실행의-편향을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6907 학습 도구에서 언어별 답의 편향을 측정하고 단일 표시 판정을 고정했다

[실험 기록](experience-trust-followup.md#r6907-학습-도구에서-언어별-답의-편향을-측정하고-단일-표시-판정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6908 한 번의 판정은 언어별 편향을 빼도 강한 검사에 미치지 못했다

[실험 기록](experience-trust-followup.md#r6908-한-번의-판정은-언어별-편향을-빼도-강한-검사에-미치지-못했다)에서 입력과 검증 범위를 확인한다.

## R6909 정답을 보고 언어별 절단점을 골라도 최고 대조보다 낮았다

[실험 기록](experience-trust-followup.md#r6909-정답을-보고-언어별-절단점을-골라도-최고-대조보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R6910 새 여덟 도구와 48개 한영 요청에서 한 번의 판정을 위한 쓰기와 읽기를 고정했다

[실험 기록](experience-trust-followup.md#r6910-새-여덟-도구와-48개-한영-요청에서-한-번의-판정을-위한-쓰기와-읽기를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6911 Qwen에서 한 번의 판정과 같은 요청의 기록 정정을 실행했다

[실험 기록](experience-trust-followup.md#r6911-qwen에서-한-번의-판정과-같은-요청의-기록-정정을-실행했다)에서 입력과 검증 범위를 확인한다.

## R6912 Gemma에서 같은 도구와 세 판독기를 실행했다

[실험 기록](experience-trust-followup.md#r6912-gemma에서-같은-도구와-세-판독기를-실행했다)에서 입력과 검증 범위를 확인한다.

## R6913 양 모델의 학습한 읽기와 직접 대조를 고정하고 48건씩 정정했다

[실험 기록](experience-trust-followup.md#r6913-양-모델의-학습한-읽기와-직접-대조를-고정하고-48건씩-정정했다)에서 입력과 검증 범위를 확인한다.

## R6914 학습형 판독기로 한 번에 60퍼센트를 넘었지만 쓰기를 제거해도 성적이 비슷했다

[실험 기록](experience-trust-followup.md#r6914-학습형-판독기로-한-번에-60퍼센트를-넘었지만-쓰기를-제거해도-성적이-비슷했다)에서 입력과 검증 범위를 확인한다.

## R6915 질문 본문과 두 도구의 설명을 대조하고 기대 적중률을 재계산했다

[실험 기록](experience-trust-followup.md#r6915-질문-본문과-두-도구의-설명을-대조하고-기대-적중률을-재계산했다)에서 입력과 검증 범위를 확인한다.

## R6916 도구 판독과 문자 비교가 엇갈릴 때의 신뢰도를 학습 자료에서 추정했다

[실험 기록](experience-trust-followup.md#r6916-도구-판독과-문자-비교가-엇갈릴-때의-신뢰도를-학습-자료에서-추정했다)에서 입력과 검증 범위를 확인한다.

## R6917 질문 해석과 검사 신뢰도를 함께 쓰면 내부 판독이 올랐지만 직접 대조도 올랐다

[실험 기록](experience-trust-followup.md#r6917-질문-해석과-검사-신뢰도를-함께-쓰면-내부-판독이-올랐지만-직접-대조도-올랐다)에서 입력과 검증 범위를 확인한다.

## R6918 정답 상태를 명시적으로 합산해 질문의 불확실성을 사용한 판정을 확인했다

[실험 기록](experience-trust-followup.md#r6918-정답-상태를-명시적으로-합산해-질문의-불확실성을-사용한-판정을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6919 도구와 표현을 바꾸고 판독기와 신뢰도 수치를 그대로 가져왔다

[실험 기록](experience-trust-followup.md#r6919-도구와-표현을-바꾸고-판독기와-신뢰도-수치를-그대로-가져왔다)에서 입력과 검증 범위를 확인한다.

## R6920 Qwen에서 재학습 없이 새 요청에 답했다

[실험 기록](experience-trust-followup.md#r6920-qwen에서-재학습-없이-새-요청에-답했다)에서 입력과 검증 범위를 확인한다.

## R6921 Gemma에서 같은 새 요청에 기존 가중치를 적용했다

[실험 기록](experience-trust-followup.md#r6921-gemma에서-같은-새-요청에-기존-가중치를-적용했다)에서 입력과 검증 범위를 확인한다.

## R6922 중간 쓰기만 제거한 대조에 같은 신뢰도 수치를 적용해 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6922-중간-쓰기만-제거한-대조에-같은-신뢰도-수치를-적용해-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6923 새 요청에서 신뢰도 규칙의 이득은 재현됐고 내부 쓰기의 우위는 없었다

[실험 기록](experience-trust-followup.md#r6923-새-요청에서-신뢰도-규칙의-이득은-재현됐고-내부-쓰기의-우위는-없었다)에서 입력과 검증 범위를 확인한다.

## R6924 표현과 도구의 짝을 복원하고 기본 판독과 신뢰도 적용 결과를 검산했다

[실험 기록](experience-trust-followup.md#r6924-표현과-도구의-짝을-복원하고-기본-판독과-신뢰도-적용-결과를-검산했다)에서 입력과 검증 범위를 확인한다.

## R6925 한 기록기의 캐시만 바꾸고 56개 도구 순서에서 다른 응답을 확인했다

[실험 기록](experience-trust-followup.md#r6925-한-기록기의-캐시만-바꾸고-56개-도구-순서에서-다른-응답을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6926 개별 정확도와 두 응답의 결합분포가 같아도 실제 원인이 달랐다

[실험 기록](experience-trust-followup.md#r6926-개별-정확도와-두-응답의-결합분포가-같아도-실제-원인이-달랐다)에서 입력과 검증 범위를 확인한다.

## R6927 한 건과 여덟 건에 대해 한 번만 확인하는 결정을 고정했다

[실험 기록](experience-trust-followup.md#r6927-한-건과-여덟-건에-대해-한-번만-확인하는-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6928 한 건은 현재 검사를 다시 하고 여덟 건은 이전의 일치 원인을 확인하는 쪽이 유리했다

[실험 기록](experience-trust-followup.md#r6928-한-건은-현재-검사를-다시-하고-여덟-건은-이전의-일치-원인을-확인하는-쪽이-유리했다)에서 입력과 검증 범위를 확인한다.

## R6929 조건부 평균과 두 설정의 곱으로 개입 이후의 확률을 독립적으로 확인했다

[실험 기록](experience-trust-followup.md#r6929-조건부-평균과-두-설정의-곱으로-개입-이후의-확률을-독립적으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R6930 검사를 뒤로 미룰 수 있는 규칙과 첫 건에서만 검사하는 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r6930-검사를-뒤로-미룰-수-있는-규칙과-첫-건에서만-검사하는-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6931 가장 불리한 전환 시점에서의 손해를 줄였고 검사를 미룰 수 있을 때 추가 이득이 있었다

[실험 기록](experience-trust-followup.md#r6931-가장-불리한-전환-시점에서의-손해를-줄였고-검사를-미룰-수-있을-때-추가-이득이-있었다)에서 입력과 검증 범위를 확인한다.

## R6932 조회 이전의 정보 제약과 모든 시점의 기대 적중률 및 상한을 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r6932-조회-이전의-정보-제약과-모든-시점의-기대-적중률-및-상한을-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R6933 캐시의 변경 전후 값을 모델 내부의 세 번째 위치에 쓰도록 고정했다

[실험 기록](experience-trust-followup.md#r6933-캐시의-변경-전후-값을-모델-내부의-세-번째-위치에-쓰도록-고정했다)에서 입력과 검증 범위를 확인한다.

## R6934 Qwen에서 질문 문장의 마지막 위치에 개입 증거를 기록했다

[실험 기록](experience-trust-followup.md#r6934-qwen에서-질문-문장의-마지막-위치에-개입-증거를-기록했다)에서 입력과 검증 범위를 확인한다.

## R6935 Gemma에서 같은 개입 이력과 입력 조건을 실행했다

[실험 기록](experience-trust-followup.md#r6935-gemma에서-같은-개입-이력과-입력-조건을-실행했다)에서 입력과 검증 범위를 확인한다.

## R6936 개입 결과만 잘못 적은 경우의 선택 변화는 드물었다

[실험 기록](experience-trust-followup.md#r6936-개입-결과만-잘못-적은-경우의-선택-변화는-드물었다)에서 입력과 검증 범위를 확인한다.

## R6937 질문 끝에 쓴 개입 증거만으로는 목표 도구 설정을 충분히 구별하지 못했다

[실험 기록](experience-trust-followup.md#r6937-질문-끝에-쓴-개입-증거만으로는-목표-도구-설정을-충분히-구별하지-못했다)에서 입력과 검증 범위를 확인한다.

## R6938 이전 캐시의 실제 네 단계와 현재 상태의 잠재 부호를 열거해 검산했다

[실험 기록](experience-trust-followup.md#r6938-이전-캐시의-실제-네-단계와-현재-상태의-잠재-부호를-열거해-검산했다)에서 입력과 검증 범위를 확인한다.

## R6939 내부에 쓰는 동시에 같은 값을 명시적으로 주는 판독기를 고정했다

[실험 기록](experience-trust-followup.md#r6939-내부에-쓰는-동시에-같은-값을-명시적으로-주는-판독기를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6940 두 부호를 판독기에 직접 주자 성적이 올랐고 세 번째 쓰기의 추가 이득은 작았다

[실험 기록](experience-trust-followup.md#r6940-두-부호를-판독기에-직접-주자-성적이-올랐고-세-번째-쓰기의-추가-이득은-작았다)에서 입력과 검증 범위를 확인한다.

## R6941 내부에 함께 쓰는 세 조건의 기대 적중률을 별도로 계산했다

[실험 기록](experience-trust-followup.md#r6941-내부에-함께-쓰는-세-조건의-기대-적중률을-별도로-계산했다)에서 입력과 검증 범위를 확인한다.

## R6942 은닉 벡터에서 두 부호와 요청 대상을 따로 읽은 뒤 조합하는 판정을 고정했다

[실험 기록](experience-trust-followup.md#r6942-은닉-벡터에서-두-부호와-요청-대상을-따로-읽은-뒤-조합하는-판정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6943 같은 질문의 기록 변화는 100% 구별했지만 한 번에 읽은 부호는 자주 틀렸다

[실험 기록](experience-trust-followup.md#r6943-같은-질문의-기록-변화는-100-구별했지만-한-번에-읽은-부호는-자주-틀렸다)에서 입력과 검증 범위를 확인한다.

## R6944 부호별 판독과 16384개 조건별 적중률을 별도 계산으로 확인했다

[실험 기록](experience-trust-followup.md#r6944-부호별-판독과-16384개-조건별-적중률을-별도-계산으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R6945 같은 질문의 쓰기 제거 출력을 기준으로 하는 두 번 판독을 고정했다

[실험 기록](experience-trust-followup.md#r6945-같은-질문의-쓰기-제거-출력을-기준으로-하는-두-번-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6946 같은 질문에서 기준을 빼자 두 부호의 적중률이 모두 99%를 넘었다

[실험 기록](experience-trust-followup.md#r6946-같은-질문에서-기준을-빼자-두-부호의-적중률이-모두-99를-넘었다)에서 입력과 검증 범위를 확인한다.

## R6947 아홉 조건의 부호와 선택을 원래 세 가지 출력에서 별도 복원했다

[실험 기록](experience-trust-followup.md#r6947-아홉-조건의-부호와-선택을-원래-세-가지-출력에서-별도-복원했다)에서 입력과 검증 범위를 확인한다.

## R6948 새 한영 요청 64개와 여덟 연산의 개입 결과를 고정했다

[실험 기록](experience-trust-followup.md#r6948-새-한영-요청-64개와-여덟-연산의-개입-결과를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6949 Qwen의 12번 블록에서 쓰고 14번 블록에서 같은 요청 위치를 읽었다

[실험 기록](experience-trust-followup.md#r6949-qwen의-12번-블록에서-쓰고-14번-블록에서-같은-요청-위치를-읽었다)에서 입력과 검증 범위를 확인한다.

## R6950 Gemma의 14번 블록에서 쓰고 16번 블록에서 같은 위치를 읽었다

[실험 기록](experience-trust-followup.md#r6950-gemma의-14번-블록에서-쓰고-16번-블록에서-같은-위치를-읽었다)에서 입력과 검증 범위를 확인한다.

## R6951 두 모델에서 개입 기록을 손상한 뒤 정정하고 열세 가지 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6951-두-모델에서-개입-기록을-손상한-뒤-정정하고-열세-가지-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6952 두 블록 뒤 판독은 새 문항에서 기존 기준값 판독보다 낮았다

[실험 기록](experience-trust-followup.md#r6952-두-블록-뒤-판독은-새-문항에서-기존-기준값-판독보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R6953 새 문장의 요청 대상과 라이브러리 응답을 복원한 뒤 26624개 기대값을 검산했다

[실험 기록](experience-trust-followup.md#r6953-새-문장의-요청-대상과-라이브러리-응답을-복원한-뒤-26624개-기대값을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6954 두 번째 후보 순서에서 증거 쓰기의 방향을 반대로 한 여덟 판정을 고정했다

[실험 기록](experience-trust-followup.md#r6954-두-번째-후보-순서에서-증거-쓰기의-방향을-반대로-한-여덟-판정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6955 기록의 방향을 번갈아 쓰자 두 모델 모두 설정 예측이 개선됐다

[실험 기록](experience-trust-followup.md#r6955-기록의-방향을-번갈아-쓰자-두-모델-모두-설정-예측이-개선됐다)에서 입력과 검증 범위를 확인한다.

## R6956 후보와 쓰기 방향을 각 축에서 바꿔 실제 조합과 채점을 확인했다

[실험 기록](experience-trust-followup.md#r6956-후보와-쓰기-방향을-각-축에서-바꿔-실제-조합과-채점을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6957 과거 검사 쌍만으로 전환 확률을 추정한 판정을 고정했다

[실험 기록](experience-trust-followup.md#r6957-과거-검사-쌍만으로-전환-확률을-추정한-판정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6958 과거 재검사 이력을 이용하면 전환을 무시한 방식보다 평균 적중률이 높았다

[실험 기록](experience-trust-followup.md#r6958-과거-재검사-이력을-이용하면-전환을-무시한-방식보다-평균-적중률이-높았다)에서 입력과 검증 범위를 확인한다.

## R6959 숨은 전환 횟수의 정수 계산으로 이력별 추정값과 전환 환경별 점수를 검산했다

[실험 기록](experience-trust-followup.md#r6959-숨은-전환-횟수의-정수-계산으로-이력별-추정값과-전환-환경별-점수를-검산했다)에서 입력과 검증 범위를 확인한다.

## R6960 시간 간격이 있는 부호 쌍의 분포가 같아도 최적 선택은 반대일 수 있었다

[실험 기록](experience-trust-followup.md#r6960-시간-간격이-있는-부호-쌍의-분포가-같아도-최적-선택은-반대일-수-있었다)에서 입력과 검증 범위를 확인한다.

## R6961 오류가 독립이라는 가정에서 여섯 판독기의 모든 선택을 고정했다

[실험 기록](experience-trust-followup.md#r6961-오류가-독립이라는-가정에서-여섯-판독기의-모든-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6962 환경 구분은 나아졌지만 내부 판독의 최종 적중률은 거의 달라지지 않았다

[실험 기록](experience-trust-followup.md#r6962-환경-구분은-나아졌지만-내부-판독의-최종-적중률은-거의-달라지지-않았다)에서 입력과 검증 범위를 확인한다.

## R6963 원래 캐시 복사와 전달 오류를 직접 열거해 기대값을 검산했다

[실험 기록](experience-trust-followup.md#r6963-원래-캐시-복사와-전달-오류를-직접-열거해-기대값을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6964 서로 다른 일곱 가지 검사 배분에서 가능한 23812개 집계표와 판정 함수를 고정했다

[실험 기록](experience-trust-followup.md#r6964-서로-다른-일곱-가지-검사-배분에서-가능한-23812개-집계표와-판정-함수를-고정했다)에서 입력과 검증 범위를 확인한다.

## R6965 공통 오류를 고려하면 여덟 상황에서 여덟 건씩 검사할 때 환경 판별의 손실이 줄었다

[실험 기록](experience-trust-followup.md#r6965-공통-오류를-고려하면-여덟-상황에서-여덟-건씩-검사할-때-환경-판별의-손실이-줄었다)에서 입력과 검증 범위를 확인한다.

## R6966 묶음별 신호 확률과 모든 판정을 직접 합산해 구간별 계산을 확인했다

[실험 기록](experience-trust-followup.md#r6966-묶음별-신호-확률과-모든-판정을-직접-합산해-구간별-계산을-확인했다)에서 입력과 검증 범위를 확인한다.

## R6967 다른 경로가 같은 응답을 만들도록 한 연산 여덟 개와 새 문항을 고정했다

[실험 기록](experience-trust-followup.md#r6967-다른-경로가-같은-응답을-만들도록-한-연산-여덟-개와-새-문항을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6968 Qwen에서 새 64문항에 두 표시 순서의 증거를 반대 방향으로 기록했다

[실험 기록](experience-trust-followup.md#r6968-qwen에서-새-64문항에-두-표시-순서의-증거를-반대-방향으로-기록했다)에서 입력과 검증 범위를 확인한다.

## R6969 Gemma에서 같은 쓰기와 정정 절차를 새 문항에 실행했다

[실험 기록](experience-trust-followup.md#r6969-gemma에서-같은-쓰기와-정정-절차를-새-문항에-실행했다)에서 입력과 검증 범위를 확인한다.

## R6970 경로를 추정한 세 경우와 열세 가지 판독의 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6970-경로를-추정한-세-경우와-열세-가지-판독의-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6971 새 문항에서 알려진 대조 사례로 원인 해석을 보정하면 적중률이 올랐다

[실험 기록](experience-trust-followup.md#r6971-새-문항에서-알려진-대조-사례로-원인-해석을-보정하면-적중률이-올랐다)에서 입력과 검증 범위를 확인한다.

## R6972 반응 경로와 대조 사례의 활성 조합을 열거해 열세 가지 방식의 적중률을 검산했다

[실험 기록](experience-trust-followup.md#r6972-반응-경로와-대조-사례의-활성-조합을-열거해-열세-가지-방식의-적중률을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6973 추가 검사를 멈추는 시점과 신뢰도를 먼저 고정했다

[실험 기록](experience-trust-followup.md#r6973-추가-검사를-멈추는-시점과-신뢰도를-먼저-고정했다)에서 입력과 검증 범위를 확인한다.

## R6974 일찍 멈추면 검사가 줄지만 과거 경로가 바뀌었을 때 손해가 컸다

[실험 기록](experience-trust-followup.md#r6974-일찍-멈추면-검사가-줄지만-과거-경로가-바뀌었을-때-손해가-컸다)에서 입력과 검증 범위를 확인한다.

## R6975 독립 오류와 공통 오류를 정수 가중치로 생성해 중단 시점과 결정을 검산했다

[실험 기록](experience-trust-followup.md#r6975-독립-오류와-공통-오류를-정수-가중치로-생성해-중단-시점과-결정을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6976 두 설정의 과거 출력을 같은 순서로 보여 주는 입력을 고정했다

[실험 기록](experience-trust-followup.md#r6976-두-설정의-과거-출력을-같은-순서로-보여-주는-입력을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6977 Qwen에서 상태와 실행 내용을 함께 쓰고 어느 하나만 바꿨다

[실험 기록](experience-trust-followup.md#r6977-qwen에서-상태와-실행-내용을-함께-쓰고-어느-하나만-바꿨다)에서 입력과 검증 범위를 확인한다.

## R6978 Gemma에서 같은 다섯 가지 쓰기와 네 번의 정정을 비교했다

[실험 기록](experience-trust-followup.md#r6978-gemma에서-같은-다섯-가지-쓰기와-네-번의-정정을-비교했다)에서 입력과 검증 범위를 확인한다.

## R6979 내용을 바꿀 때와 개입 신호를 바꿀 때의 선택을 분리해 고정했다

[실험 기록](experience-trust-followup.md#r6979-내용을-바꿀-때와-개입-신호를-바꿀-때의-선택을-분리해-고정했다)에서 입력과 검증 범위를 확인한다.

## R6982 확인할 기록과 중단 시점을 모든 부분 관측에서 고정했다

[실험 기록](experience-trust-followup.md#r6982-확인할-기록과-중단-시점을-모든-부분-관측에서-고정했다)에서 입력과 검증 범위를 확인한다.

## R6980 내용 쓰기가 도구 선택을 조금 바꿨지만 두 모델에서 일관되게 개선되지 않았다

[실험 기록](experience-trust-followup.md#r6980-내용-쓰기가-도구-선택을-조금-바꿨지만-두-모델에서-일관되게-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R6981 실제 도구 예시와 후보 순서부터 도구 선택과 증거 및 설정까지 검산했다

[실험 기록](experience-trust-followup.md#r6981-실제-도구-예시와-후보-순서부터-도구-선택과-증거-및-설정까지-검산했다)에서 입력과 검증 범위를 확인한다.

## R6983 최근부터 확인하면 변경에 대응하면서 평균 검사를 줄였지만 안정된 환경에서는 손해도 있었다

[실험 기록](experience-trust-followup.md#r6983-최근부터-확인하면-변경에-대응하면서-평균-검사를-줄였지만-안정된-환경에서는-손해도-있었다)에서 입력과 검증 범위를 확인한다.

## R6984 검사 순서와 사후 평균을 분수로 풀고 실제 두 모델의 판독 19개를 검산했다

[실험 기록](experience-trust-followup.md#r6984-검사-순서와-사후-평균을-분수로-풀고-실제-두-모델의-판독-19개를-검산했다)에서 입력과 검증 범위를 확인한다.

## R6985 과거와 현재 중 어느 쌍을 확인할지와 19가지 방법의 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6985-과거와-현재-중-어느-쌍을-확인할지와-19가지-방법의-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6986 과거 전체가 틀릴 위험을 높이면 새 검사만 선택했다

[실험 기록](experience-trust-followup.md#r6986-과거-전체가-틀릴-위험을-높이면-새-검사만-선택했다)에서 입력과 검증 범위를 확인한다.

## R6987 현재와 반대인 과거가 정확한 기록과 관측상 구분되지 않는 경우를 확인했다

[실험 기록](experience-trust-followup.md#r6987-현재와-반대인-과거가-정확한-기록과-관측상-구분되지-않는-경우를-확인했다)에서 입력과 검증 범위를 확인한다.

## R6988 과거와 다른 한영 64문항 및 여덟 연산을 새 방향으로 검사하도록 고정했다

[실험 기록](experience-trust-followup.md#r6988-과거와-다른-한영-64문항-및-여덟-연산을-새-방향으로-검사하도록-고정했다)에서 입력과 검증 범위를 확인한다.

## R6989 Qwen에서 두 평면의 분리와 기록 제거를 실행했다

[실험 기록](experience-trust-followup.md#r6989-qwen에서-두-평면의-분리와-기록-제거를-실행했다)에서 입력과 검증 범위를 확인한다.

## R6990 Gemma에서 같은 방향 분리 실험과 증거 복원을 실행했다

[실험 기록](experience-trust-followup.md#r6990-gemma에서-같은-방향-분리-실험과-증거-복원을-실행했다)에서 입력과 검증 범위를 확인한다.

## R6991 마흔세 가지 신뢰도에서 도구 선택과 부호 및 설정 예측을 고정했다

[실험 기록](experience-trust-followup.md#r6991-마흔세-가지-신뢰도에서-도구-선택과-부호-및-설정-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R6992 기록 방향을 분리하면 Gemma가 오히려 더 자주 증거를 잃었다

[실험 기록](experience-trust-followup.md#r6992-기록-방향을-분리하면-gemma가-오히려-더-자주-증거를-잃었다)에서 입력과 검증 범위를 확인한다.

## R6993 질의에서 복원한 목표와 독립적으로 재구성한 네 방향으로 선택과 복원을 검산했다

[실험 기록](experience-trust-followup.md#r6993-질의에서-복원한-목표와-독립적으로-재구성한-네-방향으로-선택과-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R6994 같은 본문에서 두 요청 부호만 반대로 기록한 조건을 짝지었다

[실험 기록](experience-trust-followup.md#r6994-같은-본문에서-두-요청-부호만-반대로-기록한-조건을-짝지었다)에서 입력과 검증 범위를 확인한다.

## R6995 반대 부호를 짝지으면 일부 전달 오류가 사라지지만 새 오류도 생겼다

[실험 기록](experience-trust-followup.md#r6995-반대-부호를-짝지으면-일부-전달-오류가-사라지지만-새-오류도-생겼다)에서 입력과 검증 범위를 확인한다.

## R6996 표시별 반전 성분부터 별도로 구해서 네 번 판독의 오차를 검산했다

[실험 기록](experience-trust-followup.md#r6996-표시별-반전-성분부터-별도로-구해서-네-번-판독의-오차를-검산했다)에서 입력과 검증 범위를 확인한다.

## R6997 평가할 두 도구를 모두 제외하고 부호를 예측하는 계수를 학습했다

[실험 기록](experience-trust-followup.md#r6997-평가할-두-도구를-모두-제외하고-부호를-예측하는-계수를-학습했다)에서 입력과 검증 범위를 확인한다.

## R6998 부호 확률은 더 정확해졌지만 설정 예측의 채택 기준을 충족하지 못했다

[실험 기록](experience-trust-followup.md#r6998-부호-확률은-더-정확해졌지만-설정-예측의-채택-기준을-충족하지-못했다)에서 입력과 검증 범위를 확인한다.

## R6999 두 후보를 모두 제외한 학습과 네 부호의 평균을 별도 방식으로 검산했다

[실험 기록](experience-trust-followup.md#r6999-두-후보를-모두-제외한-학습과-네-부호의-평균을-별도-방식으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7000 과거 보정값과 새 한영 문항을 모델 실행 전에 고정했다

[실험 기록](experience-trust-followup.md#r7000-과거-보정값과-새-한영-문항을-모델-실행-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7001 Qwen에서 기존 방향으로 증거를 쓰고 정정했다

[실험 기록](experience-trust-followup.md#r7001-qwen에서-기존-방향으로-증거를-쓰고-정정했다)에서 입력과 검증 범위를 확인한다.

## R7002 Gemma에서 같은 입력과 개입 순서로 복원을 확인했다

[실험 기록](experience-trust-followup.md#r7002-gemma에서-같은-입력과-개입-순서로-복원을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7003 고정한 부호 판독과 열다섯 대조의 선택을 기록했다

[실험 기록](experience-trust-followup.md#r7003-고정한-부호-판독과-열다섯-대조의-선택을-기록했다)에서 입력과 검증 범위를 확인한다.

## R7004 다른 도구로 옮긴 보정은 통과했지만 직접 계산에는 두 모델 모두 뒤졌다

[실험 기록](experience-trust-followup.md#r7004-다른-도구로-옮긴-보정은-통과했지만-직접-계산에는-두-모델-모두-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R7005 이전 도구에서 구한 계수와 새로운 도구에서 얻은 정정 및 적중률을 별도로 검산했다

[실험 기록](experience-trust-followup.md#r7005-이전-도구에서-구한-계수와-새로운-도구에서-얻은-정정-및-적중률을-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7006 공통 반전 위험에 따른 사후 신뢰도와 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7006-공통-반전-위험에-따른-사후-신뢰도와-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7007 공통 반전 확률을 알아도 경로 신뢰도만 낮춰서는 설정 예측이 개선되지 않았다

[실험 기록](experience-trust-followup.md#r7007-공통-반전-확률을-알아도-경로-신뢰도만-낮춰서는-설정-예측이-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7008 동시 반전을 정수 빈도로 확인하고 두 검사의 중단 시점과 설정 선택을 검산했다

[실험 기록](experience-trust-followup.md#r7008-동시-반전을-정수-빈도로-확인하고-두-검사의-중단-시점과-설정-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7009 과거의 도구 선택을 학습해 경험과 질문 해석의 신뢰도를 따로 고정했다

[실험 기록](experience-trust-followup.md#r7009-과거의-도구-선택을-학습해-경험과-질문-해석의-신뢰도를-따로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7010 개발용 시험에서 역할 확률을 반영하자 두 모델의 적중률이 올랐다

[실험 기록](experience-trust-followup.md#r7010-개발용-시험에서-역할-확률을-반영하자-두-모델의-적중률이-올랐다)에서 입력과 검증 범위를 확인한다.

## R7011 학습 최적 조건과 문항별 예측 및 실제 정정을 별도로 확인했다

[실험 기록](experience-trust-followup.md#r7011-학습-최적-조건과-문항별-예측-및-실제-정정을-별도로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7012 개발용 결과를 채점하기 전에 새 입력과 두 보정 계수를 함께 고정했다

[실험 기록](experience-trust-followup.md#r7012-개발용-결과를-채점하기-전에-새-입력과-두-보정-계수를-함께-고정했다)에서 입력과 검증 범위를 확인한다.

## R7013 별도 요청에서 Qwen의 기록과 대조 조건을 실행했다

[실험 기록](experience-trust-followup.md#r7013-별도-요청에서-qwen의-기록과-대조-조건을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7014 같은 연산과 요청으로 Gemma의 기록과 정정을 실행했다

[실험 기록](experience-trust-followup.md#r7014-같은-연산과-요청으로-gemma의-기록과-정정을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7015 별도 64문항에서 변경하지 않은 보정 계수로 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7015-별도-64문항에서-변경하지-않은-보정-계수로-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7016 별도 한영 문항의 평균은 개선됐지만 한국어 문항은 두 모델 모두 하락했다

[실험 기록](experience-trust-followup.md#r7016-별도-한영-문항의-평균은-개선됐지만-한국어-문항은-두-모델-모두-하락했다)에서 입력과 검증 범위를 확인한다.

## R7017 고정한 두 계수와 시험 문항의 분리 및 개입 복원을 검산했다

[실험 기록](experience-trust-followup.md#r7017-고정한-두-계수와-시험-문항의-분리-및-개입-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7018 요청과 설명만 바꾸는 세 가지 번역 조건을 고정했다

[실험 기록](experience-trust-followup.md#r7018-요청과-설명만-바꾸는-세-가지-번역-조건을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7019 세 번역 조건의 Qwen 실행과 토큰 수를 기록했다

[실험 기록](experience-trust-followup.md#r7019-세-번역-조건의-qwen-실행과-토큰-수를-기록했다)에서 입력과 검증 범위를 확인한다.

## R7020 같은 번역 조건의 Gemma 실행과 토큰 수를 기록했다

[실험 기록](experience-trust-followup.md#r7020-같은-번역-조건의-gemma-실행과-토큰-수를-기록했다)에서 입력과 검증 범위를 확인한다.

## R7021 변경하지 않은 예측 계수로 네 언어 조합의 결정을 고정했다

[실험 기록](experience-trust-followup.md#r7021-변경하지-않은-예측-계수로-네-언어-조합의-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7022 같은 질문을 비교하자 한국어 설명의 효과가 두 백본에서 달랐다

[실험 기록](experience-trust-followup.md#r7022-같은-질문을-비교하자-한국어-설명의-효과가-두-백본에서-달랐다)에서 입력과 검증 범위를 확인한다.

## R7023 문장으로 원래 요청과 번역을 연결하고 네 조건의 실제 복원과 기대값을 재검산했다

[실험 기록](experience-trust-followup.md#r7023-문장으로-원래-요청과-번역을-연결하고-네-조건의-실제-복원과-기대값을-재검산했다)에서 입력과 검증 범위를 확인한다.

## R7024 여덟 연산의 실제 기준 신호와 두 번째 검사를 다르게 쓰는 여섯 방식을 고정했다

[실험 기록](experience-trust-followup.md#r7024-여덟-연산의-실제-기준-신호와-두-번째-검사를-다르게-쓰는-여섯-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7025 기준 검사는 공통 오류를 공유할 때 유리했고 오류가 없을 때는 비용이 들었다

[실험 기록](experience-trust-followup.md#r7025-기준-검사는-공통-오류를-공유할-때-유리했고-오류가-없을-때는-비용이-들었다)에서 입력과 검증 범위를 확인한다.

## R7026 기준 신호가 얼마나 자주 같은 오류를 공유해야 하는지 계산하고 검산했다

[실험 기록](experience-trust-followup.md#r7026-기준-신호가-얼마나-자주-같은-오류를-공유해야-하는지-계산하고-검산했다)에서 입력과 검증 범위를 확인한다.

## R7027 강제 검사의 결과와 과거 불일치 횟수별 선택을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7027-강제-검사의-결과와-과거-불일치-횟수별-선택을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7028 검사할 시점을 골라 비용을 줄였지만 최종 설정 개선 기준은 한 모델만 넘었다

[실험 기록](experience-trust-followup.md#r7028-검사할-시점을-골라-비용을-줄였지만-최종-설정-개선-기준은-한-모델만-넘었다)에서 입력과 검증 범위를 확인한다.

## R7029 두 환경의 구분 가능성과 개입 비용 및 설정 적중률을 다시 계산했다

[실험 기록](experience-trust-followup.md#r7029-두-환경의-구분-가능성과-개입-비용-및-설정-적중률을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7030 짧은 도구 설명의 끝에 기억을 넣도록 문장과 읽기 계수를 고정했다

[실험 기록](experience-trust-followup.md#r7030-짧은-도구-설명의-끝에-기억을-넣도록-문장과-읽기-계수를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7031 Qwen에서 상태 표시를 지운 뒤 설명과 요청에 기억을 기록했다

[실험 기록](experience-trust-followup.md#r7031-qwen에서-상태-표시를-지운-뒤-설명과-요청에-기억을-기록했다)에서 입력과 검증 범위를 확인한다.

## R7032 Gemma에서 같은 방식으로 설명에 기억을 쓰고 입력 길이를 측정했다

[실험 기록](experience-trust-followup.md#r7032-gemma에서-같은-방식으로-설명에-기억을-쓰고-입력-길이를-측정했다)에서 입력과 검증 범위를 확인한다.

## R7033 기억을 지운 대조와 내부 개입 뒤 복원을 확인하고 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7033-기억을-지운-대조와-내부-개입-뒤-복원을-확인하고-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7034 상태 표시를 지운 뒤 Gemma는 개선됐고 Qwen은 하락했다

[실험 기록](experience-trust-followup.md#r7034-상태-표시를-지운-뒤-gemma는-개선됐고-qwen은-하락했다)에서 입력과 검증 범위를 확인한다.

## R7035 짧은 본문의 위치별 예산과 두 백본의 선택 및 복원을 검산했다

[실험 기록](experience-trust-followup.md#r7035-짧은-본문의-위치별-예산과-두-백본의-선택-및-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7036 실행 위치가 뒤바뀌는 여덟 쌍과 새로운 한영 요청을 고정했다

[실험 기록](experience-trust-followup.md#r7036-실행-위치가-뒤바뀌는-여덟-쌍과-새로운-한영-요청을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7037 Qwen의 마지막 두 블록 전에 연결 기억으로 응답 위치를 교환했다

[실험 기록](experience-trust-followup.md#r7037-qwen의-마지막-두-블록-전에-연결-기억으로-응답-위치를-교환했다)에서 입력과 검증 범위를 확인한다.

## R7038 Gemma의 동일 본문 두 순서에서 내부 연결을 바꾸고 되돌렸다

[실험 기록](experience-trust-followup.md#r7038-gemma의-동일-본문-두-순서에서-내부-연결을-바꾸고-되돌렸다)에서 입력과 검증 범위를 확인한다.

## R7039 두 종류의 기록에 따른 실제 선택과 직접 계산 대조를 고정했다

[실험 기록](experience-trust-followup.md#r7039-두-종류의-기록에-따른-실제-선택과-직접-계산-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7040 연결 충돌을 골라 검사하는 이득과 단순한 내부 교환의 상한을 분리했다

[실험 기록](experience-trust-followup.md#r7040-연결-충돌을-골라-검사하는-이득과-단순한-내부-교환의-상한을-분리했다)에서 입력과 검증 범위를 확인한다.

## R7041 대칭적인 두 연결에서 내부 교환은 고정 방식 둘의 산술평균이었다

[실험 기록](experience-trust-followup.md#r7041-대칭적인-두-연결에서-내부-교환은-고정-방식-둘의-산술평균이었다)에서 입력과 검증 범위를 확인한다.

## R7042 당장 믿을 기록과 미래의 판단을 위해 검사할 기록을 구분했다

[실험 기록](experience-trust-followup.md#r7042-당장-믿을-기록과-미래의-판단을-위해-검사할-기록을-구분했다)에서 입력과 검증 범위를 확인한다.

## R7043 검사한 일치 사례로 변화율을 학습하면 같은 평균 예산에서 연결 오류가 줄었다

[실험 기록](experience-trust-followup.md#r7043-검사한-일치-사례로-변화율을-학습하면-같은-평균-예산에서-연결-오류가-줄었다)에서 입력과 검증 범위를 확인한다.

## R7044 검사를 건너뛴 사례가 성공으로 기록되지 않도록 상태 전이를 별도로 검산했다

[실험 기록](experience-trust-followup.md#r7044-검사를-건너뛴-사례가-성공으로-기록되지-않도록-상태-전이를-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7045 시간이 지나면 다시 의심하는 정책을 전환 시험 전에 고정했다

[실험 기록](experience-trust-followup.md#r7045-시간이-지나면-다시-의심하는-정책을-전환-시험-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7046 63개 변화 시점에서 조금씩 신뢰를 줄이면 평균 손실이 낮아졌으나 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7046-63개-변화-시점에서-조금씩-신뢰를-줄이면-평균-손실이-낮아졌으나-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7047 격자 확률 전이와 모든 전환 시점의 검사 결정을 정수 계산으로 검산했다

[실험 기록](experience-trust-followup.md#r7047-격자-확률-전이와-모든-전환-시점의-검사-결정을-정수-계산으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7048 확률 단계 수와 다음 비용을 계산하는 두 방식을 고정했다

[실험 기록](experience-trust-followup.md#r7048-확률-단계-수와-다음-비용을-계산하는-두-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7049 두 계산 방식과 여섯 격자 모두에서 채택 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7049-두-계산-방식과-여섯-격자-모두에서-채택-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7050 정수로 계산한 이웃 확률의 가중치로 보간과 실제 기억 갱신을 다시 검산했다

[실험 기록](experience-trust-followup.md#r7050-정수로-계산한-이웃-확률의-가중치로-보간과-실제-기억-갱신을-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R7051 과거에 처리한 요청과 새 요청으로 내부 기억을 만드는 절차를 고정했다

[실험 기록](experience-trust-followup.md#r7051-과거에-처리한-요청과-새-요청으로-내부-기억을-만드는-절차를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7052 Qwen에 이전 요청과 성공 기능을 기록하다

[실험 기록](experience-trust-followup.md#r7052-qwen에-이전-요청과-성공-기능을-기록하다)에서 입력과 검증 범위를 확인한다.

## R7053 Gemma에 같은 사례와 정정을 적용하다

[실험 기록](experience-trust-followup.md#r7053-gemma에-같은-사례와-정정을-적용하다)에서 입력과 검증 범위를 확인한다.

## R7054 기능 판독 아홉 가지를 채점 전에 고정하다

[실험 기록](experience-trust-followup.md#r7054-기능-판독-아홉-가지를-채점-전에-고정하다)에서 입력과 검증 범위를 확인한다.

## R7055 사례를 쓰면 두 모델 모두 좋아졌지만 직접 회귀가 앞섰다

[실험 기록](experience-trust-followup.md#r7055-사례를-쓰면-두-모델-모두-좋아졌지만-직접-회귀가-앞섰다)에서 입력과 검증 범위를 확인한다.

## R7056 사례의 거리와 최종 판정을 별도 구현으로 검산했다

[실험 기록](experience-trust-followup.md#r7056-사례의-거리와-최종-판정을-별도-구현으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7057 같은 기능을 결과 예시로 묻고 과거 자료로만 보정하다

[실험 기록](experience-trust-followup.md#r7057-같은-기능을-결과-예시로-묻고-과거-자료로만-보정하다)에서 입력과 검증 범위를 확인한다.

## R7058 Qwen에서 네 번째 쌍만 뒤집고 두 번 복원하다

[실험 기록](experience-trust-followup.md#r7058-qwen에서-네-번째-쌍만-뒤집고-두-번-복원하다)에서 입력과 검증 범위를 확인한다.

## R7059 Gemma에서 같은 일곱 단계를 실행하다

[실험 기록](experience-trust-followup.md#r7059-gemma에서-같은-일곱-단계를-실행하다)에서 입력과 검증 범위를 확인한다.

## R7060 채점 전에 보정된 선택과 오류율별 기억 사용 결정을 고정하다

[실험 기록](experience-trust-followup.md#r7060-채점-전에-보정된-선택과-오류율별-기억-사용-결정을-고정하다)에서 입력과 검증 범위를 확인한다.

## R7061 입출력 예시에서는 두 모델 모두 쓰기 이득을 잃었다

[실험 기록](experience-trust-followup.md#r7061-입출력-예시에서는-두-모델-모두-쓰기-이득을-잃었다)에서 입력과 검증 범위를 확인한다.

## R7062 두 번의 복원과 새 형식의 적중률을 검산하다

[실험 기록](experience-trust-followup.md#r7062-두-번의-복원과-새-형식의-적중률을-검산하다)에서 입력과 검증 범위를 확인한다.

## R7063 충돌 때만 예시 입력을 보내는 선택을 고정하다

[실험 기록](experience-trust-followup.md#r7063-충돌-때만-예시-입력을-보내는-선택을-고정하다)에서 입력과 검증 범위를 확인한다.

## R7064 충돌 때 요청 예시를 직접 넣으면 두 모델 모두 9%p 올랐다

[실험 기록](experience-trust-followup.md#r7064-충돌-때-요청-예시를-직접-넣으면-두-모델-모두-9p-올랐다)에서 입력과 검증 범위를 확인한다.

## R7065 실제 실행과 정수 가중치로 검사 입력의 효과를 검산하다

[실험 기록](experience-trust-followup.md#r7065-실제-실행과-정수-가중치로-검사-입력의-효과를-검산하다)에서 입력과 검증 범위를 확인한다.

## R7066 같은 입력에서 결과만 달라지는 문항을 세 묶음으로 고정했다

[실험 기록](experience-trust-followup.md#r7066-같은-입력에서-결과만-달라지는-문항을-세-묶음으로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7067 Qwen에서 입력과 결과의 상태를 따로 읽고 차이를 썼다

[실험 기록](experience-trust-followup.md#r7067-qwen에서-입력과-결과의-상태를-따로-읽고-차이를-썼다)에서 입력과 검증 범위를 확인한다.

## R7068 Gemma에서 같은 세 표현으로 상태를 비교했다

[실험 기록](experience-trust-followup.md#r7068-gemma에서-같은-세-표현으로-상태를-비교했다)에서 입력과 검증 범위를 확인한다.

## R7069 정답을 대조하기 전에 열 가지 판독을 고정했다

[실험 기록](experience-trust-followup.md#r7069-정답을-대조하기-전에-열-가지-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7070 입력과 결과의 차이를 읽을 수 있어도 쓰기 이득은 없었다

[실험 기록](experience-trust-followup.md#r7070-입력과-결과의-차이를-읽을-수-있어도-쓰기-이득은-없었다)에서 입력과 검증 범위를 확인한다.

## R7071 부호 있는 실제 쓰기와 짝지은 요청을 재구성했다

[실험 기록](experience-trust-followup.md#r7071-부호-있는-실제-쓰기와-짝지은-요청을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7072 새 입력에서 출력 방향과 과거 사례 방향을 직접 대조한다

[실험 기록](experience-trust-followup.md#r7072-새-입력에서-출력-방향과-과거-사례-방향을-직접-대조한다)에서 입력과 검증 범위를 확인한다.

## R7073 Qwen에서 출력 방향과 과거 방향을 같은 크기로 썼다

[실험 기록](experience-trust-followup.md#r7073-qwen에서-출력-방향과-과거-방향을-같은-크기로-썼다)에서 입력과 검증 범위를 확인한다.

## R7074 Gemma에서 같은 열세 조건을 비교했다

[실험 기록](experience-trust-followup.md#r7074-gemma에서-같은-열세-조건을-비교했다)에서 입력과 검증 범위를 확인한다.

## R7075 새 방향으로 쓴 판정과 직접 근사 및 합의 조건을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7075-새-방향으로-쓴-판정과-직접-근사-및-합의-조건을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7076 출력 방향으로 바꾸자 두 모델 모두 9.84%p 올랐다

[실험 기록](experience-trust-followup.md#r7076-출력-방향으로-바꾸자-두-모델-모두-984p-올랐다)에서 입력과 검증 범위를 확인한다.

## R7077 기존 방향과 출력 방향을 모두 기준으로 실제 변화를 검산했다

[실험 기록](experience-trust-followup.md#r7077-기존-방향과-출력-방향을-모두-기준으로-실제-변화를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7078 두 번 확인할 때 얻는 증거와 정정 방법을 고정했다

[실험 기록](experience-trust-followup.md#r7078-두-번-확인할-때-얻는-증거와-정정-방법을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7079 과거를 재검사하면 복원에 도움이 됐지만 중복을 제거한 새 요청 검사가 앞섰다

[실험 기록](experience-trust-followup.md#r7079-과거를-재검사하면-복원에-도움이-됐지만-중복을-제거한-새-요청-검사가-앞섰다)에서 입력과 검증 범위를 확인한다.

## R7080 예측을 복원해도 연결 변경과 기록 오류를 구별하지 못하는 경우를 확인했다

[실험 기록](experience-trust-followup.md#r7080-예측을-복원해도-연결-변경과-기록-오류를-구별하지-못하는-경우를-확인했다)에서 입력과 검증 범위를 확인한다.

## R7081 반복 입력을 제거한 한·영 요청과 결합 쓰기 고정

[실험 기록](experience-trust-followup.md#r7081-반복-입력을-제거한-한영-요청과-결합-쓰기-고정)에서 입력과 검증 범위를 확인한다.

## R7082 Qwen에서 네 표기 상태와 두 쓰기를 측정했다

[실험 기록](experience-trust-followup.md#r7082-qwen에서-네-표기-상태와-두-쓰기를-측정했다)에서 입력과 검증 범위를 확인한다.

## R7083 Gemma에서 같은 문항과 개입을 측정했다

[실험 기록](experience-trust-followup.md#r7083-gemma에서-같은-문항과-개입을-측정했다)에서 입력과 검증 범위를 확인한다.

## R7084 두 모델의 판독과 복원 검사를 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7084-두-모델의-판독과-복원-검사를-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7087 두 번의 검사를 과거와 현재에 배분하는 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7087-두-번의-검사를-과거와-현재에-배분하는-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7090 독립된 기준 정보가 있을 때와 없을 때의 정정 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7090-독립된-기준-정보가-있을-때와-없을-때의-정정-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7085 서로 다른 256개 입력에서 내부 쓰기의 효과를 다시 확인했다

[실험 기록](experience-trust-followup.md#r7085-서로-다른-256개-입력에서-내부-쓰기의-효과를-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R7086 과거 상태와 새 입력 및 모든 기대 정답률을 검산했다

[실험 기록](experience-trust-followup.md#r7086-과거-상태와-새-입력-및-모든-기대-정답률을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7088 요청 수에 따라 과거 기록 정정과 새 요청 검사의 순서가 바뀌었다

[실험 기록](experience-trust-followup.md#r7088-요청-수에-따라-과거-기록-정정과-새-요청-검사의-순서가-바뀌었다)에서 입력과 검증 범위를 확인한다.

## R7089 입력의 도착 순서와 두 호출의 기대값을 검산했다

[실험 기록](experience-trust-followup.md#r7089-입력의-도착-순서와-두-호출의-기대값을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7091 독립된 진단은 연결과 표기 복원에 도움이 됐고 실행 위치의 개선은 작았다

[실험 기록](experience-trust-followup.md#r7091-독립된-진단은-연결과-표기-복원에-도움이-됐고-실행-위치의-개선은-작았다)에서 입력과 검증 범위를 확인한다.

## R7092 두 오류가 서로 상쇄되는 경우를 별도로 증명하고 검산했다

[실험 기록](experience-trust-followup.md#r7092-두-오류가-서로-상쇄되는-경우를-별도로-증명하고-검산했다)에서 입력과 검증 범위를 확인한다.

## R7093 새 응답 두 건을 이용해 이후 판단을 바꾸는 방법을 고정했다

[실험 기록](experience-trust-followup.md#r7093-새-응답-두-건을-이용해-이후-판단을-바꾸는-방법을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7094 새 응답을 이후 요청에 적용하자 과거 정정의 우위가 한 쌍에 민감해졌다

[실험 기록](experience-trust-followup.md#r7094-새-응답을-이후-요청에-적용하자-과거-정정의-우위가-한-쌍에-민감해졌다)에서 입력과 검증 범위를 확인한다.

## R7095 앞의 두 응답만 쓰는지 확인하고 이후 선택을 검산했다

[실험 기록](experience-trust-followup.md#r7095-앞의-두-응답만-쓰는지-확인하고-이후-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7096 새 여덟 쌍의 사례와 문맥별 쓰기를 고정했다

[실험 기록](experience-trust-followup.md#r7096-새-여덟-쌍의-사례와-문맥별-쓰기를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7097 Qwen의 사례 위치 네 곳에 다른 벡터를 썼다

[실험 기록](experience-trust-followup.md#r7097-qwen의-사례-위치-네-곳에-다른-벡터를-썼다)에서 입력과 검증 범위를 확인한다.

## R7098 Gemma의 키와 값 재사용 전 블록에서 표기 변경을 확인했다

[실험 기록](experience-trust-followup.md#r7098-gemma의-키와-값-재사용-전-블록에서-표기-변경을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7099 문자와 사례별 쓰기 및 직접 계산의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7099-문자와-사례별-쓰기-및-직접-계산의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7102 과거 출처에 대한 신뢰와 눈앞의 증거를 결합하는 표를 고정했다

[실험 기록](experience-trust-followup.md#r7102-과거-출처에-대한-신뢰와-눈앞의-증거를-결합하는-표를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7100 새 여덟 쌍에서 사례별 쓰기는 직접 문자 비교에 크게 뒤졌다

[실험 기록](experience-trust-followup.md#r7100-새-여덟-쌍에서-사례별-쓰기는-직접-문자-비교에-크게-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R7101 기능 표기 위치와 여섯 상태의 판독을 검산했다

[실험 기록](experience-trust-followup.md#r7101-기능-표기-위치와-여섯-상태의-판독을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7103 보류하면 오표기 사용은 줄지만 기능 판별은 뚜렷하게 개선되지 않았다

[실험 기록](experience-trust-followup.md#r7103-보류하면-오표기-사용은-줄지만-기능-판별은-뚜렷하게-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7104 출처의 과거 품질이 달라질 때를 정수 빈도로 검산했다

[실험 기록](experience-trust-followup.md#r7104-출처의-과거-품질이-달라질-때를-정수-빈도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7105 동점일 때만 모델에 넘길 문항을 판별했다

[실험 기록](experience-trust-followup.md#r7105-동점일-때만-모델에-넘길-문항을-판별했다)에서 입력과 검증 범위를 확인한다.

## R7106 문자 투표의 동점을 내부 기억이 일관되게 해결하지 못했다

[실험 기록](experience-trust-followup.md#r7106-문자-투표의-동점을-내부-기억이-일관되게-해결하지-못했다)에서 입력과 검증 범위를 확인한다.

## R7107 표시된 문자열에서 과거 가중치와 동점 처리를 다시 계산했다

[실험 기록](experience-trust-followup.md#r7107-표시된-문자열에서-과거-가중치와-동점-처리를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7108 과거 사례와 평가 입력을 함께 교체했다

[실험 기록](experience-trust-followup.md#r7108-과거-사례와-평가-입력을-함께-교체했다)에서 입력과 검증 범위를 확인한다.

## R7109 Qwen의 중간층과 답변 위치에 과거 기록을 반영했다

[실험 기록](experience-trust-followup.md#r7109-qwen의-중간층과-답변-위치에-과거-기록을-반영했다)에서 입력과 검증 범위를 확인한다.

## R7110 Gemma의 같은 두 경로에서 별도로 실행했다

[실험 기록](experience-trust-followup.md#r7110-gemma의-같은-두-경로에서-별도로-실행했다)에서 입력과 검증 범위를 확인한다.

## R7111 두 모델의 선택과 직접 판독을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7111-두-모델의-선택과-직접-판독을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7112 새 입력에서 과거 신뢰도의 효과는 재현됐고 내부 결합은 두 모델에서 달랐다

[실험 기록](experience-trust-followup.md#r7112-새-입력에서-과거-신뢰도의-효과는-재현됐고-내부-결합은-두-모델에서-달랐다)에서 입력과 검증 범위를 확인한다.

## R7113 기억의 두 위치와 선택 15872개를 독립 검산했다

[실험 기록](experience-trust-followup.md#r7113-기억의-두-위치와-선택-15872개를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R7114 한 번의 응답으로 사용할 기록을 정했다

[실험 기록](experience-trust-followup.md#r7114-한-번의-응답으로-사용할-기록을-정했다)에서 입력과 검증 범위를 확인한다.

## R7115 기록끼리 맞아도 함께 틀릴 수 있어 과거 검사가 유리했다

[실험 기록](experience-trust-followup.md#r7115-기록끼리-맞아도-함께-틀릴-수-있어-과거-검사가-유리했다)에서 입력과 검증 범위를 확인한다.

## R7116 실제 응답과 검사 예산 및 표기 조합을 다시 확인했다

[실험 기록](experience-trust-followup.md#r7116-실제-응답과-검사-예산-및-표기-조합을-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R7117 연산 여덟 쌍과 모든 입력을 교체했다

[실험 기록](experience-trust-followup.md#r7117-연산-여덟-쌍과-모든-입력을-교체했다)에서 입력과 검증 범위를 확인한다.

## R7118 Qwen에서 보류한 뒤 남은 한쪽이 틀린 경우도 실행했다

[실험 기록](experience-trust-followup.md#r7118-qwen에서-보류한-뒤-남은-한쪽이-틀린-경우도-실행했다)에서 입력과 검증 범위를 확인한다.

## R7119 Gemma의 키와 값 재사용 전 위치와 답변 위치에 기록했다

[실험 기록](experience-trust-followup.md#r7119-gemma의-키와-값-재사용-전-위치와-답변-위치에-기록했다)에서 입력과 검증 범위를 확인한다.

## R7120 두 모델의 새 연산 예측과 후속 검사 정책의 결정을 함께 고정했다

[실험 기록](experience-trust-followup.md#r7120-두-모델의-새-연산-예측과-후속-검사-정책의-결정을-함께-고정했다)에서 입력과 검증 범위를 확인한다.

## R7121 새 연산으로 바꿔도 신뢰도 재판단은 유효했고 내부 결합은 뒤졌다

[실험 기록](experience-trust-followup.md#r7121-새-연산으로-바꿔도-신뢰도-재판단은-유효했고-내부-결합은-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R7122 보류된 표기와 정정 뒤 선택까지 독립 계산했다

[실험 기록](experience-trust-followup.md#r7122-보류된-표기와-정정-뒤-선택까지-독립-계산했다)에서 입력과 검증 범위를 확인한다.

## R7123 표기가 정확한데도 바이트 묶음의 과거 기록이 충돌했다

[실험 기록](experience-trust-followup.md#r7123-표기가-정확한데도-바이트-묶음의-과거-기록이-충돌했다)에서 입력과 검증 범위를 확인한다.

## R7124 신중한 보류는 잘못된 기록의 사용과 유효한 기록의 사용을 함께 줄였다

[실험 기록](experience-trust-followup.md#r7124-신중한-보류는-잘못된-기록의-사용과-유효한-기록의-사용을-함께-줄였다)에서 입력과 검증 범위를 확인한다.

## R7125 단일 응답 제약과 네 가설의 갱신 및 판정을 검산했다

[실험 기록](experience-trust-followup.md#r7125-단일-응답-제약과-네-가설의-갱신-및-판정을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7126 기존 연산에서 기록 일치도와 새 요청의 기능을 따로 학습했다

[실험 기록](experience-trust-followup.md#r7126-기존-연산에서-기록-일치도와-새-요청의-기능을-따로-학습했다)에서 입력과 검증 범위를 확인한다.

## R7127 같은 연산도 어떤 두 기록을 골랐는지에 따라 충돌 여부가 달라졌다

[실험 기록](experience-trust-followup.md#r7127-같은-연산도-어떤-두-기록을-골랐는지에-따라-충돌-여부가-달라졌다)에서 입력과 검증 범위를 확인한다.

## R7128 훈련 해와 학습에서 제외한 연산의 예측을 검산했다

[실험 기록](experience-trust-followup.md#r7128-훈련-해와-학습에서-제외한-연산의-예측을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7129 기존 관측에서 학습한 확률로 재검사 방법을 다시 선택했다

[실험 기록](experience-trust-followup.md#r7129-기존-관측에서-학습한-확률로-재검사-방법을-다시-선택했다)에서 입력과 검증 범위를 확인한다.

## R7130 학습한 확률은 보류 없는 교정을 개선했지만 주 정책의 검사 위치는 바꾸지 않았다

[실험 기록](experience-trust-followup.md#r7130-학습한-확률은-보류-없는-교정을-개선했지만-주-정책의-검사-위치는-바꾸지-않았다)에서 입력과 검증 범위를 확인한다.

## R7131 열한 정책에서 실제로 적용한 응답을 재구성했다

[실험 기록](experience-trust-followup.md#r7131-열한-정책에서-실제로-적용한-응답을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7132 학습한 계수를 고정하고 여덟 연산의 입력을 전부 교체했다

[실험 기록](experience-trust-followup.md#r7132-학습한-계수를-고정하고-여덟-연산의-입력을-전부-교체했다)에서 입력과 검증 범위를 확인한다.

## R7133 Qwen에 학습한 점수와 기존 점수를 각각 기록했다

[실험 기록](experience-trust-followup.md#r7133-qwen에-학습한-점수와-기존-점수를-각각-기록했다)에서 입력과 검증 범위를 확인한다.

## R7134 Gemma도 같은 입력으로 19단계의 변화를 측정했다

[실험 기록](experience-trust-followup.md#r7134-gemma도-같은-입력으로-19단계의-변화를-측정했다)에서 입력과 검증 범위를 확인한다.

## R7135 학습 점수와 기존 점수의 내부 및 외부 대조를 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7135-학습-점수와-기존-점수의-내부-및-외부-대조를-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7136 새 입력에서도 답변 위치에 더해 중간층에 쓰면 두 모델 모두 덜 맞혔다

[실험 기록](experience-trust-followup.md#r7136-새-입력에서도-답변-위치에-더해-중간층에-쓰면-두-모델-모두-덜-맞혔다)에서 입력과 검증 범위를 확인한다.

## R7137 19단계의 판독과 선택 및 두 차례의 복원을 대조했다

[실험 기록](experience-trust-followup.md#r7137-19단계의-판독과-선택-및-두-차례의-복원을-대조했다)에서 입력과 검증 범위를 확인한다.

## R7138 같은 열한 정책의 선택을 새 입력의 스물세 판독 방식에 대해 고정했다

[실험 기록](experience-trust-followup.md#r7138-같은-열한-정책의-선택을-새-입력의-스물세-판독-방식에-대해-고정했다)에서 입력과 검증 범위를 확인한다.

## R7139 검사 위치의 개선은 비율 연산을 제외하면 사라졌다

[실험 기록](experience-trust-followup.md#r7139-검사-위치의-개선은-비율-연산을-제외하면-사라졌다)에서 입력과 검증 범위를 확인한다.

## R7140 새 입력에서 재검사 응답부터 최종 결정까지 대조했다

[실험 기록](experience-trust-followup.md#r7140-새-입력에서-재검사-응답부터-최종-결정까지-대조했다)에서 입력과 검증 범위를 확인한다.

## R7141 같은 과거 기록에 후속 요청 128개를 배정했다

[실험 기록](experience-trust-followup.md#r7141-같은-과거-기록에-후속-요청-128개를-배정했다)에서 입력과 검증 범위를 확인한다.

## R7142 Qwen에서 중간층 쓰기의 크기를 제한하고 신뢰도에 따라 줄였다

[실험 기록](experience-trust-followup.md#r7142-qwen에서-중간층-쓰기의-크기를-제한하고-신뢰도에-따라-줄였다)에서 입력과 검증 범위를 확인한다.

## R7143 Gemma에서 같은 사례를 두 방식으로 읽고 교정을 두 차례 되돌렸다

[실험 기록](experience-trust-followup.md#r7143-gemma에서-같은-사례를-두-방식으로-읽고-교정을-두-차례-되돌렸다)에서 입력과 검증 범위를 확인한다.

## R7144 정상 55가지 선택과 표기 변경 이후의 사례 및 답변 판독을 고정했다

[실험 기록](experience-trust-followup.md#r7144-정상-55가지-선택과-표기-변경-이후의-사례-및-답변-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7145 새 결합은 이전 결합을 이겼지만 정상 기록에서 답변만 쓸 때와 모든 선택이 같았다

[실험 기록](experience-trust-followup.md#r7145-새-결합은-이전-결합을-이겼지만-정상-기록에서-답변만-쓸-때와-모든-선택이-같았다)에서 입력과 검증 범위를 확인한다.

## R7146 사례 쓰기의 크기와 방향 및 40단계 판정을 검산했다

[실험 기록](experience-trust-followup.md#r7146-사례-쓰기의-크기와-방향-및-40단계-판정을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7147 첫 시점의 검사 결과를 후속 요청에 남기는 범위를 고정했다

[실험 기록](experience-trust-followup.md#r7147-첫-시점의-검사-결과를-후속-요청에-남기는-범위를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7148 검사 순간 얻은 이득과 이후에도 남은 이득을 나눴다

[실험 기록](experience-trust-followup.md#r7148-검사-순간-얻은-이득과-이후에도-남은-이득을-나눴다)에서 입력과 검증 범위를 확인한다.

## R7149 기억의 상태 전이와 한 번의 검사에서 얻은 기여를 독립적으로 확인했다

[실험 기록](experience-trust-followup.md#r7149-기억의-상태-전이와-한-번의-검사에서-얻은-기여를-독립적으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7150 첫 응답만 보고 두 번째 검사 대상을 고정했다

[실험 기록](experience-trust-followup.md#r7150-첫-응답만-보고-두-번째-검사-대상을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7151 두 번째 검사는 오류가 입력 사이에 공유되면 오히려 해로웠다

[실험 기록](experience-trust-followup.md#r7151-두-번째-검사는-오류가-입력-사이에-공유되면-오히려-해로웠다)에서 입력과 검증 범위를 확인한다.

## R7152 두 응답의 결합 확률과 두 번째 검사 선택을 검산했다

[실험 기록](experience-trust-followup.md#r7152-두-응답의-결합-확률과-두-번째-검사-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7153 연산 설명과 실제 기능, 과거와 새 입력을 전부 교체했다

[실험 기록](experience-trust-followup.md#r7153-연산-설명과-실제-기능-과거와-새-입력을-전부-교체했다)에서 입력과 검증 범위를 확인한다.

## R7154 Qwen에서 새 과거와 요청에 같은 쓰기를 적용했다

[실험 기록](experience-trust-followup.md#r7154-qwen에서-새-과거와-요청에-같은-쓰기를-적용했다)에서 입력과 검증 범위를 확인한다.

## R7155 Gemma에서도 같은 40단계를 실행했다

[실험 기록](experience-trust-followup.md#r7155-gemma에서도-같은-40단계를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7156 두 모델의 55가지 선택 규칙과 상태별 출력을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7156-두-모델의-55가지-선택-규칙과-상태별-출력을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7157 연산을 교체해도 중간층 추가는 답변만 쓸 때와 모든 선택이 같았다

[실험 기록](experience-trust-followup.md#r7157-연산을-교체해도-중간층-추가는-답변만-쓸-때와-모든-선택이-같았다)에서 입력과 검증 범위를 확인한다.

## R7158 실제 쓰기와 표기 복원을 따로 검산했다

[실험 기록](experience-trust-followup.md#r7158-실제-쓰기와-표기-복원을-따로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7159 검사 두 번의 일치 여부가 서로 다른 횟수로 공통 오류를 추정했다

[실험 기록](experience-trust-followup.md#r7159-검사-두-번의-일치-여부가-서로-다른-횟수로-공통-오류를-추정했다)에서 입력과 검증 범위를 확인한다.

## R7160 검증된 기준은 공통 오류 추정의 평균제곱오차를 줄였다

[실험 기록](experience-trust-followup.md#r7160-검증된-기준은-공통-오류-추정의-평균제곱오차를-줄였다)에서 입력과 검증 범위를 확인한다.

## R7161 검사 일치 신호만으로 오류 원인을 구분할 수 없는 경우를 증명했다

[실험 기록](experience-trust-followup.md#r7161-검사-일치-신호만으로-오류-원인을-구분할-수-없는-경우를-증명했다)에서 입력과 검증 범위를 확인한다.

## R7162 검증된 기준이 있을 때와 없을 때의 기억 수정 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7162-검증된-기준이-있을-때와-없을-때의-기억-수정-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7163 공통 오류를 추정하면 기억은 나아졌지만 두 모델의 후속 성과는 엇갈렸다

[실험 기록](experience-trust-followup.md#r7163-공통-오류를-추정하면-기억은-나아졌지만-두-모델의-후속-성과는-엇갈렸다)에서 입력과 검증 범위를 확인한다.

## R7164 검사 결과와 수정된 기록이 후속 출력으로 이어지는 경로를 검산했다

[실험 기록](experience-trust-followup.md#r7164-검사-결과와-수정된-기록이-후속-출력으로-이어지는-경로를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7165 두 표기를 확정하는 방식과 확률로 섞는 방식을 같은 점수에서 비교했다

[실험 기록](experience-trust-followup.md#r7165-두-표기를-확정하는-방식과-확률로-섞는-방식을-같은-점수에서-비교했다)에서 입력과 검증 범위를 확인한다.

## R7166 두 표기가 함께 틀릴 가능성을 반영해도 답은 거의 바뀌지 않았다

[실험 기록](experience-trust-followup.md#r7166-두-표기가-함께-틀릴-가능성을-반영해도-답은-거의-바뀌지-않았다)에서 입력과 검증 범위를 확인한다.

## R7167 결합 확률이 답을 바꾸려면 두 수정의 상호작용이 필요하다

[실험 기록](experience-trust-followup.md#r7167-결합-확률이-답을-바꾸려면-두-수정의-상호작용이-필요하다)에서 입력과 검증 범위를 확인한다.

## R7168 새 연산과 현재 요청의 중간 상태를 사용하는 어댑터를 고정했다

[실험 기록](experience-trust-followup.md#r7168-새-연산과-현재-요청의-중간-상태를-사용하는-어댑터를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7169 Qwen의 두 과거 입력이 같은 후보를 지지한 표시가 145개였다

[실험 기록](experience-trust-followup.md#r7169-qwen의-두-과거-입력이-같은-후보를-지지한-표시가-145개였다)에서 입력과 검증 범위를 확인한다.

## R7170 Gemma의 중간층에서 78개 표시에 사례 신호가 남았다

[실험 기록](experience-trust-followup.md#r7170-gemma의-중간층에서-78개-표시에-사례-신호가-남았다)에서 입력과 검증 범위를 확인한다.

## R7171 모델당 50가지 선택과 오류 조건별 25가지 선택을 먼저 저장했다

[실험 기록](experience-trust-followup.md#r7171-모델당-50가지-선택과-오류-조건별-25가지-선택을-먼저-저장했다)에서 입력과 검증 범위를 확인한다.

## R7172 현재 요청에서 중간층을 바꿔도 관계만 쓸 때와 같은 답을 골랐다

[실험 기록](experience-trust-followup.md#r7172-현재-요청에서-중간층을-바꿔도-관계만-쓸-때와-같은-답을-골랐다)에서 입력과 검증 범위를 확인한다.

## R7173 중간 상태와 사례 신호부터 답변 선택까지 다시 계산했다

[실험 기록](experience-trust-followup.md#r7173-중간-상태와-사례-신호부터-답변-선택까지-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7174 검사 대상과 오류 추정 규칙을 유지하고 새 연산에서 기억을 고쳤다

[실험 기록](experience-trust-followup.md#r7174-검사-대상과-오류-추정-규칙을-유지하고-새-연산에서-기억을-고쳤다)에서 입력과 검증 범위를 확인한다.

## R7175 공통 오류를 추정한 뒤 두 모델 모두 조금 더 맞혔으나 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7175-공통-오류를-추정한-뒤-두-모델-모두-조금-더-맞혔으나-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7176 교정된 표기로 계산한 실제 선택과 이론 빈도를 비교했다

[실험 기록](experience-trust-followup.md#r7176-교정된-표기로-계산한-실제-선택과-이론-빈도를-비교했다)에서 입력과 검증 범위를 확인한다.

## R7177 네 채널이 동의하는 정도에 따라 기존 규칙과 학습 점수 중 하나를 선택했다

[실험 기록](experience-trust-followup.md#r7177-네-채널이-동의하는-정도에-따라-기존-규칙과-학습-점수-중-하나를-선택했다)에서 입력과 검증 범위를 확인한다.

## R7178 학습 점수의 손실은 다수결에만 집중되지 않았다

[실험 기록](experience-trust-followup.md#r7178-학습-점수의-손실은-다수결에만-집중되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7179 다섯 항의 기여와 32개 조합의 결정을 독립적으로 확인했다

[실험 기록](experience-trust-followup.md#r7179-다섯-항의-기여와-32개-조합의-결정을-독립적으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7180 중간층 쓰기를 실행 전에 고르는 아홉 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7180-중간층-쓰기를-실행-전에-고르는-아홉-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7181 이번 중간층을 켤지 미리 완벽히 알아도 정답 수는 늘지 않았다

[실험 기록](experience-trust-followup.md#r7181-이번-중간층을-켤지-미리-완벽히-알아도-정답-수는-늘지-않았다)에서 입력과 검증 범위를 확인한다.

## R7182 사례 신호가 없는 요청과 조건별 상한을 검산했다

[실험 기록](experience-trust-followup.md#r7182-사례-신호가-없는-요청과-조건별-상한을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7183 오류가 섞여도 직접 대조가 중간층 사례 신호를 읽게 했다

[실험 기록](experience-trust-followup.md#r7183-오류가-섞여도-직접-대조가-중간층-사례-신호를-읽게-했다)에서 입력과 검증 범위를 확인한다.

## R7184 대조를 41개로 늘리자 Gemma의 차이는 남았지만 도구에 따라 뒤집혔다

[실험 기록](experience-trust-followup.md#r7184-대조를-41개로-늘리자-gemma의-차이는-남았지만-도구에-따라-뒤집혔다)에서 입력과 검증 범위를 확인한다.

## R7185 동일한 중간 상태와 확장한 대조의 선택을 독립 검증했다

[실험 기록](experience-trust-followup.md#r7185-동일한-중간-상태와-확장한-대조의-선택을-독립-검증했다)에서 입력과 검증 범위를 확인한다.

## R7186 답변 직전 결합을 시험할 새 연산 여덟 쌍과 44단계를 고정했다

[실험 기록](experience-trust-followup.md#r7186-답변-직전-결합을-시험할-새-연산-여덟-쌍과-44단계를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7187 Qwen에서 같은 과거를 두고 사례 신호의 방향과 결합을 바꿨다

[실험 기록](experience-trust-followup.md#r7187-qwen에서-같은-과거를-두고-사례-신호의-방향과-결합을-바꿨다)에서 입력과 검증 범위를 확인한다.

## R7188 Gemma에서 두 관계 점수의 결합과 국소 복원을 같은 순서로 측정했다

[실험 기록](experience-trust-followup.md#r7188-gemma에서-두-관계-점수의-결합과-국소-복원을-같은-순서로-측정했다)에서 입력과 검증 범위를 확인한다.

## R7189 새 도구의 두 내부 후보와 대조의 선택을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r7189-새-도구의-두-내부-후보와-대조의-선택을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7192 기록에 오류가 있을 때의 일곱 검사 규칙과 교정 뒤 판정을 고정했다

[실험 기록](experience-trust-followup.md#r7192-기록에-오류가-있을-때의-일곱-검사-규칙과-교정-뒤-판정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7195 다음 검사를 할 가치가 있는지 결정하는 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7195-다음-검사를-할-가치가-있는지-결정하는-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7198 반복률 가정에 민감한 정정을 보류하는 두 문턱을 고정했다

[실험 기록](experience-trust-followup.md#r7198-반복률-가정에-민감한-정정을-보류하는-두-문턱을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7190 새 결합은 관계만 쓸 때보다 양쪽에서 좋아졌지만 직접 계산 최고를 꾸준히 넘지 못했다

[실험 기록](experience-trust-followup.md#r7190-새-결합은-관계만-쓸-때보다-양쪽에서-좋아졌지만-직접-계산-최고를-꾸준히-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7191 44단계의 내부 쓰기와 네 표기 상태의 판정을 재구성했다

[실험 기록](experience-trust-followup.md#r7191-44단계의-내부-쓰기와-네-표기-상태의-판정을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7193 오류가 있는 기록을 고친 뒤에도 새 결합의 직접 계산 대비 우위는 모델에 따라 달랐다

[실험 기록](experience-trust-followup.md#r7193-오류가-있는-기록을-고친-뒤에도-새-결합의-직접-계산-대비-우위는-모델에-따라-달랐다)에서 입력과 검증 범위를 확인한다.

## R7194 응답 일치 부호부터 교정 후 선택의 기대값까지 검산했다

[실험 기록](experience-trust-followup.md#r7194-응답-일치-부호부터-교정-후-선택의-기대값까지-검산했다)에서 입력과 검증 범위를 확인한다.

## R7196 선택 검사는 대상 검사 수를 절반으로 줄이고 같은 예산의 고정 배분을 이겼다

[실험 기록](experience-trust-followup.md#r7196-선택-검사는-대상-검사-수를-절반으로-줄이고-같은-예산의-고정-배분을-이겼다)에서 입력과 검증 범위를 확인한다.

## R7197 아직 관측하지 않은 응답이 검사 여부에 영향을 주지 않는지 검증했다

[실험 기록](experience-trust-followup.md#r7197-아직-관측하지-않은-응답이-검사-여부에-영향을-주지-않는지-검증했다)에서 입력과 검증 범위를 확인한다.

## R7199 정정을 보류하면 맞던 기록을 더 잘 지켰지만 남겨 둔 오류도 늘었다

[실험 기록](experience-trust-followup.md#r7199-정정을-보류하면-맞던-기록을-더-잘-지켰지만-남겨-둔-오류도-늘었다)에서 입력과 검증 범위를 확인한다.

## R7200 두 검사 결과를 신뢰할 수 있는 범위를 식과 직접 열거로 확인했다

[실험 기록](experience-trust-followup.md#r7200-두-검사-결과를-신뢰할-수-있는-범위를-식과-직접-열거로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7201 새로운 연산으로 과거 입력 32개와 한·영 요청 128개를 고정했다

[실험 기록](experience-trust-followup.md#r7201-새로운-연산으로-과거-입력-32개와-한영-요청-128개를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7202 Qwen에서 이전 44개 개입을 다른 도구에 적용했다

[실험 기록](experience-trust-followup.md#r7202-qwen에서-이전-44개-개입을-다른-도구에-적용했다)에서 입력과 검증 범위를 확인한다.

## R7203 Gemma에서 같은 연산과 배정으로 개입을 반복했다

[실험 기록](experience-trust-followup.md#r7203-gemma에서-같은-연산과-배정으로-개입을-반복했다)에서 입력과 검증 범위를 확인한다.

## R7204 관계와 사례의 결합을 주 후보로 정하고 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7204-관계와-사례의-결합을-주-후보로-정하고-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7207 잘못된 기록을 고칠 때 쓰는 함수 응답과 교정 결정을 고정했다

[실험 기록](experience-trust-followup.md#r7207-잘못된-기록을-고칠-때-쓰는-함수-응답과-교정-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7210 새 연산에서 첫 검사와 추가 검사 여부를 고정했다

[실험 기록](experience-trust-followup.md#r7210-새-연산에서-첫-검사와-추가-검사-여부를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7213 관계와 사례에 개별 배율을 적용한 직접 대조를 고정했다

[실험 기록](experience-trust-followup.md#r7213-관계와-사례에-개별-배율을-적용한-직접-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7216 표기 두 개가 모두 맞을 확률에 따라 기억 사용 범위를 정했다

[실험 기록](experience-trust-followup.md#r7216-표기-두-개가-모두-맞을-확률에-따라-기억-사용-범위를-정했다)에서 입력과 검증 범위를 확인한다.

## R7219 기준 검사를 생략할 때부터 16쌍을 쓸 때까지의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7219-기준-검사를-생략할-때부터-16쌍을-쓸-때까지의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7222 검사 두 번이 같이 틀리는 빈도를 반영하는 교정을 고정했다

[실험 기록](experience-trust-followup.md#r7222-검사-두-번이-같이-틀리는-빈도를-반영하는-교정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7205 사례를 더한 이득은 작아졌고 Gemma에서는 도구에 따라 뒤집혔다

[실험 기록](experience-trust-followup.md#r7205-사례를-더한-이득은-작아졌고-gemma에서는-도구에-따라-뒤집혔다)에서 입력과 검증 범위를 확인한다.

## R7206 새 연산에서 44단계와 국소 복원을 검산했다

[실험 기록](experience-trust-followup.md#r7206-새-연산에서-44단계와-국소-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7208 모든 기록을 확인한 뒤에도 직접 대조를 앞서지 못했다

[실험 기록](experience-trust-followup.md#r7208-모든-기록을-확인한-뒤에도-직접-대조를-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R7209 새 함수의 실제 응답과 일곱 교정 규칙을 검산했다

[실험 기록](experience-trust-followup.md#r7209-새-함수의-실제-응답과-일곱-교정-규칙을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7211 선택 검사의 비용과 오표기 기준은 새 연산에서도 통과했다

[실험 기록](experience-trust-followup.md#r7211-선택-검사의-비용과-오표기-기준은-새-연산에서도-통과했다)에서 입력과 검증 범위를 확인한다.

## R7212 관측에 따라 멈추는 경로와 동일한 예산의 고정 배분을 검산했다

[실험 기록](experience-trust-followup.md#r7212-관측에-따라-멈추는-경로와-동일한-예산의-고정-배분을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7214 두 배율을 따로 고르면 Gemma의 직접 계산 최고가 3개 늘었다

[실험 기록](experience-trust-followup.md#r7214-두-배율을-따로-고르면-gemma의-직접-계산-최고가-3개-늘었다)에서 입력과 검증 범위를 확인한다.

## R7215 중립 출력과 쓰기 전 상태로 직접 대조를 다시 계산했다

[실험 기록](experience-trust-followup.md#r7215-중립-출력과-쓰기-전-상태로-직접-대조를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7217 기록의 정확도를 구분했지만 기억 쓰기를 단계별로 줄이면 정답률도 줄었다

[실험 기록](experience-trust-followup.md#r7217-기록의-정확도를-구분했지만-기억-쓰기를-단계별로-줄이면-정답률도-줄었다)에서 입력과 검증 범위를 확인한다.

## R7218 미관측 응답을 제외하고 기억 사용 확률과 후속 결과를 재구성했다

[실험 기록](experience-trust-followup.md#r7218-미관측-응답을-제외하고-기억-사용-확률과-후속-결과를-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7220 기준 검사를 모두 없애면 비용은 줄지만 오표기 증가가 한도를 넘었다

[실험 기록](experience-trust-followup.md#r7220-기준-검사를-모두-없애면-비용은-줄지만-오표기-증가가-한도를-넘었다)에서 입력과 검증 범위를 확인한다.

## R7221 기준 쌍의 수를 바꾼 여섯 조건과 예산 이하의 고정 배분을 확인했다

[실험 기록](experience-trust-followup.md#r7221-기준-쌍의-수를-바꾼-여섯-조건과-예산-이하의-고정-배분을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7223 불일치 빈도가 같은 환경에서 함께 틀린 횟수를 쓰자 오표기가 줄었다

[실험 기록](experience-trust-followup.md#r7223-불일치-빈도가-같은-환경에서-함께-틀린-횟수를-쓰자-오표기가-줄었다)에서 입력과 검증 범위를 확인한다.

## R7224 불일치와 공동 오류의 결합 빈도로 153개 가능한 관측을 검산했다

[실험 기록](experience-trust-followup.md#r7224-불일치와-공동-오류의-결합-빈도로-153개-가능한-관측을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7225 질문별 기억 사용을 평가할 새 연산과 기록을 고정했다

[실험 기록](experience-trust-followup.md#r7225-질문별-기억-사용을-평가할-새-연산과-기록을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7226 Qwen에서 여덟 연산 쌍의 44개 개입을 수집했다

[실험 기록](experience-trust-followup.md#r7226-qwen에서-여덟-연산-쌍의-44개-개입을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7227 Gemma에서 같은 질문의 개입과 복원 기록을 수집했다

[실험 기록](experience-trust-followup.md#r7227-gemma에서-같은-질문의-개입과-복원-기록을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7228 학습 관계와 사례를 쓰는 방식에 따른 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7228-학습-관계와-사례를-쓰는-방식에-따른-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7229 새 연산에서 관계에 사례를 더한 이득이 반복되지 않았다

[실험 기록](experience-trust-followup.md#r7229-새-연산에서-관계에-사례를-더한-이득이-반복되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7230 독립 판독으로 44개 개입과 복원을 검산했다

[실험 기록](experience-trust-followup.md#r7230-독립-판독으로-44개-개입과-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7231 기록 검사와 직접 계산 대조를 고정했다

[실험 기록](experience-trust-followup.md#r7231-기록-검사와-직접-계산-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7232 선택 검사의 효율은 세 번째로 재현됐지만 답변 성능은 직접 계산에 미달했다

[실험 기록](experience-trust-followup.md#r7232-선택-검사의-효율은-세-번째로-재현됐지만-답변-성능은-직접-계산에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7233 같은 관측에서 검사 비용과 배율 대조를 다시 계산했다

[실험 기록](experience-trust-followup.md#r7233-같은-관측에서-검사-비용과-배율-대조를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7234 문항마다 기억을 썼을 때의 이득으로 사용 여부를 정했다

[실험 기록](experience-trust-followup.md#r7234-문항마다-기억을-썼을-때의-이득으로-사용-여부를-정했다)에서 입력과 검증 범위를 확인한다.

## R7235 기억 사용의 이득을 학습해도 늘 결합할 때보다 더 맞히지 못했다

[실험 기록](experience-trust-followup.md#r7235-기억-사용의-이득을-학습해도-늘-결합할-때보다-더-맞히지-못했다)에서 입력과 검증 범위를 확인한다.

## R7236 학습 계수와 선택 경로별 가중치를 따로 검산했다

[실험 기록](experience-trust-followup.md#r7236-학습-계수와-선택-경로별-가중치를-따로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7237 실시간 선택을 비교할 여섯 가지 기록을 고정했다

[실험 기록](experience-trust-followup.md#r7237-실시간-선택을-비교할-여섯-가지-기록을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7238 Qwen에서 순전파 도중 문항별 쓰기를 결정했다

[실험 기록](experience-trust-followup.md#r7238-qwen에서-순전파-도중-문항별-쓰기를-결정했다)에서 입력과 검증 범위를 확인한다.

## R7239 Gemma에서 세 가지 쓰기 동작을 모두 실행했다

[실험 기록](experience-trust-followup.md#r7239-gemma에서-세-가지-쓰기-동작을-모두-실행했다)에서 입력과 검증 범위를 확인한다.

## R7240 실시간 시험과 비교할 문항별 동작을 미리 산출했다

[실험 기록](experience-trust-followup.md#r7240-실시간-시험과-비교할-문항별-동작을-미리-산출했다)에서 입력과 검증 범위를 확인한다.

## R7241 실시간 동작과 비교용 개입이 두 모델에서 모두 일치했다

[실험 기록](experience-trust-followup.md#r7241-실시간-동작과-비교용-개입이-두-모델에서-모두-일치했다)에서 입력과 검증 범위를 확인한다.

## R7242 실시간 개입 전후의 중간값과 출력도 검산했다

[실험 기록](experience-trust-followup.md#r7242-실시간-개입-전후의-중간값과-출력도-검산했다)에서 입력과 검증 범위를 확인한다.

## R7243 비교 가능한 세 동작과 직접 계산의 응답표를 고정했다

[실험 기록](experience-trust-followup.md#r7243-비교-가능한-세-동작과-직접-계산의-응답표를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7244 현재 세 동작으로는 이번 시험에서 목표 차이에 도달할 수 없다

[실험 기록](experience-trust-followup.md#r7244-현재-세-동작으로는-이번-시험에서-목표-차이에-도달할-수-없다)에서 입력과 검증 범위를 확인한다.

## R7245 최적화 절차를 재사용하지 않고 두 혼합의 상한과 하한을 확인했다

[실험 기록](experience-trust-followup.md#r7245-최적화-절차를-재사용하지-않고-두-혼합의-상한과-하한을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7246 세 시험의 동일한 다섯 방식을 연산별로 비교할 준비를 마쳤다

[실험 기록](experience-trust-followup.md#r7246-세-시험의-동일한-다섯-방식을-연산별로-비교할-준비를-마쳤다)에서 입력과 검증 범위를 확인한다.

## R7247 연산 단위 비교에서 사례의 일관된 우위를 확인하지 못했다

[실험 기록](experience-trust-followup.md#r7247-연산-단위-비교에서-사례의-일관된-우위를-확인하지-못했다)에서 입력과 검증 범위를 확인한다.

## R7248 여섯 검정과 동점 처리를 별도 방법으로 검산했다

[실험 기록](experience-trust-followup.md#r7248-여섯-검정과-동점-처리를-별도-방법으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7249 모델마다 배율 한 쌍을 정해 세 시험의 표결 차이를 저장했다

[실험 기록](experience-trust-followup.md#r7249-모델마다-배율-한-쌍을-정해-세-시험의-표결-차이를-저장했다)에서 입력과 검증 범위를 확인한다.

## R7250 한 가지 직접 계산만으로도 새 시험의 제약을 설명할 수 있다

[실험 기록](experience-trust-followup.md#r7250-한-가지-직접-계산만으로도-새-시험의-제약을-설명할-수-있다)에서 입력과 검증 범위를 확인한다.

## R7251 앞선 두 시험에서는 같은 제한의 강도가 달랐다

[실험 기록](experience-trust-followup.md#r7251-앞선-두-시험에서는-같은-제한의-강도가-달랐다)에서 입력과 검증 범위를 확인한다.

## R7252 기존 평가를 현재 요청에 대한 중간 개입의 개발 자료로 고정했다

[실험 기록](experience-trust-followup.md#r7252-기존-평가를-현재-요청에-대한-중간-개입의-개발-자료로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7253 Qwen의 질문 벡터를 바꾸고 뒤층에서 다시 읽었다

[실험 기록](experience-trust-followup.md#r7253-qwen의-질문-벡터를-바꾸고-뒤층에서-다시-읽었다)에서 입력과 검증 범위를 확인한다.

## R7254 Gemma에서 같은 조건으로 두 위치의 표상을 수집했다

[실험 기록](experience-trust-followup.md#r7254-gemma에서-같은-조건으로-두-위치의-표상을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7255 중간 조정과 세 가지 외부 계산을 고정했다

[실험 기록](experience-trust-followup.md#r7255-중간-조정과-세-가지-외부-계산을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7256 질문의 중간 상태를 조정했지만 정답 수는 늘지 않았다

[실험 기록](experience-trust-followup.md#r7256-질문의-중간-상태를-조정했지만-정답-수는-늘지-않았다)에서 입력과 검증 범위를 확인한다.

## R7257 중간 상태와 뒤층은 실제로 바뀌었고 정정 후에는 복원됐다

[실험 기록](experience-trust-followup.md#r7257-중간-상태와-뒤층은-실제로-바뀌었고-정정-후에는-복원됐다)에서 입력과 검증 범위를 확인한다.

## R7258 네 동작을 고를 때 대조별로 벌어질 수 있는 표결 차이를 고정했다

[실험 기록](experience-trust-followup.md#r7258-네-동작을-고를-때-대조별로-벌어질-수-있는-표결-차이를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7259 네 동작에서도 공통 우위의 상한은 1%p보다 낮다

[실험 기록](experience-trust-followup.md#r7259-네-동작에서도-공통-우위의-상한은-1p보다-낮다)에서 입력과 검증 범위를 확인한다.

## R7260 문항별 동작을 직접 비교해 상한을 검산했다

[실험 기록](experience-trust-followup.md#r7260-문항별-동작을-직접-비교해-상한을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7261 두 사례의 충돌과 기록의 신뢰도에 따른 변경 조건을 저장했다

[실험 기록](experience-trust-followup.md#r7261-두-사례의-충돌과-기록의-신뢰도에-따른-변경-조건을-저장했다)에서 입력과 검증 범위를 확인한다.

## R7262 사례가 충돌할 때 개입하면 옳은 기록에서 손해가 났다

[실험 기록](experience-trust-followup.md#r7262-사례가-충돌할-때-개입하면-옳은-기록에서-손해가-났다)에서 입력과 검증 범위를 확인한다.

## R7263 검사 경로별로 고친 답과 잃은 답을 따로 검산했다

[실험 기록](experience-trust-followup.md#r7263-검사-경로별로-고친-답과-잃은-답을-따로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7264 검사한 기록으로 네 정정 가설의 확률과 표결을 고정했다

[실험 기록](experience-trust-followup.md#r7264-검사한-기록으로-네-정정-가설의-확률과-표결을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7265 네 정정 가설을 합치면 한 표기로 확정한 결합보다 낮았다

[실험 기록](experience-trust-followup.md#r7265-네-정정-가설을-합치면-한-표기로-확정한-결합보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7266 네 가설의 확률과 두 모델의 전체 표결을 다시 검산했다

[실험 기록](experience-trust-followup.md#r7266-네-가설의-확률과-두-모델의-전체-표결을-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R7267 표기 변경과 확률만 사용해 네 가설을 유지할 경로를 고정했다

[실험 기록](experience-trust-followup.md#r7267-표기-변경과-확률만-사용해-네-가설을-유지할-경로를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7268 관측한 변경과 신뢰도를 함께 쓰면 손실은 줄지만 항상 확정할 때를 넘지 못했다

[실험 기록](experience-trust-followup.md#r7268-관측한-변경과-신뢰도를-함께-쓰면-손실은-줄지만-항상-확정할-때를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7269 경로별 결정과 조건에 따른 비용을 별도 구현으로 확인했다

[실험 기록](experience-trust-followup.md#r7269-경로별-결정과-조건에-따른-비용을-별도-구현으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7270 새 도구 여덟 쌍과 128문항의 입력과 출력을 고정했다

[실험 기록](experience-trust-followup.md#r7270-새-도구-여덟-쌍과-128문항의-입력과-출력을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7271 Qwen에서 한 입력과 두 입력을 쓰는 경우를 모두 실행했다

[실험 기록](experience-trust-followup.md#r7271-qwen에서-한-입력과-두-입력을-쓰는-경우를-모두-실행했다)에서 입력과 검증 범위를 확인한다.

## R7272 Gemma에서 같은 도구와 조건의 응답을 수집했다

[실험 기록](experience-trust-followup.md#r7272-gemma에서-같은-도구와-조건의-응답을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7273 두 표기의 개별 신뢰도와 그에 따른 내부·직접 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7273-두-표기의-개별-신뢰도와-그에-따른-내부직접-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7274 한 기록만 제외하는 규칙은 오류가 남은 조건에서 이득을 얻었지만 전체 점수는 낮았다

[실험 기록](experience-trust-followup.md#r7274-한-기록만-제외하는-규칙은-오류가-남은-조건에서-이득을-얻었지만-전체-점수는-낮았다)에서 입력과 검증 범위를 확인한다.

## R7275 국소 수정 뒤 선택이 복원됐고 두 기록이 모두 정확할 때의 손해가 확인됐다

[실험 기록](experience-trust-followup.md#r7275-국소-수정-뒤-선택이-복원됐고-두-기록이-모두-정확할-때의-손해가-확인됐다)에서 입력과 검증 범위를 확인한다.

## R7276 표기 변경 시 두 기록을 복귀시킬 경로와 반대 경로를 고정했다

[실험 기록](experience-trust-followup.md#r7276-표기-변경-시-두-기록을-복귀시킬-경로와-반대-경로를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7277 정정 시 둘 다 복귀시키면 일부 손실만 줄었다

[실험 기록](experience-trust-followup.md#r7277-정정-시-둘-다-복귀시키면-일부-손실만-줄었다)에서 입력과 검증 범위를 확인한다.

## R7278 다섯 동작을 모두 허용해도 Gemma에서는 이번 목표 차이를 낼 수 없었다

[실험 기록](experience-trust-followup.md#r7278-다섯-동작을-모두-허용해도-gemma에서는-이번-목표-차이를-낼-수-없었다)에서 입력과 검증 범위를 확인한다.

## R7279 다섯 동작과 직접 설정의 선택 빈도를 고정했다

[실험 기록](experience-trust-followup.md#r7279-다섯-동작과-직접-설정의-선택-빈도를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7280 Qwen에서 기록 묶음 단위의 범위가 목표선에 걸쳤다

[실험 기록](experience-trust-followup.md#r7280-qwen에서-기록-묶음-단위의-범위가-목표선에-걸쳤다)에서 입력과 검증 범위를 확인한다.

## R7281 고정 정책과 혼합 대조를 서로 독립적으로 대입해 검산했다

[실험 기록](experience-trust-followup.md#r7281-고정-정책과-혼합-대조를-서로-독립적으로-대입해-검산했다)에서 입력과 검증 범위를 확인한다.

## R7282 네 직접 설정의 정수 혼합과 각 표기의 확률을 고정했다

[실험 기록](experience-trust-followup.md#r7282-네-직접-설정의-정수-혼합과-각-표기의-확률을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7283 Qwen에서 기록마다 같은 선택을 유지하면 1%p에 도달할 수 없다

[실험 기록](experience-trust-followup.md#r7283-qwen에서-기록마다-같은-선택을-유지하면-1p에-도달할-수-없다)에서 입력과 검증 범위를 확인한다.

## R7284 독립적인 정수 계산으로 기록별 상한을 확인했다

[실험 기록](experience-trust-followup.md#r7284-독립적인-정수-계산으로-기록별-상한을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7285 새 도구 여덟 쌍과 질문별 전달 방식을 고정했다

[실험 기록](experience-trust-followup.md#r7285-새-도구-여덟-쌍과-질문별-전달-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7286 Qwen에서 답변 위치에 과거 사례의 방향을 반영했다

[실험 기록](experience-trust-followup.md#r7286-qwen에서-답변-위치에-과거-사례의-방향을-반영했다)에서 입력과 검증 범위를 확인한다.

## R7287 Gemma에서 같은 23개 조건을 실행했다

[실험 기록](experience-trust-followup.md#r7287-gemma에서-같은-23개-조건을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7288 기록 신뢰 기준과 질문에 따른 전달을 고정했다

[실험 기록](experience-trust-followup.md#r7288-기록-신뢰-기준과-질문에-따른-전달을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7289 중간층에서 강조할 경험을 질문에 따라 골라도 균등 배분을 넘지 못했다

[실험 기록](experience-trust-followup.md#r7289-중간층에서-강조할-경험을-질문에-따라-골라도-균등-배분을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7290 기록을 국소적으로 바꾸고 되돌리자 두 모델 모두 예측이 복원됐다

[실험 기록](experience-trust-followup.md#r7290-기록을-국소적으로-바꾸고-되돌리자-두-모델-모두-예측이-복원됐다)에서 입력과 검증 범위를 확인한다.

## R7291 이전 네 시험에서 사례 방향의 유용성을 학습했다

[실험 기록](experience-trust-followup.md#r7291-이전-네-시험에서-사례-방향의-유용성을-학습했다)에서 입력과 검증 범위를 확인한다.

## R7292 학습한 관계 특징이 새 도구에서 유용성 예측 오차를 늘렸다

[실험 기록](experience-trust-followup.md#r7292-학습한-관계-특징이-새-도구에서-유용성-예측-오차를-늘렸다)에서 입력과 검증 범위를 확인한다.

## R7293 표시 순서별로 고른 실제 동작과 직접 대조를 다시 조합해 검산했다

[실험 기록](experience-trust-followup.md#r7293-표시-순서별로-고른-실제-동작과-직접-대조를-다시-조합해-검산했다)에서 입력과 검증 범위를 확인한다.

## R7294 서로 다른 640개 요청에 대해 같은 조건의 예측을 한 번씩 모았다

[실험 기록](experience-trust-followup.md#r7294-서로-다른-640개-요청에-대해-같은-조건의-예측을-한-번씩-모았다)에서 입력과 검증 범위를 확인한다.

## R7295 과거 경험과 관계를 함께 쓴 효과가 다섯 시험에서 유지됐다

[실험 기록](experience-trust-followup.md#r7295-과거-경험과-관계를-함께-쓴-효과가-다섯-시험에서-유지됐다)에서 입력과 검증 범위를 확인한다.

## R7296 시험을 하나씩 빼고도 검사 후 미사용 대비 이득이 남았다

[실험 기록](experience-trust-followup.md#r7296-시험을-하나씩-빼고도-검사-후-미사용-대비-이득이-남았다)에서 입력과 검증 범위를 확인한다.

## R7297 다섯 시험에서 사례별 유용성 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7297-다섯-시험에서-사례별-유용성-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7298 길이가 같을 때 유용성 판단이 더 어려웠지만 길이만으로 최근 실패를 설명할 수 없었다

[실험 기록](experience-trust-followup.md#r7298-길이가-같을-때-유용성-판단이-더-어려웠지만-길이만으로-최근-실패를-설명할-수-없었다)에서 입력과 검증 범위를 확인한다.

## R7299 정답과 분리한 다섯 학습 절차와 길이별 집계를 재현했다

[실험 기록](experience-trust-followup.md#r7299-정답과-분리한-다섯-학습-절차와-길이별-집계를-재현했다)에서 입력과 검증 범위를 확인한다.

## R7300 이전 640문항으로 두 모델의 중간층 판독 가중치를 학습했다

[실험 기록](experience-trust-followup.md#r7300-이전-640문항으로-두-모델의-중간층-판독-가중치를-학습했다)에서 입력과 검증 범위를 확인한다.

## R7301 Qwen에서 학습한 사례 방향을 중간층과 뒤층에 따로 썼다

[실험 기록](experience-trust-followup.md#r7301-qwen에서-학습한-사례-방향을-중간층과-뒤층에-따로-썼다)에서 입력과 검증 범위를 확인한다.

## R7302 Gemma에서도 같은 사례 신호를 두 위치에 썼다

[실험 기록](experience-trust-followup.md#r7302-gemma에서도-같은-사례-신호를-두-위치에-썼다)에서 입력과 검증 범위를 확인한다.

## R7303 중간 쓰기와 신뢰도에 따른 경로 및 직접 판단을 고정했다

[실험 기록](experience-trust-followup.md#r7303-중간-쓰기와-신뢰도에-따른-경로-및-직접-판단을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7304 가중치를 학습한 중간 쓰기는 두 모델 모두 채택 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7304-가중치를-학습한-중간-쓰기는-두-모델-모두-채택-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7305 도구 기록을 정정한 뒤 복원됐으며 일반 질문에서 차단과 강제 재사용을 따로 확인했다

[실험 기록](experience-trust-followup.md#r7305-도구-기록을-정정한-뒤-복원됐으며-일반-질문에서-차단과-강제-재사용을-따로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7306 이전 시험을 하나씩 뺐을 때 중간 쓰기의 방향이 유지되는지 계산했다

[실험 기록](experience-trust-followup.md#r7306-이전-시험을-하나씩-뺐을-때-중간-쓰기의-방향이-유지되는지-계산했다)에서 입력과 검증 범위를 확인한다.

## R7307 학습 자료에 따라 흔들리는 신호를 빼도 단 한 표도 개선되지 않았다

[실험 기록](experience-trust-followup.md#r7307-학습-자료에-따라-흔들리는-신호를-빼도-단-한-표도-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7308 중간 쓰기와 기존 결합 중 정답을 보고 고르는 상한도 직접 대조에 못 미쳤다

[실험 기록](experience-trust-followup.md#r7308-중간-쓰기와-기존-결합-중-정답을-보고-고르는-상한도-직접-대조에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R7309 현재 방향과 반대 방향에서 측정한 답변 점수를 대응시켰다

[실험 기록](experience-trust-followup.md#r7309-현재-방향과-반대-방향에서-측정한-답변-점수를-대응시켰다)에서 입력과 검증 범위를 확인한다.

## R7310 학습한 신호만으로 정답을 고르기 어려웠고 중간 쓰기의 효과도 작았다

[실험 기록](experience-trust-followup.md#r7310-학습한-신호만으로-정답을-고르기-어려웠고-중간-쓰기의-효과도-작았다)에서 입력과 검증 범위를 확인한다.

## R7311 실제 표결의 득실과 신호 방향을 독립 계산으로 확인했다

[실험 기록](experience-trust-followup.md#r7311-실제-표결의-득실과-신호-방향을-독립-계산으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R7312 새 여덟 도구 쌍에서 입력과 출력을 따로 읽을 위치를 고정했다

[실험 기록](experience-trust-followup.md#r7312-새-여덟-도구-쌍에서-입력과-출력을-따로-읽을-위치를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7313 Qwen에서 과거 입력과 출력에 해당하는 중간층 벡터를 수집했다

[실험 기록](experience-trust-followup.md#r7313-qwen에서-과거-입력과-출력에-해당하는-중간층-벡터를-수집했다)에서 입력과 검증 범위를 확인한다.

## R7314 Gemma에서 같은 구간과 쓰기 조건을 실행했다

[실험 기록](experience-trust-followup.md#r7314-gemma에서-같은-구간과-쓰기-조건을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7315 신뢰도에 따른 구간 선택과 직접 계산의 모든 표결을 고정했다

[실험 기록](experience-trust-followup.md#r7315-신뢰도에-따른-구간-선택과-직접-계산의-모든-표결을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7318 일곱 시험의 공통 동작과 검사 여부를 초기 표기별로 고정했다

[실험 기록](experience-trust-followup.md#r7318-일곱-시험의-공통-동작과-검사-여부를-초기-표기별로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7321 다른 15개 묶음의 검사 결과로 현재 기록을 얼마나 신뢰할지 고정했다

[실험 기록](experience-trust-followup.md#r7321-다른-15개-묶음의-검사-결과로-현재-기록을-얼마나-신뢰할지-고정했다)에서 입력과 검증 범위를 확인한다.

## R7316 입력과 출력을 묶어 읽자 기존 결합보다 두 모델 모두 하락했다

[실험 기록](experience-trust-followup.md#r7316-입력과-출력을-묶어-읽자-기존-결합보다-두-모델-모두-하락했다)에서 입력과 검증 범위를 확인한다.

## R7317 정정과 일반 질문 차단을 확인하고 같은 구간으로 모든 표결을 재구성했다

[실험 기록](experience-trust-followup.md#r7317-정정과-일반-질문-차단을-확인하고-같은-구간으로-모든-표결을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7319 기록이 열에 아홉 정도 정확하면 기존 재검사의 평균 이득이 사라졌다

[실험 기록](experience-trust-followup.md#r7319-기록이-열에-아홉-정도-정확하면-기존-재검사의-평균-이득이-사라졌다)에서 입력과 검증 범위를 확인한다.

## R7320 오류 유형별 전환점을 이분법으로 검산하고 앞선 다섯 시험의 성적을 재현했다

[실험 기록](experience-trust-followup.md#r7320-오류-유형별-전환점을-이분법으로-검산하고-앞선-다섯-시험의-성적을-재현했다)에서 입력과 검증 범위를 확인한다.

## R7322 다른 기록을 보고 신뢰도를 조정하자 네 환경 평균이 개선됐다

[실험 기록](experience-trust-followup.md#r7322-다른-기록을-보고-신뢰도를-조정하자-네-환경-평균이-개선됐다)에서 입력과 검증 범위를 확인한다.

## R7323 열다섯 관측의 확률과 표기 정정 경로를 독립 검산했다

[실험 기록](experience-trust-followup.md#r7323-열다섯-관측의-확률과-표기-정정-경로를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R7324 새 도구 여덟 쌍과 답변 교정의 대조 조건을 고정했다

[실험 기록](experience-trust-followup.md#r7324-새-도구-여덟-쌍과-답변-교정의-대조-조건을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7325 Qwen에서 기존 답변의 공통 성분과 순서별 차이를 나눠 기록했다

[실험 기록](experience-trust-followup.md#r7325-qwen에서-기존-답변의-공통-성분과-순서별-차이를-나눠-기록했다)에서 입력과 검증 범위를 확인한다.

## R7326 Gemma에서 같은 23조건과 일반 질의의 세 가지 연결 상태를 실행했다

[실험 기록](experience-trust-followup.md#r7326-gemma에서-같은-23조건과-일반-질의의-세-가지-연결-상태를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7327 새 도구에서 16회 검사와 내부 및 직접 계산의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7327-새-도구에서-16회-검사와-내부-및-직접-계산의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7330 기준 응답과 대상 관측의 불일치 수로 기록과 검사 품질을 함께 추정했다

[실험 기록](experience-trust-followup.md#r7330-기준-응답과-대상-관측의-불일치-수로-기록과-검사-품질을-함께-추정했다)에서 입력과 검증 범위를 확인한다.

## R7333 기준 검사를 생략하고 두 과거 입력을 모두 확인할 때의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7333-기준-검사를-생략하고-두-과거-입력을-모두-확인할-때의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7336 사전순 단서와 반전 및 무정보 대조의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7336-사전순-단서와-반전-및-무정보-대조의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7328 새 도구에서 기록 신뢰도 조정은 두 모델에서 향상됐지만 재현 기준에는 미달했다

[실험 기록](experience-trust-followup.md#r7328-새-도구에서-기록-신뢰도-조정은-두-모델에서-향상됐지만-재현-기준에는-미달했다)에서 입력과 검증 범위를 확인한다.

## R7329 두 표시의 답변 성분과 16회 검사 경로를 검산하고 국소 변경과 복원을 확인했다

[실험 기록](experience-trust-followup.md#r7329-두-표시의-답변-성분과-16회-검사-경로를-검산하고-국소-변경과-복원을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7331 기준 검사는 확인 오류율 추정을 개선했지만 가장 불리한 환경의 손실이 컸다

[실험 기록](experience-trust-followup.md#r7331-기준-검사는-확인-오류율-추정을-개선했지만-가장-불리한-환경의-손실이-컸다)에서 입력과 검증 범위를 확인한다.

## R7332 다른 기록에서 불일치 수가 같은 두 환경도 기준 확인으로 구분할 정보가 생겼다

[실험 기록](experience-trust-followup.md#r7332-다른-기록에서-불일치-수가-같은-두-환경도-기준-확인으로-구분할-정보가-생겼다)에서 입력과 검증 범위를 확인한다.

## R7334 같은 32회를 모두 대상에 쓰면 평균은 올랐지만 고품질 기록을 손상시켰다

[실험 기록](experience-trust-followup.md#r7334-같은-32회를-모두-대상에-쓰면-평균은-올랐지만-고품질-기록을-손상시켰다)에서 입력과 검증 범위를 확인한다.

## R7335 두 입력을 모두 관측한 결과와 136개 집계의 확률을 검산했다

[실험 기록](experience-trust-followup.md#r7335-두-입력을-모두-관측한-결과와-136개-집계의-확률을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7337 출력 순서로 표기 방향을 정확히 알아도 새 도구 선택까지 개선되지는 않았다

[실험 기록](experience-trust-followup.md#r7337-출력-순서로-표기-방향을-정확히-알아도-새-도구-선택까지-개선되지는-않았다)에서 입력과 검증 범위를 확인한다.

## R7338 사전순 규칙과 실제 환경을 감춘 직접 배율을 별도 계산으로 검산했다

[실험 기록](experience-trust-followup.md#r7338-사전순-규칙과-실제-환경을-감춘-직접-배율을-별도-계산으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7339 같은 과거를 설명하는 규칙과 검사 입력을 확정했다

[실험 기록](experience-trust-followup.md#r7339-같은-과거를-설명하는-규칙과-검사-입력을-확정했다)에서 입력과 검증 범위를 확인한다.

## R7340 Qwen에서 선택 검사와 무작위 검사의 양방향 응답을 수집했다

[실험 기록](experience-trust-followup.md#r7340-qwen에서-선택-검사와-무작위-검사의-양방향-응답을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7341 Gemma에서 같은 31조건의 도구 선택과 일반 질문을 수집했다

[실험 기록](experience-trust-followup.md#r7341-gemma에서-같은-31조건의-도구-선택과-일반-질문을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7342 모델 내부 쓰기와 점수 직접 계산의 예측을 저장했다

[실험 기록](experience-trust-followup.md#r7342-모델-내부-쓰기와-점수-직접-계산의-예측을-저장했다)에서 입력과 검증 범위를 확인한다.

## R7345 규칙과 이름을 구분할 네 가지 검사 결과를 따로 보존했다

[실험 기록](experience-trust-followup.md#r7345-규칙과-이름을-구분할-네-가지-검사-결과를-따로-보존했다)에서 입력과 검증 범위를 확인한다.

## R7348 다른 묶음의 관측으로 표기 정정 여부를 정하는 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7348-다른-묶음의-관측으로-표기-정정-여부를-정하는-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7343 규칙 검사로 평균 점수는 올랐지만 무작위보다 낮았다

[실험 기록](experience-trust-followup.md#r7343-규칙-검사로-평균-점수는-올랐지만-무작위보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7344 표기 수정과 복원 및 규칙 점수와 내부 쓰기를 검산했다

[실험 기록](experience-trust-followup.md#r7344-표기-수정과-복원-및-규칙-점수와-내부-쓰기를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7346 정의된 연산에서는 검사로 이름만 복원해도 규칙을 좁힌 경우와 같았다

[실험 기록](experience-trust-followup.md#r7346-정의된-연산에서는-검사로-이름만-복원해도-규칙을-좁힌-경우와-같았다)에서 입력과 검증 범위를 확인한다.

## R7347 네 입력의 개별 결과와 방향 및 내용 분해를 별도 계산으로 검산했다

[실험 기록](experience-trust-followup.md#r7347-네-입력의-개별-결과와-방향-및-내용-분해를-별도-계산으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7349 다른 묶음을 참고한 정정이 평균 약 2%p 개선됐지만 특정 환경의 손실이 컸다

[실험 기록](experience-trust-followup.md#r7349-다른-묶음을-참고한-정정이-평균-약-2p-개선됐지만-특정-환경의-손실이-컸다)에서 입력과 검증 범위를 확인한다.

## R7350 검사와 과거의 충돌을 판정하는 정수 계산과 독립 집계를 검증했다

[실험 기록](experience-trust-followup.md#r7350-검사와-과거의-충돌을-판정하는-정수-계산과-독립-집계를-검증했다)에서 입력과 검증 범위를 확인한다.

## R7351 한 번 고친 표기만 사용하는 직접 대조와 위험 제한 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7351-한-번-고친-표기만-사용하는-직접-대조와-위험-제한-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7352 정정 위험을 제한한 방식이 두 모델의 손실 한도를 지켰지만 직접 계산에는 미달했다

[실험 기록](experience-trust-followup.md#r7352-정정-위험을-제한한-방식이-두-모델의-손실-한도를-지켰지만-직접-계산에는-미달했다)에서 입력과 검증 범위를 확인한다.

## R7353 정수 확률로 손실 제한과 표기 수정 경로를 검산하고 직접 대조에서 검사 재사용을 배제했다

[실험 기록](experience-trust-followup.md#r7353-정수-확률로-손실-제한과-표기-수정-경로를-검산하고-직접-대조에서-검사-재사용을-배제했다)에서 입력과 검증 범위를 확인한다.

## R7354 새 표 연산과 이름 교환 및 부분 일치 대조를 고정했다

[실험 기록](experience-trust-followup.md#r7354-새-표-연산과-이름-교환-및-부분-일치-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7355 Qwen에서 새로운 규칙과 부분 일치 및 순환 대조를 실행했다

[실험 기록](experience-trust-followup.md#r7355-qwen에서-새로운-규칙과-부분-일치-및-순환-대조를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7356 Gemma에서도 같은 입력과 비교 조건으로 예측을 수집했다

[실험 기록](experience-trust-followup.md#r7356-gemma에서도-같은-입력과-비교-조건으로-예측을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7357 이전 정정 규칙과 두 종류의 내부 쓰기 및 직접 대조를 고정했다

[실험 기록](experience-trust-followup.md#r7357-이전-정정-규칙과-두-종류의-내부-쓰기-및-직접-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7360 정정 횟수를 묶음별로 맞춘 무작위 대조와 이전 표에서 정한 배율을 고정했다

[실험 기록](experience-trust-followup.md#r7360-정정-횟수를-묶음별로-맞춘-무작위-대조와-이전-표에서-정한-배율을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7363 검사에 공통 오류가 있을 때 기준 응답을 사용할지 비교하기 위해 판단을 저장했다

[실험 기록](experience-trust-followup.md#r7363-검사에-공통-오류가-있을-때-기준-응답을-사용할지-비교하기-위해-판단을-저장했다)에서 입력과 검증 범위를 확인한다.

## R7358 위험 제한 정정의 개선이 새 표 연산에서도 재현됐다

[실험 기록](experience-trust-followup.md#r7358-위험-제한-정정의-개선이-새-표-연산에서도-재현됐다)에서 입력과 검증 범위를 확인한다.

## R7359 규칙 밖의 부분 일치와 교환한 표기의 재구성 및 예측 복원을 확인했다

[실험 기록](experience-trust-followup.md#r7359-규칙-밖의-부분-일치와-교환한-표기의-재구성-및-예측-복원을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7361 정정 횟수가 같아도 시점에 따라 평균 성능이 달라졌다

[실험 기록](experience-trust-followup.md#r7361-정정-횟수가-같아도-시점에-따라-평균-성능이-달라졌다)에서 입력과 검증 범위를 확인한다.

## R7362 정정량 일치와 입력 변화가 이득에 주는 영향을 분리했다

[실험 기록](experience-trust-followup.md#r7362-정정량-일치와-입력-변화가-이득에-주는-영향을-분리했다)에서 입력과 검증 범위를 확인한다.

## R7364 공통 반전에는 기준 도구가 효과적이었지만 독립 오류에서 손실이 컸다

[실험 기록](experience-trust-followup.md#r7364-공통-반전에는-기준-도구가-효과적이었지만-독립-오류에서-손실이-컸다)에서 입력과 검증 범위를 확인한다.

## R7365 기준 검사와 다른 묶음의 응답이 같은 오류를 공유하는지 검산했다

[실험 기록](experience-trust-followup.md#r7365-기준-검사와-다른-묶음의-응답이-같은-오류를-공유하는지-검산했다)에서 입력과 검증 범위를 확인한다.

## R7366 출발 표의 평균과 연산별 최대 후회로 직접 계산 후보를 고정했다

[실험 기록](experience-trust-followup.md#r7366-출발-표의-평균과-연산별-최대-후회로-직접-계산-후보를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7367 직접 대조를 고르는 기준과 시험 방향에 따라 내부 우위가 달라졌다

[실험 기록](experience-trust-followup.md#r7367-직접-대조를-고르는-기준과-시험-방향에-따라-내부-우위가-달라졌다)에서 입력과 검증 범위를 확인한다.

## R7368 두 방향의 선택과 결합 신호 자체에 대한 내부 쓰기의 이득과 손실을 따로 계산했다

[실험 기록](experience-trust-followup.md#r7368-두-방향의-선택과-결합-신호-자체에-대한-내부-쓰기의-이득과-손실을-따로-계산했다)에서 입력과 검증 범위를 확인한다.

## R7369 이름과 입력이 같은 도구에 두 가지 가능한 작동 규칙을 준비했다

[실험 기록](experience-trust-followup.md#r7369-이름과-입력이-같은-도구에-두-가지-가능한-작동-규칙을-준비했다)에서 입력과 검증 범위를 확인한다.

## R7370 Qwen에서 새 출력 예측과 과거 표기 변경을 실행했다

[실험 기록](experience-trust-followup.md#r7370-qwen에서-새-출력-예측과-과거-표기-변경을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7371 Gemma에서도 같은 입력과 비교 조건으로 예측을 수집했다

[실험 기록](experience-trust-followup.md#r7371-gemma에서도-같은-입력과-비교-조건으로-예측을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7372 두 세계의 예측과 직접 계산 246개를 고정했다

[실험 기록](experience-trust-followup.md#r7372-두-세계의-예측과-직접-계산-246개를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7375 열여섯 묶음 중 정확히 여덟 곳을 확인하는 확률을 고정했다

[실험 기록](experience-trust-followup.md#r7375-열여섯-묶음-중-정확히-여덟-곳을-확인하는-확률을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7378 두 신뢰도 가설과 연산 간 반복 검사 일치에 따른 정정을 고정했다

[실험 기록](experience-trust-followup.md#r7378-두-신뢰도-가설과-연산-간-반복-검사-일치에-따른-정정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7381 두 번 검사해도 같은 분포를 만드는 조건과 세 번째 검사를 고정했다

[실험 기록](experience-trust-followup.md#r7381-두-번-검사해도-같은-분포를-만드는-조건과-세-번째-검사를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7373 새 출력 예측에서 능동 검사가 무작위 검사를 앞섰다

[실험 기록](experience-trust-followup.md#r7373-새-출력-예측에서-능동-검사가-무작위-검사를-앞섰다)에서 입력과 검증 범위를 확인한다.

## R7374 정정과 복원 및 두 세계의 가중 평균을 따로 재구성했다

[실험 기록](experience-trust-followup.md#r7374-정정과-복원-및-두-세계의-가중-평균을-따로-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7376 불일치 우선 선택이 절반의 검사로 전체 검사 평균에 근접했다

[실험 기록](experience-trust-followup.md#r7376-불일치-우선-선택이-절반의-검사로-전체-검사-평균에-근접했다)에서 입력과 검증 범위를 확인한다.

## R7377 검사 수를 직접 세어 여덟 곳 배정과 정보 상한을 검산했다

[실험 기록](experience-trust-followup.md#r7377-검사-수를-직접-세어-여덟-곳-배정과-정보-상한을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7379 검사가 독립이면 어느 근거를 믿을지 골라 예측이 회복됐다

[실험 기록](experience-trust-followup.md#r7379-검사가-독립이면-어느-근거를-믿을지-골라-예측이-회복됐다)에서 입력과 검증 범위를 확인한다.

## R7380 반복 확인의 출처 선택을 일곱 쌍의 모든 결과로 검산했다

[실험 기록](experience-trust-followup.md#r7380-반복-확인의-출처-선택을-일곱-쌍의-모든-결과로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7382 같은 검사 여덟 번을 네 곳에 집중하자 두 원인의 차이가 관측됐다

[실험 기록](experience-trust-followup.md#r7382-같은-검사-여덟-번을-네-곳에-집중하자-두-원인의-차이가-관측됐다)에서 입력과 검증 범위를 확인한다.

## R7383 열여섯 관측의 같은 확률과 추가 검사 배정 일흔 가지를 검산했다

[실험 기록](experience-trust-followup.md#r7383-열여섯-관측의-같은-확률과-추가-검사-배정-일흔-가지를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7390 다음 질문 앞에서 물건 번호만 쓰는 실험을 준비했다

[실험 기록](experience-trust-followup.md#r7390-다음-질문-앞에서-물건-번호만-쓰는-실험을-준비했다)에서 입력과 검증 범위를 확인한다.

## R7384 기존 정정 임계값을 두 규칙의 새 출력 예측에 적용했다

[실험 기록](experience-trust-followup.md#r7384-기존-정정-임계값을-두-규칙의-새-출력-예측에-적용했다)에서 입력과 검증 범위를 확인한다.

## R7387 과거 두 기록을 함께 바꿀 확률을 선형계획으로 고정했다

[실험 기록](experience-trust-followup.md#r7387-과거-두-기록을-함께-바꿀-확률을-선형계획으로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7385 정확한 과거를 부정확한 검사로 덮어쓰던 손실이 회복됐지만 다른 조건의 손실이 남았다

[실험 기록](experience-trust-followup.md#r7385-정확한-과거를-부정확한-검사로-덮어쓰던-손실이-회복됐지만-다른-조건의-손실이-남았다)에서 입력과 검증 범위를 확인한다.

## R7386 관측량에 따른 이론상 최고 평균과 직접 계산 결과가 일치했다

[실험 기록](experience-trust-followup.md#r7386-관측량에-따른-이론상-최고-평균과-직접-계산-결과가-일치했다)에서 입력과 검증 범위를 확인한다.

## R7388 함께 틀리는 과거를 고려하면 새 45환경에서 최악 손실이 줄었다

[실험 기록](experience-trust-followup.md#r7388-함께-틀리는-과거를-고려하면-새-45환경에서-최악-손실이-줄었다)에서 입력과 검증 범위를 확인한다.

## R7389 두 최적화의 상한과 여든일곱 가지 분포별 결과를 검산했다

[실험 기록](experience-trust-followup.md#r7389-두-최적화의-상한과-여든일곱-가지-분포별-결과를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7391 Qwen에서 물건 번호의 표식 위치에만 내부 쓰기를 실행했다

[실험 기록](experience-trust-followup.md#r7391-qwen에서-물건-번호의-표식-위치에만-내부-쓰기를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7392 Gemma에서 같은 번호와 과제를 적용하고 중간층 표식 접근을 복구했다

[실험 기록](experience-trust-followup.md#r7392-gemma에서-같은-번호와-과제를-적용하고-중간층-표식-접근을-복구했다)에서 입력과 검증 범위를 확인한다.

## R7393 여덟 보정 쌍으로 내부 쓰기와 외부 판독기를 정했다

[실험 기록](experience-trust-followup.md#r7393-여덟-보정-쌍으로-내부-쓰기와-외부-판독기를-정했다)에서 입력과 검증 범위를 확인한다.

## R7394 정확한 번호를 내부에 써도 새 물건의 용도 판단은 거의 개선되지 않았다

[실험 기록](experience-trust-followup.md#r7394-정확한-번호를-내부에-써도-새-물건의-용도-판단은-거의-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7395 보정 쌍 선택과 은닉 판독 및 복원을 독립적으로 재구성했다

[실험 기록](experience-trust-followup.md#r7395-보정-쌍-선택과-은닉-판독-및-복원을-독립적으로-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7396 같은 물건에서 두 번호의 점수를 빼는 예측과 다른 언어 판독을 고정했다

[실험 기록](experience-trust-followup.md#r7396-같은-물건에서-두-번호의-점수를-빼는-예측과-다른-언어-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7397 두 번호의 응답을 빼자 내부 번호에 따른 차이가 드러났다

[실험 기록](experience-trust-followup.md#r7397-두-번호의-응답을-빼자-내부-번호에-따른-차이가-드러났다)에서 입력과 검증 범위를 확인한다.

## R7398 언어 사이에서 옮긴 판독과 여덟 쌍 정답의 반전 대조를 검산했다

[실험 기록](experience-trust-followup.md#r7398-언어-사이에서-옮긴-판독과-여덟-쌍-정답의-반전-대조를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7399 번호가 가리키는 이름의 토큰별 내부 표현을 가져올 준비를 했다

[실험 기록](experience-trust-followup.md#r7399-번호가-가리키는-이름의-토큰별-내부-표현을-가져올-준비를-했다)에서 입력과 검증 범위를 확인한다.

## R7400 Qwen에서 번호가 가리킨 이름의 토큰별 상태를 질문 앞으로 옮겼다

[실험 기록](experience-trust-followup.md#r7400-qwen에서-번호가-가리킨-이름의-토큰별-상태를-질문-앞으로-옮겼다)에서 입력과 검증 범위를 확인한다.

## R7401 Gemma에서 공유 층에 도달하기 전 이름의 상태를 옮겼다

[실험 기록](experience-trust-followup.md#r7401-gemma에서-공유-층에-도달하기-전-이름의-상태를-옮겼다)에서 입력과 검증 범위를 확인한다.

## R7402 두 모델의 복사 위치와 배율 및 비교 방법의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7402-두-모델의-복사-위치와-배율-및-비교-방법의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7405 같은 물건에 대한 반복 질문을 하나의 표본으로 묶었다

[실험 기록](experience-trust-followup.md#r7405-같은-물건에-대한-반복-질문을-하나의-표본으로-묶었다)에서 입력과 검증 범위를 확인한다.

## R7403 이름의 내부 표현을 옮기면 번호보다 정확하지만 직접 이름을 쓴 대조를 일관되게 앞서지 못했다

[실험 기록](experience-trust-followup.md#r7403-이름의-내부-표현을-옮기면-번호보다-정확하지만-직접-이름을-쓴-대조를-일관되게-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R7404 두 모델의 토큰 위치와 개입 크기 및 복원 출력을 검산했다

[실험 기록](experience-trust-followup.md#r7404-두-모델의-토큰-위치와-개입-크기-및-복원-출력을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7406 물건 쌍 단위에서도 번호와 중립 대비 개선을 확인했다

[실험 기록](experience-trust-followup.md#r7406-물건-쌍-단위에서도-번호와-중립-대비-개선을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7407 부호 조합을 두 집합으로 나누어 정확한 꼬리 확률을 검산했다

[실험 기록](experience-trust-followup.md#r7407-부호-조합을-두-집합으로-나누어-정확한-꼬리-확률을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7408 물건 번호 또는 용도 순서만 바꾸는 두 번의 실행으로 예산을 맞췄다

[실험 기록](experience-trust-followup.md#r7408-물건-번호-또는-용도-순서만-바꾸는-두-번의-실행으로-예산을-맞췄다)에서 입력과 검증 범위를 확인한다.

## R7409 같은 두 번의 실행에서 보기보다 물건을 바꾸면 두 모델 모두 더 잘 맞혔다

[실험 기록](experience-trust-followup.md#r7409-같은-두-번의-실행에서-보기보다-물건을-바꾸면-두-모델-모두-더-잘-맞혔다)에서 입력과 검증 범위를 확인한다.

## R7410 보정용 빈칸 때문에 틀어진 모의 오류 분석을 바로잡고 열 비교를 검산했다

[실험 기록](experience-trust-followup.md#r7410-보정용-빈칸-때문에-틀어진-모의-오류-분석을-바로잡고-열-비교를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7411 표준 라이브러리의 서로 다른 호출식 64개를 실행해 반환값 보기를 만들었다

[실험 기록](experience-trust-followup.md#r7411-표준-라이브러리의-서로-다른-호출식-64개를-실행해-반환값-보기를-만들었다)에서 입력과 검증 범위를 확인한다.

## R7417 서로 같은 관측을 만드는 두 환경에서 추가 확인할 연산의 배정을 고정했다

[실험 기록](experience-trust-followup.md#r7417-서로-같은-관측을-만드는-두-환경에서-추가-확인할-연산의-배정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7423 추가 네 번 안에서 확인 대상을 바꾸거나 멈추는 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r7423-추가-네-번-안에서-확인-대상을-바꾸거나-멈추는-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7424 적응 중단은 확인 횟수의 비용을 뺀 뒤 채택 기준에 도달하지 못했다

[실험 기록](experience-trust-followup.md#r7424-적응-중단은-확인-횟수의-비용을-뺀-뒤-채택-기준에-도달하지-못했다)에서 입력과 검증 범위를 확인한다.

## R7425 가능한 826개 상태의 중단과 배정 및 새 조건의 응답 경로를 재구성했다

[실험 기록](experience-trust-followup.md#r7425-가능한-826개-상태의-중단과-배정-및-새-조건의-응답-경로를-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7412 Qwen에서 호출식 전체를 복사한 예측과 대조 출력을 수집했다

[실험 기록](experience-trust-followup.md#r7412-qwen에서-호출식-전체를-복사한-예측과-대조-출력을-수집했다)에서 입력과 검증 범위를 확인한다.

## R7413 Gemma에서 동일한 호출식과 출력 보기 순서를 실행했다

[실험 기록](experience-trust-followup.md#r7413-gemma에서-동일한-호출식과-출력-보기-순서를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7414 이전 층과 배율을 유지하고 반환값에 대한 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7414-이전-층과-배율을-유지하고-반환값에-대한-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7420 정정된 내부 출력과 비개입 출력 및 직접 계산을 호출식 번호에 연결했다

[실험 기록](experience-trust-followup.md#r7420-정정된-내부-출력과-비개입-출력-및-직접-계산을-호출식-번호에-연결했다)에서 입력과 검증 범위를 확인한다.

## R7426 복제 횟수별 하한을 만족하는 두 배정의 결정표를 고정했다

[실험 기록](experience-trust-followup.md#r7426-복제-횟수별-하한을-만족하는-두-배정의-결정표를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7415 호출식의 두 후보를 비교하는 방법은 물건 시험의 개선 폭에 미달했다

[실험 기록](experience-trust-followup.md#r7415-호출식의-두-후보를-비교하는-방법은-물건-시험의-개선-폭에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7416 두 백본의 결과를 실제 호출식과 반환값 순서부터 검산했다

[실험 기록](experience-trust-followup.md#r7416-두-백본의-결과를-실제-호출식과-반환값-순서부터-검산했다)에서 입력과 검증 범위를 확인한다.

## R7418 충돌한 다른 도구 셋을 확인하면 첫 판단이 회복됐지만 다음 반환값에서 이득이 줄었다

[실험 기록](experience-trust-followup.md#r7418-충돌한-다른-도구-셋을-확인하면-첫-판단이-회복됐지만-다음-반환값에서-이득이-줄었다)에서 입력과 검증 범위를 확인한다.

## R7419 응답 순서와 복제 방향을 바꿔 출처 선택 확률을 검산했다

[실험 기록](experience-trust-followup.md#r7419-응답-순서와-복제-방향을-바꿔-출처-선택-확률을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7421 내부 기억으로 읽은 번호를 다음 호출식에 연결하자 한 백본만 전이 기준을 넘었다

[실험 기록](experience-trust-followup.md#r7421-내부-기억으로-읽은-번호를-다음-호출식에-연결하자-한-백본만-전이-기준을-넘었다)에서 입력과 검증 범위를 확인한다.

## R7422 표시별 응답을 요청 순서로 연결해 두 단계의 선택을 다시 계산했다

[실험 기록](experience-trust-followup.md#r7422-표시별-응답을-요청-순서로-연결해-두-단계의-선택을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7427 복제에 취약한 조건의 하한을 지키는 대가로 평균 정답률이 하락했다

[실험 기록](experience-trust-followup.md#r7427-복제에-취약한-조건의-하한을-지키는-대가로-평균-정답률이-하락했다)에서 입력과 검증 범위를 확인한다.

## R7428 모든 복제 위치를 열거하고 조건부 하한과 정책 최적값을 검산했다

[실험 기록](experience-trust-followup.md#r7428-모든-복제-위치를-열거하고-조건부-하한과-정책-최적값을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7429 응답의 점수 차이만으로 직접 확인할 여덟 곳을 골랐다

[실험 기록](experience-trust-followup.md#r7429-응답의-점수-차이만으로-직접-확인할-여덟-곳을-골랐다)에서 입력과 검증 범위를 확인한다.

## R7430 확신이 낮은 여덟 곳을 실행하면 두 모델의 평균은 개선됐으나 한 언어에서 손해를 봤다

[실험 기록](experience-trust-followup.md#r7430-확신이-낮은-여덟-곳을-실행하면-두-모델의-평균은-개선됐으나-한-언어에서-손해를-봤다)에서 입력과 검증 범위를 확인한다.

## R7431 실제 함수와 후보 점수에서 확인할 요청과 최종 선택을 재구성했다

[실험 기록](experience-trust-followup.md#r7431-실제-함수와-후보-점수에서-확인할-요청과-최종-선택을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7432 한국어와 영어의 확인 횟수를 묶음마다 네 개씩으로 고정했다

[실험 기록](experience-trust-followup.md#r7432-한국어와-영어의-확인-횟수를-묶음마다-네-개씩으로-고정했다)에서 입력과 검증 범위를 확인한다.

## R7433 언어별 네 곳을 보장하자 Gemma의 한국어 손실이 회복됐다

[실험 기록](experience-trust-followup.md#r7433-언어별-네-곳을-보장하자-gemma의-한국어-손실이-회복됐다)에서 입력과 검증 범위를 확인한다.

## R7434 언어별 배정 효과와 같은 언어 안에서의 선택 효과를 분리했다

[실험 기록](experience-trust-followup.md#r7434-언어별-배정-효과와-같은-언어-안에서의-선택-효과를-분리했다)에서 입력과 검증 범위를 확인한다.

## R7435 서로 다른 입력 세 개에서 익명 함수 두 가지를 실행했다

[실험 기록](experience-trust-followup.md#r7435-서로-다른-입력-세-개에서-익명-함수-두-가지를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7436 Qwen에서 과거 기록을 별도로 인코딩하고 새 입력에 적용했다

[실험 기록](experience-trust-followup.md#r7436-qwen에서-과거-기록을-별도로-인코딩하고-새-입력에-적용했다)에서 입력과 검증 범위를 확인한다.

## R7437 Gemma에서 같은 실행 기록과 새 입력을 적용했다

[실험 기록](experience-trust-followup.md#r7437-gemma에서-같은-실행-기록과-새-입력을-적용했다)에서 입력과 검증 범위를 확인한다.

## R7438 새 요청을 두 표시로 읽는 모든 후보와 대조의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7438-새-요청을-두-표시로-읽는-모든-후보와-대조의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7441 새 질문을 보기 전에 다시 실행할 과거 기록을 고르는 순위를 고정했다

[실험 기록](experience-trust-followup.md#r7441-새-질문을-보기-전에-다시-실행할-과거-기록을-고르는-순위를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7444 직접 계산이 일치하는 곳에서는 모델을 생략하는 결정을 고정했다

[실험 기록](experience-trust-followup.md#r7444-직접-계산이-일치하는-곳에서는-모델을-생략하는-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7439 이름을 모르는 함수의 새 결과에서 기록 두 건을 직접 계산한 쪽이 앞섰다

[실험 기록](experience-trust-followup.md#r7439-이름을-모르는-함수의-새-결과에서-기록-두-건을-직접-계산한-쪽이-앞섰다)에서 입력과 검증 범위를 확인한다.

## R7440 토큰 위치와 정정 복원부터 짝차이의 열 가지 검정까지 검산했다

[실험 기록](experience-trust-followup.md#r7440-토큰-위치와-정정-복원부터-짝차이의-열-가지-검정까지-검산했다)에서 입력과 검증 범위를 확인한다.

## R7442 재확인할 곳에 옛 오류가 더 많았지만 최종 정답률은 무작위보다 낮았다

[실험 기록](experience-trust-followup.md#r7442-재확인할-곳에-옛-오류가-더-많았지만-최종-정답률은-무작위보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7443 다른 세 곳의 순위와 동률을 조건부 정수 계산으로 검산했다

[실험 기록](experience-trust-followup.md#r7443-다른-세-곳의-순위와-동률을-조건부-정수-계산으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7445 두 관계가 같은 답을 지지하지 않는 경우만 모델에 맡겨도 직접 계산을 이기지 못했다

[실험 기록](experience-trust-followup.md#r7445-두-관계가-같은-답을-지지하지-않는-경우만-모델에-맡겨도-직접-계산을-이기지-못했다)에서 입력과 검증 범위를 확인한다.

## R7446 기록별 유사도 차이부터 분기 비용과 이득 및 손실을 다시 계산했다

[실험 기록](experience-trust-followup.md#r7446-기록별-유사도-차이부터-분기-비용과-이득-및-손실을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R7447 기존 32쌍을 학습 전용으로 두고 32쌍의 다른 연산을 실행했다

[실험 기록](experience-trust-followup.md#r7447-기존-32쌍을-학습-전용으로-두고-32쌍의-다른-연산을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7448 Qwen의 동결 블록에 연결한 모듈과 외부 판독을 각각 학습했다

[실험 기록](experience-trust-followup.md#r7448-qwen의-동결-블록에-연결한-모듈과-외부-판독을-각각-학습했다)에서 입력과 검증 범위를 확인한다.

## R7449 Gemma에서 마지막 위치의 상태를 수집해 같은 세 학습을 마쳤다

[실험 기록](experience-trust-followup.md#r7449-gemma에서-마지막-위치의-상태를-수집해-같은-세-학습을-마쳤다)에서 입력과 검증 범위를 확인한다.

## R7450 두 모델에서 열세 가지 판독과 실제 개입 검사를 고정했다

[실험 기록](experience-trust-followup.md#r7450-두-모델에서-열세-가지-판독과-실제-개입-검사를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7453 과거를 가릴 때 답이 변하는지와 재실행 전 판독을 고정했다

[실험 기록](experience-trust-followup.md#r7453-과거를-가릴-때-답이-변하는지와-재실행-전-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7451 새 함수에서 학습형 내부 결합은 86개와 90개를 맞혔다

[실험 기록](experience-trust-followup.md#r7451-새-함수에서-학습형-내부-결합은-86개와-90개를-맞혔다)에서 입력과 검증 범위를 확인한다.

## R7452 원본에서 열 비교와 공통 연산 세 쌍의 묶음 민감도를 검산했다

[실험 기록](experience-trust-followup.md#r7452-원본에서-열-비교와-공통-연산-세-쌍의-묶음-민감도를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7454 과거를 빼면 답이 바뀌는 입력부터 재실행하자 두 내부 판독의 정답률이 올랐다

[실험 기록](experience-trust-followup.md#r7454-과거를-빼면-답이-바뀌는-입력부터-재실행하자-두-내부-판독의-정답률이-올랐다)에서 입력과 검증 범위를 확인한다.

## R7455 오류를 찾은 횟수와 최종 판단을 고친 효과가 달랐다

[실험 기록](experience-trust-followup.md#r7455-오류를-찾은-횟수와-최종-판단을-고친-효과가-달랐다)에서 입력과 검증 범위를 확인한다.

## R7456 재실행 대상은 그대로 두고 응답의 세 가지 발생 방식을 고정했다

[실험 기록](experience-trust-followup.md#r7456-재실행-대상은-그대로-두고-응답의-세-가지-발생-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7457 옛 기록이 정확할수록 불안정한 재확인의 손실이 드러났다

[실험 기록](experience-trust-followup.md#r7457-옛-기록이-정확할수록-불안정한-재확인의-손실이-드러났다)에서 입력과 검증 범위를 확인한다.

## R7458 복제 없는 재실행의 손익 경계를 두 방식으로 검산했다

[실험 기록](experience-trust-followup.md#r7458-복제-없는-재실행의-손익-경계를-두-방식으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7459 이전 예측을 제외하고 두 어댑터의 가중치와 원래 실행 기록을 분리했다

[실험 기록](experience-trust-followup.md#r7459-이전-예측을-제외하고-두-어댑터의-가중치와-원래-실행-기록을-분리했다)에서 입력과 검증 범위를 확인한다.

## R7460 Qwen에서 한 번의 전진 안에서 학습된 기록을 읽었다

[실험 기록](experience-trust-followup.md#r7460-qwen에서-한-번의-전진-안에서-학습된-기록을-읽었다)에서 입력과 검증 범위를 확인한다.

## R7461 Gemma에서 같은 기록의 교체와 삭제 및 복구를 실행했다

[실험 기록](experience-trust-followup.md#r7461-gemma에서-같은-기록의-교체와-삭제-및-복구를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7462 저장된 네 경로와 실제 한 번의 전진에서 모든 표시 쌍의 선택이 일치했다

[실험 기록](experience-trust-followup.md#r7462-저장된-네-경로와-실제-한-번의-전진에서-모든-표시-쌍의-선택이-일치했다)에서 입력과 검증 범위를 확인한다.

## R7463 두 출처가 모두 등장하는 한영 지시문을 고정했다

[실험 기록](experience-trust-followup.md#r7463-두-출처가-모두-등장하는-한영-지시문을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7469 함수와 전표의 이름만 바꾸는 반증 자료를 고정했다

[실험 기록](experience-trust-followup.md#r7469-함수와-전표의-이름만-바꾸는-반증-자료를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7464 Qwen에서 표시 4,096개의 편집 전 상태와 두 세계를 저장했다

[실험 기록](experience-trust-followup.md#r7464-qwen에서-표시-4096개의-편집-전-상태와-두-세계를-저장했다)에서 입력과 검증 범위를 확인한다.

## R7465 Gemma에서 같은 출처 판단 과제를 기록했다

[실험 기록](experience-trust-followup.md#r7465-gemma에서-같은-출처-판단-과제를-기록했다)에서 입력과 검증 범위를 확인한다.

## R7466 어느 결과를 쓸지 정하는 가중치와 여덟 가지 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7466-어느-결과를-쓸지-정하는-가중치와-여덟-가지-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7467 Qwen은 85.16%, Gemma는 62.11%의 질문에서 필요한 출처를 골랐다

[실험 기록](experience-trust-followup.md#r7467-qwen은-8516-gemma는-6211의-질문에서-필요한-출처를-골랐다)에서 입력과 검증 범위를 확인한다.

## R7468 두 계산 순서에서 출처 판단과 여덟 방식의 답을 검산했다

[실험 기록](experience-trust-followup.md#r7468-두-계산-순서에서-출처-판단과-여덟-방식의-답을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7470 Qwen에서 헤더 두 토큰을 맞바꿔 512개 표시를 실행했다

[실험 기록](experience-trust-followup.md#r7470-qwen에서-헤더-두-토큰을-맞바꿔-512개-표시를-실행했다)에서 입력과 검증 범위를 확인한다.

## R7471 Gemma에서 같은 이름 교환과 출처 질문을 실행했다

[실험 기록](experience-trust-followup.md#r7471-gemma에서-같은-이름-교환과-출처-질문을-실행했다)에서 입력과 검증 범위를 확인한다.

## R7472 출처 연결을 명시하는 두 가지 방법을 포함해 예측을 고정했다

[실험 기록](experience-trust-followup.md#r7472-출처-연결을-명시하는-두-가지-방법을-포함해-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7473 출처를 따로 묻고 이름을 연결하면 두 배정에서 Qwen 16문장과 Gemma 13문장을 맞혔다

[실험 기록](experience-trust-followup.md#r7473-출처를-따로-묻고-이름을-연결하면-두-배정에서-qwen-16문장과-gemma-13문장을-맞혔다)에서 입력과 검증 범위를 확인한다.

## R7474 출처 교환 전후에 같은 요청이 맞았는지 독립 계산했다

[실험 기록](experience-trust-followup.md#r7474-출처-교환-전후에-같은-요청이-맞았는지-독립-계산했다)에서 입력과 검증 범위를 확인한다.

## R7475 별도 역할 질문과 거리 가중치 제한을 새 자료에서 시험한다

[실험 기록](experience-trust-followup.md#r7475-별도-역할-질문과-거리-가중치-제한을-새-자료에서-시험한다)에서 입력과 검증 범위를 확인한다.

## R7476 Qwen에서 20,624개 매개변수의 내부·외부 모듈을 각각 학습했다

[실험 기록](experience-trust-followup.md#r7476-qwen에서-20624개-매개변수의-내부외부-모듈을-각각-학습했다)에서 입력과 검증 범위를 확인한다.

## R7477 Gemma의 내부·외부 모듈은 각각 25,232개 매개변수를 사용했다

[실험 기록](experience-trust-followup.md#r7477-gemma의-내부외부-모듈은-각각-25232개-매개변수를-사용했다)에서 입력과 검증 범위를 확인한다.

## R7478 두 출처 질문의 예측과 16가지 응답 방식을 고정했다

[실험 기록](experience-trust-followup.md#r7478-두-출처-질문의-예측과-16가지-응답-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7481 계측용 요청마다 실제 관측한 과거 두 건만 남겼다

[실험 기록](experience-trust-followup.md#r7481-계측용-요청마다-실제-관측한-과거-두-건만-남겼다)에서 입력과 검증 범위를 확인한다.

## R7479 새 지시와 이름에서는 두 모델 모두 출처·기억 채택선에 못 미쳤다

[실험 기록](experience-trust-followup.md#r7479-새-지시와-이름에서는-두-모델-모두-출처기억-채택선에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R7480 16개 문체별 부호 반전 65,536가지를 별도로 검산했다

[실험 기록](experience-trust-followup.md#r7480-16개-문체별-부호-반전-65536가지를-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7485 기억을 차단했을 때의 보기 선호를 빼고 새 결정을 고정했다

[실험 기록](experience-trust-followup.md#r7485-기억을-차단했을-때의-보기-선호를-빼고-새-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7482 Qwen 선택 판독이 32건에서 기록을 열네 번 읽었다

[실험 기록](experience-trust-followup.md#r7482-qwen-선택-판독이-32건에서-기록을-열네-번-읽었다)에서 입력과 검증 범위를 확인한다.

## R7483 Gemma의 선택 판독에서는 절반인 16건이 기록을 읽었다

[실험 기록](experience-trust-followup.md#r7483-gemma의-선택-판독에서는-절반인-16건이-기록을-읽었다)에서 입력과 검증 범위를 확인한다.

## R7484 표시 두 개씩 다시 실행한 결과 두 출처 질문과 일곱 경로의 선택이 모두 일치했다

[실험 기록](experience-trust-followup.md#r7484-표시-두-개씩-다시-실행한-결과-두-출처-질문과-일곱-경로의-선택이-모두-일치했다)에서 입력과 검증 범위를 확인한다.

## R7486 기억이 움직인 점수 차로 읽자 두 모델 모두 함수 요청에서 70.31%로 회복했다

[실험 기록](experience-trust-followup.md#r7486-기억이-움직인-점수-차로-읽자-두-모델-모두-함수-요청에서-7031로-회복했다)에서 입력과 검증 범위를 확인한다.

## R7487 선택 불일치는 두 보기가 동일한 특징으로 표현된 두 쌍에서만 발생했다

[실험 기록](experience-trust-followup.md#r7487-선택-불일치는-두-보기가-동일한-특징으로-표현된-두-쌍에서만-발생했다)에서 입력과 검증 범위를 확인한다.

## R7488 위치 과제 16쌍과 그 밖의 16쌍을 고정했다

[실험 기록](experience-trust-followup.md#r7488-위치-과제-16쌍과-그-밖의-16쌍을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7489 Qwen에서 위치와 배율을 분리한 네 모듈을 학습했다

[실험 기록](experience-trust-followup.md#r7489-qwen에서-위치와-배율을-분리한-네-모듈을-학습했다)에서 입력과 검증 범위를 확인한다.

## R7490 Gemma에서 같은 표시와 개입 조건을 기록했다

[실험 기록](experience-trust-followup.md#r7490-gemma에서-같은-표시와-개입-조건을-기록했다)에서 입력과 검증 범위를 확인한다.

## R7491 두 가지 표시 순서와 16개 경로를 정답 대조 전에 고정했다

[실험 기록](experience-trust-followup.md#r7491-두-가지-표시-순서와-16개-경로를-정답-대조-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R7494 정답 없이 볼 수 있는 두 기록의 모든 조합에서 출처 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7494-정답-없이-볼-수-있는-두-기록의-모든-조합에서-출처-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7497 두 표시의 개별 부호와 쓰기 전후 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7497-두-표시의-개별-부호와-쓰기-전후-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7500 한 도구에서 두 기록이 함께 틀릴 수 있는 범위의 양 끝을 고정했다

[실험 기록](experience-trust-followup.md#r7500-한-도구에서-두-기록이-함께-틀릴-수-있는-범위의-양-끝을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7492 위치 문제에서 내부 판독은 12.50%p, 직접 계산은 21.88%p 올랐으나 채택 기준을 통과하지 못했다

[실험 기록](experience-trust-followup.md#r7492-위치-문제에서-내부-판독은-1250p-직접-계산은-2188p-올랐으나-채택-기준을-통과하지-못했다)에서 입력과 검증 범위를 확인한다.

## R7493 두 표시와 순서 교환, 복원, 배율 대조, 보정 검정을 독립 검산했다

[실험 기록](experience-trust-followup.md#r7493-두-표시와-순서-교환-복원-배율-대조-보정-검정을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R7495 점검한 도구와 신뢰도가 비슷하면 두 내부 판독에서 0.52%p 개선되고 뒤집히면 1.81%p 내려갔다

[실험 기록](experience-trust-followup.md#r7495-점검한-도구와-신뢰도가-비슷하면-두-내부-판독에서-052p-개선되고-뒤집히면-181p-내려갔다)에서 입력과 검증 범위를 확인한다.

## R7496 여덟 번 재검사할 때의 256가지 결과와 출처 선택을 직접 열거했다

[실험 기록](experience-trust-followup.md#r7496-여덟-번-재검사할-때의-256가지-결과와-출처-선택을-직접-열거했다)에서 입력과 검증 범위를 확인한다.

## R7498 쓰기 직전과 내부 변화량의 선택은 두 모델 모두 1,024건 전부 일치했다

[실험 기록](experience-trust-followup.md#r7498-쓰기-직전과-내부-변화량의-선택은-두-모델-모두-1024건-전부-일치했다)에서 입력과 검증 범위를 확인한다.

## R7499 부호의 일치와 출처 차단으로 각각 1,007건과 1,008건의 동일 선택을 설명했다

[실험 기록](experience-trust-followup.md#r7499-부호의-일치와-출처-차단으로-각각-1007건과-1008건의-동일-선택을-설명했다)에서 입력과 검증 범위를 확인한다.

## R7501 두 기록이 함께 틀릴 수 있는 범위 전체에서도 유지 이득은 1%p보다 작았다

[실험 기록](experience-trust-followup.md#r7501-두-기록이-함께-틀릴-수-있는-범위-전체에서도-유지-이득은-1p보다-작았다)에서 입력과 검증 범위를 확인한다.

## R7502 공동 오류의 영향을 대상과 재검사 도구로 나누어 검산했다

[실험 기록](experience-trust-followup.md#r7502-공동-오류의-영향을-대상과-재검사-도구로-나누어-검산했다)에서 입력과 검증 범위를 확인한다.

## R7503 새 연산 32쌍과 이름 64개, 한국어·영어 지시문 16종을 고정했다

[실험 기록](experience-trust-followup.md#r7503-새-연산-32쌍과-이름-64개-한국어영어-지시문-16종을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7504 Qwen 네 방향과 세 대조의 학습 및 실행 원본을 보존했다

[실험 기록](experience-trust-followup.md#r7504-qwen-네-방향과-세-대조의-학습-및-실행-원본을-보존했다)에서 입력과 검증 범위를 확인한다.

## R7505 Gemma에서 같은 실험과 토큰 균형 검사를 마쳤다

[실험 기록](experience-trust-followup.md#r7505-gemma에서-같은-실험과-토큰-균형-검사를-마쳤다)에서 입력과 검증 범위를 확인한다.

## R7506 출처 판정 네 방식과 답변 열여섯 경로를 고정했다

[실험 기록](experience-trust-followup.md#r7506-출처-판정-네-방식과-답변-열여섯-경로를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7509 두 도구 중 한 곳의 과거를 재검사하는 다섯 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7509-두-도구-중-한-곳의-과거를-재검사하는-다섯-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7512 후속 비교를 위해 여섯 가지 쓰기 효과를 고정했다

[실험 기록](experience-trust-followup.md#r7512-후속-비교를-위해-여섯-가지-쓰기-효과를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7507 함수 조건에서 네 방향은 단일 방향보다 양쪽 16점씩 높았지만 출처 선택을 포함해 모든 대조를 넘지 못했다

[실험 기록](experience-trust-followup.md#r7507-함수-조건에서-네-방향은-단일-방향보다-양쪽-16점씩-높았지만-출처-선택을-포함해-모든-대조를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7508 헤더를 다시 해석해 출처와 모든 선택을 재구성하고 양측 검정을 검산했다

[실험 기록](experience-trust-followup.md#r7508-헤더를-다시-해석해-출처와-모든-선택을-재구성하고-양측-검정을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7510 모델의 두 답이 충돌한 곳부터 확인하면 무작위보다 평균 0.89%p와 0.62%p 개선됐다

[실험 기록](experience-trust-followup.md#r7510-모델의-두-답이-충돌한-곳부터-확인하면-무작위보다-평균-089p와-062p-개선됐다)에서 입력과 검증 범위를 확인한다.

## R7511 두 도구의 숨은 규칙과 네 오류 비트를 모두 열거해 재검증의 가치를 확인했다

[실험 기록](experience-trust-followup.md#r7511-두-도구의-숨은-규칙과-네-오류-비트를-모두-열거해-재검증의-가치를-확인했다)에서 입력과 검증 범위를 확인한다.

## R7513 내부에서 함께 쓴 답은 두 개입 효과를 각각 구해 더한 답과 512건 전부 일치했다

[실험 기록](experience-trust-followup.md#r7513-내부에서-함께-쓴-답은-두-개입-효과를-각각-구해-더한-답과-512건-전부-일치했다)에서 입력과 검증 범위를 확인한다.

## R7514 두 표시에서 네 개의 로짓 차를 독립적으로 복원해 검산했다

[실험 기록](experience-trust-followup.md#r7514-두-표시에서-네-개의-로짓-차를-독립적으로-복원해-검산했다)에서 입력과 검증 범위를 확인한다.

## R7515 동일 전표 복사와 이름 언급 위치를 고정했다

[실험 기록](experience-trust-followup.md#r7515-동일-전표-복사와-이름-언급-위치를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7516 복사 조건을 같게 하면 내부 판독은 752점과 704점이다. 전표만 복사해도 768점이었다

[실험 기록](experience-trust-followup.md#r7516-복사-조건을-같게-하면-내부-판독은-752점과-704점이다-전표만-복사해도-768점이었다)에서 입력과 검증 범위를 확인한다.

## R7517 같은 출처 판단을 바꿀 때 얻을 수 있는 이득을 네 정보 조건에서 검산했다

[실험 기록](experience-trust-followup.md#r7517-같은-출처-판단을-바꿀-때-얻을-수-있는-이득을-네-정보-조건에서-검산했다)에서 입력과 검증 범위를 확인한다.

## R7518 이전 문장에서 맞춘 출처 신뢰도에 따라 경험을 보류하는 선택을 고정했다

[실험 기록](experience-trust-followup.md#r7518-이전-문장에서-맞춘-출처-신뢰도에-따라-경험을-보류하는-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7519 Qwen은 신뢰도 기준으로 전표 복사보다 24점 개선됐고 Gemma는 단 한 번 기록을 사용했다

[실험 기록](experience-trust-followup.md#r7519-qwen은-신뢰도-기준으로-전표-복사보다-24점-개선됐고-gemma는-단-한-번-기록을-사용했다)에서 입력과 검증 범위를 확인한다.

## R7520 다른 방법으로 신뢰도 계수를 구해 선택과 각 언어의 점수를 확인했다

[실험 기록](experience-trust-followup.md#r7520-다른-방법으로-신뢰도-계수를-구해-선택과-각-언어의-점수를-확인했다)에서 입력과 검증 범위를 확인한다.

## R7521 다섯 묶음과 겹치지 않는 연산과 고정 가중치

[실험 기록](experience-trust-followup.md#r7521-다섯-묶음과-겹치지-않는-연산과-고정-가중치)에서 입력과 검증 범위를 확인한다.

## R7522 Qwen의 가중치 고정 실행

[실험 기록](experience-trust-followup.md#r7522-qwen의-가중치-고정-실행)에서 입력과 검증 범위를 확인한다.

## R7523 Gemma의 가중치 고정 실행

[실험 기록](experience-trust-followup.md#r7523-gemma의-가중치-고정-실행)에서 입력과 검증 범위를 확인한다.

## R7524 고정 신뢰도와 판독의 선택을 보존

[실험 기록](experience-trust-followup.md#r7524-고정-신뢰도와-판독의-선택을-보존)에서 입력과 검증 범위를 확인한다.

## R7527 판독 크기에 따른 답의 신뢰도 추정

[실험 기록](experience-trust-followup.md#r7527-판독-크기에-따른-답의-신뢰도-추정)에서 입력과 검증 범위를 확인한다.

## R7525 기억 사용 조건의 개선은 재현되지 않았다

[실험 기록](experience-trust-followup.md#r7525-기억-사용-조건의-개선은-재현되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7526 새 문체 16개 단위로 원본부터 다시 계산

[실험 기록](experience-trust-followup.md#r7526-새-문체-16개-단위로-원본부터-다시-계산)에서 입력과 검증 범위를 확인한다.

## R7528 기억 판독의 신뢰도를 따로 반영해도 1점 개선

[실험 기록](experience-trust-followup.md#r7528-기억-판독의-신뢰도를-따로-반영해도-1점-개선)에서 입력과 검증 범위를 확인한다.

## R7529 이전 판독의 구간부터 정정 후 선택까지 대조

[실험 기록](experience-trust-followup.md#r7529-이전-판독의-구간부터-정정-후-선택까지-대조)에서 입력과 검증 범위를 확인한다.

## R7530 한 번의 반복 실행 대상을 두 기록에서 고른다

[실험 기록](experience-trust-followup.md#r7530-한-번의-반복-실행-대상을-두-기록에서-고른다)에서 입력과 검증 범위를 확인한다.

## R7531 큰 영향을 준 기록부터 확인하면 무작위보다 나았지만 직접 계산이 더 나았다

[실험 기록](experience-trust-followup.md#r7531-큰-영향을-준-기록부터-확인하면-무작위보다-나았지만-직접-계산이-더-나았다)에서 입력과 검증 범위를 확인한다.

## R7532 재확인 효과를 가능한 관측과 오류별로 재집계

[실험 기록](experience-trust-followup.md#r7532-재확인-효과를-가능한-관측과-오류별로-재집계)에서 입력과 검증 범위를 확인한다.

## R7533 현재 결합 판독을 유지하는 선택 규칙의 범위 고정

[실험 기록](experience-trust-followup.md#r7533-현재-결합-판독을-유지하는-선택-규칙의-범위-고정)에서 입력과 검증 범위를 확인한다.

## R7534 고정된 직접 대조에 대한 2%p 상한 예측은 Gemma에서만 맞았다

[실험 기록](experience-trust-followup.md#r7534-고정된-직접-대조에-대한-2p-상한-예측은-gemma에서만-맞았다)에서 입력과 검증 범위를 확인한다.

## R7535 숨은 오류와 반복 응답을 먼저 합산해 상한 검산

[실험 기록](experience-trust-followup.md#r7535-숨은-오류와-반복-응답을-먼저-합산해-상한-검산)에서 입력과 검증 범위를 확인한다.

## R7536 새 연산 32쌍과 두 번의 내부 계산 준비

[실험 기록](experience-trust-followup.md#r7536-새-연산-32쌍과-두-번의-내부-계산-준비)에서 입력과 검증 범위를 확인한다.

## R7537 Qwen의 경험 반응 학습과 개입

[실험 기록](experience-trust-followup.md#r7537-qwen의-경험-반응-학습과-개입)에서 입력과 검증 범위를 확인한다.

## R7538 Gemma의 경험 반응 학습과 개입

[실험 기록](experience-trust-followup.md#r7538-gemma의-경험-반응-학습과-개입)에서 입력과 검증 범위를 확인한다.

## R7539 모든 경로의 결합과 복원 확인

[실험 기록](experience-trust-followup.md#r7539-모든-경로의-결합과-복원-확인)에서 입력과 검증 범위를 확인한다.

## R7542 두 기록이 같은 방향을 지지하면 재실행 생략

[실험 기록](experience-trust-followup.md#r7542-두-기록이-같은-방향을-지지하면-재실행-생략)에서 입력과 검증 범위를 확인한다.

## R7545 시간 순서는 달라도 두 특징은 동일했다

[실험 기록](experience-trust-followup.md#r7545-시간-순서는-달라도-두-특징은-동일했다)에서 입력과 검증 범위를 확인한다.

## R7540 두 번째 계산이 정상 기록에서 바꾼 선택은 0건과 4건이었다

[실험 기록](experience-trust-followup.md#r7540-두-번째-계산이-정상-기록에서-바꾼-선택은-0건과-4건이었다)에서 입력과 검증 범위를 확인한다.

## R7541 표시 두 개에서 모든 경로와 비교를 재구성

[실험 기록](experience-trust-followup.md#r7541-표시-두-개에서-모든-경로와-비교를-재구성)에서 입력과 검증 범위를 확인한다.

## R7543 동의한 기록을 재실행하지 않아 추가 호출의 절반 이상을 절약했다

[실험 기록](experience-trust-followup.md#r7543-동의한-기록을-재실행하지-않아-추가-호출의-절반-이상을-절약했다)에서 입력과 검증 범위를 확인한다.

## R7544 같은 호출 비율을 언어와 환경에 맞춰 검산

[실험 기록](experience-trust-followup.md#r7544-같은-호출-비율을-언어와-환경에-맞춰-검산)에서 입력과 검증 범위를 확인한다.

## R7546 기록 두 개가 충돌할 때 오래된 값을 빼는 방식은 최신만 쓰는 경우에 미달했다

[실험 기록](experience-trust-followup.md#r7546-기록-두-개가-충돌할-때-오래된-값을-빼는-방식은-최신만-쓰는-경우에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7547 시간 반전과 정답 여집합으로 계산 확인

[실험 기록](experience-trust-followup.md#r7547-시간-반전과-정답-여집합으로-계산-확인)에서 입력과 검증 범위를 확인한다.

## R7548 관계 점수가 정확히 0인 경우만 배율 차이를 허용한다

[실험 기록](experience-trust-followup.md#r7548-관계-점수가-정확히-0인-경우만-배율-차이를-허용한다)에서 입력과 검증 범위를 확인한다.

## R7549 정상 기록에서는 경험에 따른 관계 배율을 상수로 바꿔도 동일하다

[실험 기록](experience-trust-followup.md#r7549-정상-기록에서는-경험에-따른-관계-배율을-상수로-바꿔도-동일하다)에서 입력과 검증 범위를 확인한다.

## R7550 배율과 유효한 관계 점수를 항별로 다시 대조

[실험 기록](experience-trust-followup.md#r7550-배율과-유효한-관계-점수를-항별로-다시-대조)에서 입력과 검증 범위를 확인한다.

## R7551 중심화한 관계 배율과 새로운 한영 패널

[실험 기록](experience-trust-followup.md#r7551-중심화한-관계-배율과-새로운-한영-패널)에서 입력과 검증 범위를 확인한다.

## R7552 Qwen의 두 단계 내부 계산과 전체 순전파

[실험 기록](experience-trust-followup.md#r7552-qwen의-두-단계-내부-계산과-전체-순전파)에서 입력과 검증 범위를 확인한다.

## R7553 Gemma의 두 단계 내부 계산과 전체 순전파

[실험 기록](experience-trust-followup.md#r7553-gemma의-두-단계-내부-계산과-전체-순전파)에서 입력과 검증 범위를 확인한다.

## R7554 훈련 배율 평균을 고정한 대조와 예측 저장

[실험 기록](experience-trust-followup.md#r7554-훈련-배율-평균을-고정한-대조와-예측-저장)에서 입력과 검증 범위를 확인한다.

## R7557 재확인한 입력을 표시하고 우선순위 고정

[실험 기록](experience-trust-followup.md#r7557-재확인한-입력을-표시하고-우선순위-고정)에서 입력과 검증 범위를 확인한다.

## R7560 과거 피드백 가중치와 생략 정책을 그대로 적용

[실험 기록](experience-trust-followup.md#r7560-과거-피드백-가중치와-생략-정책을-그대로-적용)에서 입력과 검증 범위를 확인한다.

## R7555 중심화는 배율 포화를 해소했으나 고정 평균보다 낮았다

[실험 기록](experience-trust-followup.md#r7555-중심화는-배율-포화를-해소했으나-고정-평균보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7556 원본 배열에서 전체 순전파와 선택을 다시 계산

[실험 기록](experience-trust-followup.md#r7556-원본-배열에서-전체-순전파와-선택을-다시-계산)에서 입력과 검증 범위를 확인한다.

## R7558 재실행 결과가 같을 때만 우대하는 정책도 미달

[실험 기록](experience-trust-followup.md#r7558-재실행-결과가-같을-때만-우대하는-정책도-미달)에서 입력과 검증 범위를 확인한다.

## R7559 응답 재사용을 포함한 정책 일곱 개 검산

[실험 기록](experience-trust-followup.md#r7559-응답-재사용을-포함한-정책-일곱-개-검산)에서 입력과 검증 범위를 확인한다.

## R7561 이전 피드백의 재실행 절약이 새 연산에서 재현됐다

[실험 기록](experience-trust-followup.md#r7561-이전-피드백의-재실행-절약이-새-연산에서-재현됐다)에서 입력과 검증 범위를 확인한다.

## R7562 이전 검산 코드를 이용해 호출과 정확도 다시 계산

[실험 기록](experience-trust-followup.md#r7562-이전-검산-코드를-이용해-호출과-정확도-다시-계산)에서 입력과 검증 범위를 확인한다.

## R7563 두 패널의 재확인 선택과 단독 경험 복원

[실험 기록](experience-trust-followup.md#r7563-두-패널의-재확인-선택과-단독-경험-복원)에서 입력과 검증 범위를 확인한다.

## R7564 확인을 아예 생략하는 대조와의 차이는 자료에 따라 컸다

[실험 기록](experience-trust-followup.md#r7564-확인을-아예-생략하는-대조와의-차이는-자료에-따라-컸다)에서 입력과 검증 범위를 확인한다.

## R7565 두 응답 끝점과 여덟 검정 독립 대조

[실험 기록](experience-trust-followup.md#r7565-두-응답-끝점과-여덟-검정-독립-대조)에서 입력과 검증 범위를 확인한다.

## R7566 세 편집 벡터의 가중합과 새 시험 자료

[실험 기록](experience-trust-followup.md#r7566-세-편집-벡터의-가중합과-새-시험-자료)에서 입력과 검증 범위를 확인한다.

## R7567 Qwen의 내부 선택기 네 경로

[실험 기록](experience-trust-followup.md#r7567-qwen의-내부-선택기-네-경로)에서 입력과 검증 범위를 확인한다.

## R7568 Gemma의 내부 선택기 네 경로

[실험 기록](experience-trust-followup.md#r7568-gemma의-내부-선택기-네-경로)에서 입력과 검증 범위를 확인한다.

## R7569 관측만으로 고정한 예측과 CPU 비중 재계산

[실험 기록](experience-trust-followup.md#r7569-관측만으로-고정한-예측과-cpu-비중-재계산)에서 입력과 검증 범위를 확인한다.

## R7572 여덟 점검으로 만든 출처별 표시와 대조 고정

[실험 기록](experience-trust-followup.md#r7572-여덟-점검으로-만든-출처별-표시와-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7575 과거와 최근 점검을 조건으로 하는 225개 결정

[실험 기록](experience-trust-followup.md#r7575-과거와-최근-점검을-조건으로-하는-225개-결정)에서 입력과 검증 범위를 확인한다.

## R7570 질문별 비중은 고정 평균을 앞섰지만 직접 계산에 뒤졌다

[실험 기록](experience-trust-followup.md#r7570-질문별-비중은-고정-평균을-앞섰지만-직접-계산에-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R7571 균등 오류 가정이 충돌 판단을 가리는 조건 확인

[실험 기록](experience-trust-followup.md#r7571-균등-오류-가정이-충돌-판단을-가리는-조건-확인)에서 입력과 검증 범위를 확인한다.

## R7573 점검 표시의 전체 효과와 충돌 때의 효과가 달랐다

[실험 기록](experience-trust-followup.md#r7573-점검-표시의-전체-효과와-충돌-때의-효과가-달랐다)에서 입력과 검증 범위를 확인한다.

## R7574 점검 불일치 여덟 건의 모든 조합 재계산

[실험 기록](experience-trust-followup.md#r7574-점검-불일치-여덟-건의-모든-조합-재계산)에서 입력과 검증 범위를 확인한다.

## R7576 최근 점검을 반영해도 전체 우위에는 미달했다

[실험 기록](experience-trust-followup.md#r7576-최근-점검을-반영해도-전체-우위에는-미달했다)에서 입력과 검증 범위를 확인한다.

## R7577 최근 점검을 합친 12개 오류 비트와 32회 순환 검산

[실험 기록](experience-trust-followup.md#r7577-최근-점검을-합친-12개-오류-비트와-32회-순환-검산)에서 입력과 검증 범위를 확인한다.

## R7578 단독 경로의 예측이 반대일 때만 우대 표시 전달

[실험 기록](experience-trust-followup.md#r7578-단독-경로의-예측이-반대일-때만-우대-표시-전달)에서 입력과 검증 범위를 확인한다.

## R7579 우대하는 쪽의 정보보다 표시 자체의 영향이 컸다

[실험 기록](experience-trust-followup.md#r7579-우대하는-쪽의-정보보다-표시-자체의-영향이-컸다)에서 입력과 검증 범위를 확인한다.

## R7580 같은 관측에서 뒤집은 표시와 원래 표시 검산

[실험 기록](experience-trust-followup.md#r7580-같은-관측에서-뒤집은-표시와-원래-표시-검산)에서 입력과 검증 범위를 확인한다.

## R7581 대칭 보정과 열 번째 시험 자료

[실험 기록](experience-trust-followup.md#r7581-대칭-보정과-열-번째-시험-자료)에서 입력과 검증 범위를 확인한다.

## R7582 Qwen의 대칭 편집과 일반 문장 주입 실행

[실험 기록](experience-trust-followup.md#r7582-qwen의-대칭-편집과-일반-문장-주입-실행)에서 입력과 검증 범위를 확인한다.

## R7583 Gemma의 대칭 편집과 일반 문장 주입 실행

[실험 기록](experience-trust-followup.md#r7583-gemma의-대칭-편집과-일반-문장-주입-실행)에서 입력과 검증 범위를 확인한다.

## R7584 세 가지 출처 표시에서 나온 답 고정

[실험 기록](experience-trust-followup.md#r7584-세-가지-출처-표시에서-나온-답-고정)에서 입력과 검증 범위를 확인한다.

## R7587 상한을 둔 편집의 네 판독 고정

[실험 기록](experience-trust-followup.md#r7587-상한을-둔-편집의-네-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7590 갱신에 쓸 신뢰도와 적용 조건 고정

[실험 기록](experience-trust-followup.md#r7590-갱신에-쓸-신뢰도와-적용-조건-고정)에서 입력과 검증 범위를 확인한다.

## R7585 편집은 대칭이지만 정답률은 대칭이 아니었다

[실험 기록](experience-trust-followup.md#r7585-편집은-대칭이지만-정답률은-대칭이-아니었다)에서 입력과 검증 범위를 확인한다.

## R7586 표시별 예측과 역전 보호 재계산

[실험 기록](experience-trust-followup.md#r7586-표시별-예측과-역전-보호-재계산)에서 입력과 검증 범위를 확인한다.

## R7588 편집을 줄이면 일반 문장의 교란과 도구 답변의 이득이 함께 줄었다

[실험 기록](experience-trust-followup.md#r7588-편집을-줄이면-일반-문장의-교란과-도구-답변의-이득이-함께-줄었다)에서 입력과 검증 범위를 확인한다.

## R7589 제한 비율과 분포 변화 검산

[실험 기록](experience-trust-followup.md#r7589-제한-비율과-분포-변화-검산)에서 입력과 검증 범위를 확인한다.

## R7591 새 점검은 역전 손실을 줄였지만 과거까지 쓴 이득은 불확실했다

[실험 기록](experience-trust-followup.md#r7591-새-점검은-역전-손실을-줄였지만-과거까지-쓴-이득은-불확실했다)에서 입력과 검증 범위를 확인한다.

## R7592 가능한 점검과 오류 패턴을 다시 열거했다

[실험 기록](experience-trust-followup.md#r7592-가능한-점검과-오류-패턴을-다시-열거했다)에서 입력과 검증 범위를 확인한다.

## R7593 세 표시와 기록 단독 읽기 두 가지를 고정했다

[실험 기록](experience-trust-followup.md#r7593-세-표시와-기록-단독-읽기-두-가지를-고정했다)에서 입력과 검증 범위를 확인한다.

## R7594 공통 규칙의 상한은 직접 계산에 미달했다

[실험 기록](experience-trust-followup.md#r7594-공통-규칙의-상한은-직접-계산에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7595 숨은 정답을 먼저 합산하는 상한 검산

[실험 기록](experience-trust-followup.md#r7595-숨은-정답을-먼저-합산하는-상한-검산)에서 입력과 검증 범위를 확인한다.

## R7596 열한 번째 시험 자료와 무관한 기억의 연결 조건 고정

[실험 기록](experience-trust-followup.md#r7596-열한-번째-시험-자료와-무관한-기억의-연결-조건-고정)에서 입력과 검증 범위를 확인한다.

## R7597 Qwen의 질문별 단독 편집과 무관한 기록 실험

[실험 기록](experience-trust-followup.md#r7597-qwen의-질문별-단독-편집과-무관한-기록-실험)에서 입력과 검증 범위를 확인한다.

## R7598 Gemma의 질문별 단독 편집과 무관한 기록 실험

[실험 기록](experience-trust-followup.md#r7598-gemma의-질문별-단독-편집과-무관한-기록-실험)에서 입력과 검증 범위를 확인한다.

## R7599 질문별 적합도와 신뢰도에 따른 선택 고정

[실험 기록](experience-trust-followup.md#r7599-질문별-적합도와-신뢰도에-따른-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7602 무관한 질문과 함수 요청에 대한 허용 여부 고정

[실험 기록](experience-trust-followup.md#r7602-무관한-질문과-함수-요청에-대한-허용-여부-고정)에서 입력과 검증 범위를 확인한다.

## R7605 다시 실행할 입력과 두 가지 응답 이후의 판독을 고정했다

[실험 기록](experience-trust-followup.md#r7605-다시-실행할-입력과-두-가지-응답-이후의-판독을-고정했다)에서 입력과 검증 범위를 확인한다.

## R7600 질문별 관련성으로 내부 점수는 올랐지만 직접 계산이 앞섰다

[실험 기록](experience-trust-followup.md#r7600-질문별-관련성으로-내부-점수는-올랐지만-직접-계산이-앞섰다)에서 입력과 검증 범위를 확인한다.

## R7601 관측과 두 표시에서 후보별 답과 비교 통계를 검산했다

[실험 기록](experience-trust-followup.md#r7601-관측과-두-표시에서-후보별-답과-비교-통계를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7603 일반 질문의 형식을 바꾸자 차단에 실패했다

[실험 기록](experience-trust-followup.md#r7603-일반-질문의-형식을-바꾸자-차단에-실패했다)에서 입력과 검증 범위를 확인한다.

## R7604 편집 전 상태와 차단된 표시의 최종 선택을 검산했다

[실험 기록](experience-trust-followup.md#r7604-편집-전-상태와-차단된-표시의-최종-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7606 오류를 많이 찾는 것과 정답을 늘리는 것은 달랐다

[실험 기록](experience-trust-followup.md#r7606-오류를-많이-찾는-것과-정답을-늘리는-것은-달랐다)에서 입력과 검증 범위를 확인한다.

## R7607 추가 호출 한 번의 입력과 결과를 따로 검산했다

[실험 기록](experience-trust-followup.md#r7607-추가-호출-한-번의-입력과-결과를-따로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7608 질문은 그대로 두고 붙이는 기록만 교환했다

[실험 기록](experience-trust-followup.md#r7608-질문은-그대로-두고-붙이는-기록만-교환했다)에서 입력과 검증 범위를 확인한다.

## R7609 자료형이 같은 오연결의 절반 이상을 통과시켰다

[실험 기록](experience-trust-followup.md#r7609-자료형이-같은-오연결의-절반-이상을-통과시켰다)에서 입력과 검증 범위를 확인한다.

## R7610 별도 특징 계산과 릿지 적합으로 연결 판정을 재현했다

[실험 기록](experience-trust-followup.md#r7610-별도-특징-계산과-릿지-적합으로-연결-판정을-재현했다)에서 입력과 검증 범위를 확인한다.

## R7611 동일 형식의 도구군과 두 기록의 내부 반응 비교 고정

[실험 기록](experience-trust-followup.md#r7611-동일-형식의-도구군과-두-기록의-내부-반응-비교-고정)에서 입력과 검증 범위를 확인한다.

## R7612 Qwen에서 두 기록의 마지막 블록 반응을 측정했다

[실험 기록](experience-trust-followup.md#r7612-qwen에서-두-기록의-마지막-블록-반응을-측정했다)에서 입력과 검증 범위를 확인한다.

## R7613 Gemma에서 같은 기록 조합을 반복했다

[실험 기록](experience-trust-followup.md#r7613-gemma에서-같은-기록-조합을-반복했다)에서 입력과 검증 범위를 확인한다.

## R7614 덜 닮은 기록을 고르는 규칙과 모든 편집 선택 고정

[실험 기록](experience-trust-followup.md#r7614-덜-닮은-기록을-고르는-규칙과-모든-편집-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7617 다음 호출의 조건과 다섯 가지 확인 방법 고정

[실험 기록](experience-trust-followup.md#r7617-다음-호출의-조건과-다섯-가지-확인-방법-고정)에서 입력과 검증 범위를 확인한다.

## R7620 보기 구분에 도움이 되는 입력의 선택 고정

[실험 기록](experience-trust-followup.md#r7620-보기-구분에-도움이-되는-입력의-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7615 실행 한 번의 효과와 내부 각도의 효과를 분리했다

[실험 기록](experience-trust-followup.md#r7615-실행-한-번의-효과와-내부-각도의-효과를-분리했다)에서 입력과 검증 범위를 확인한다.

## R7616 재실행한 응답으로 확인 위치와 열다섯 가지 판독을 검산했다

[실험 기록](experience-trust-followup.md#r7616-재실행한-응답으로-확인-위치와-열다섯-가지-판독을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7618 첫 불일치 뒤의 추가 확인은 원인 분류를 개선했지만 답변 보존 기준에서 탈락했다

[실험 기록](experience-trust-followup.md#r7618-첫-불일치-뒤의-추가-확인은-원인-분류를-개선했지만-답변-보존-기준에서-탈락했다)에서 입력과 검증 범위를 확인한다.

## R7619 호출 비용과 구별할 수 없는 관측의 질량을 검산했다

[실험 기록](experience-trust-followup.md#r7619-호출-비용과-구별할-수-없는-관측의-질량을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7621 두 보기를 잘 가르는 기록의 재실행은 각도 혼합과 벡터 대조를 넘지 못했다

[실험 기록](experience-trust-followup.md#r7621-두-보기를-잘-가르는-기록의-재실행은-각도-혼합과-벡터-대조를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7622 적합도 선택과 각도 혼합을 독립 검산했다

[실험 기록](experience-trust-followup.md#r7622-적합도-선택과-각도-혼합을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R7623 두 도구의 보기를 따로 뒤집는 독립 시험 고정

[실험 기록](experience-trust-followup.md#r7623-두-도구의-보기를-따로-뒤집는-독립-시험-고정)에서 입력과 검증 범위를 확인한다.

## R7624 Qwen 두 도구의 독립 쓰기와 결합 실행

[실험 기록](experience-trust-followup.md#r7624-qwen-두-도구의-독립-쓰기와-결합-실행)에서 입력과 검증 범위를 확인한다.

## R7625 Gemma 두 도구의 독립 쓰기와 결합 실행

[실험 기록](experience-trust-followup.md#r7625-gemma-두-도구의-독립-쓰기와-결합-실행)에서 입력과 검증 범위를 확인한다.

## R7626 네 세계의 편집과 대조 판독 고정

[실험 기록](experience-trust-followup.md#r7626-네-세계의-편집과-대조-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7629 이전 오류가 함께 일어나는지 보는 재검사 기준 고정

[실험 기록](experience-trust-followup.md#r7629-이전-오류가-함께-일어나는지-보는-재검사-기준-고정)에서 입력과 검증 범위를 확인한다.

## R7627 내부 결합은 단독 변화의 합보다 높았지만 직접 계산에 미달했다

[실험 기록](experience-trust-followup.md#r7627-내부-결합은-단독-변화의-합보다-높았지만-직접-계산에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7628 한쪽 기록만으로 답을 맞힐 수 없는 네 세계를 검산했다

[실험 기록](experience-trust-followup.md#r7628-한쪽-기록만으로-답을-맞힐-수-없는-네-세계를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7630 오류가 함께 일어나는지 관측해 점검을 배정하는 방법은 재시험 기준에 도달했다

[실험 기록](experience-trust-followup.md#r7630-오류가-함께-일어나는지-관측해-점검을-배정하는-방법은-재시험-기준에-도달했다)에서 입력과 검증 범위를 확인한다.

## R7631 과거와 현재 분포의 조합 아홉 개를 별도 공식으로 검산했다

[실험 기록](experience-trust-followup.md#r7631-과거와-현재-분포의-조합-아홉-개를-별도-공식으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7632 부호를 반전해 계산할 네 가지 내부 쓰기와 실제 실행 대조 고정

[실험 기록](experience-trust-followup.md#r7632-부호를-반전해-계산할-네-가지-내부-쓰기와-실제-실행-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7633 Qwen 네 방향 편집의 전체 실행과 재계산 대조

[실험 기록](experience-trust-followup.md#r7633-qwen-네-방향-편집의-전체-실행과-재계산-대조)에서 입력과 검증 범위를 확인한다.

## R7634 Gemma 네 방향 편집의 전체 실행과 재계산 대조

[실험 기록](experience-trust-followup.md#r7634-gemma-네-방향-편집의-전체-실행과-재계산-대조)에서 입력과 검증 범위를 확인한다.

## R7635 반대 부호를 사용한 내부 편집과 같은 벡터의 내적 대조 고정

[실험 기록](experience-trust-followup.md#r7635-반대-부호를-사용한-내부-편집과-같은-벡터의-내적-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7636 네 방향 결합은 Qwen에서 향상됐고 Gemma에서 하락했다

[실험 기록](experience-trust-followup.md#r7636-네-방향-결합은-qwen에서-향상됐고-gemma에서-하락했다)에서 입력과 검증 범위를 확인한다.

## R7637 부호 반전과 내적 판독을 별도로 검산했다

[실험 기록](experience-trust-followup.md#r7637-부호-반전과-내적-판독을-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7638 서로 다른 두 해석을 근거로 내부 계산을 선택하는 규칙 고정

[실험 기록](experience-trust-followup.md#r7638-서로-다른-두-해석을-근거로-내부-계산을-선택하는-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7639 해석이 엇갈릴 때만 내부 방식에 맡기면 직접 계산보다 낮았다

[실험 기록](experience-trust-followup.md#r7639-해석이-엇갈릴-때만-내부-방식에-맡기면-직접-계산보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7640 도구별 관측에서 내부 계산 선택과 조건별 점수를 복원했다

[실험 기록](experience-trust-followup.md#r7640-도구별-관측에서-내부-계산-선택과-조건별-점수를-복원했다)에서 입력과 검증 범위를 확인한다.

## R7641 도구별 결과를 따로 학습하는 새 시험 고정

[실험 기록](experience-trust-followup.md#r7641-도구별-결과를-따로-학습하는-새-시험-고정)에서 입력과 검증 범위를 확인한다.

## R7642 Qwen 도구별 보조 손실 실험 측정

[실험 기록](experience-trust-followup.md#r7642-qwen-도구별-보조-손실-실험-측정)에서 입력과 검증 범위를 확인한다.

## R7643 Gemma 도구별 보조 손실 실험 측정

[실험 기록](experience-trust-followup.md#r7643-gemma-도구별-보조-손실-실험-측정)에서 입력과 검증 범위를 확인한다.

## R7644 도구별 확률과 결합 판독 고정

[실험 기록](experience-trust-followup.md#r7644-도구별-확률과-결합-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7647 과거와 최근의 동시 오류를 함께 본 재확인 기준 고정

[실험 기록](experience-trust-followup.md#r7647-과거와-최근의-동시-오류를-함께-본-재확인-기준-고정)에서 입력과 검증 범위를 확인한다.

## R7645 도구별 보조 학습의 개선과 직접 계산 비교

[실험 기록](experience-trust-followup.md#r7645-도구별-보조-학습의-개선과-직접-계산-비교)에서 입력과 검증 범위를 확인한다.

## R7646 두 모델의 개별 확률과 결합 판독 검산

[실험 기록](experience-trust-followup.md#r7646-두-모델의-개별-확률과-결합-판독-검산)에서 입력과 검증 범위를 확인한다.

## R7648 현재와 과거의 오류 관련성이 다를 때의 복원

[실험 기록](experience-trust-followup.md#r7648-현재와-과거의-오류-관련성이-다를-때의-복원)에서 입력과 검증 범위를 확인한다.

## R7649 기록 복원과 판독 효과의 독립 검산

[실험 기록](experience-trust-followup.md#r7649-기록-복원과-판독-효과의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7650 두 시기 이력의 정보 가치와 환경별 손실 제약 고정

[실험 기록](experience-trust-followup.md#r7650-두-시기-이력의-정보-가치와-환경별-손실-제약-고정)에서 입력과 검증 범위를 확인한다.

## R7651 과거 추가 가치의 상한과 환경별 손실 제약

[실험 기록](experience-trust-followup.md#r7651-과거-추가-가치의-상한과-환경별-손실-제약)에서 입력과 검증 범위를 확인한다.

## R7652 이력별 최적값과 분산 오류 제약 검산

[실험 기록](experience-trust-followup.md#r7652-이력별-최적값과-분산-오류-제약-검산)에서 입력과 검증 범위를 확인한다.

## R7653 독립 오류에서 기준을 맞춘 추가 확인 정책 고정

[실험 기록](experience-trust-followup.md#r7653-독립-오류에서-기준을-맞춘-추가-확인-정책-고정)에서 입력과 검증 범위를 확인한다.

## R7654 미지의 동시 오류율에서 손실 없는 범위와 반례

[실험 기록](experience-trust-followup.md#r7654-미지의-동시-오류율에서-손실-없는-범위와-반례)에서 입력과 검증 범위를 확인한다.

## R7655 조건별 복원율과 단조성 독립 검산

[실험 기록](experience-trust-followup.md#r7655-조건별-복원율과-단조성-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7656 새 입력에서 수치 변화와 위치 관계를 함께 쓰는 어댑터 고정

[실험 기록](experience-trust-followup.md#r7656-새-입력에서-수치-변화와-위치-관계를-함께-쓰는-어댑터-고정)에서 입력과 검증 범위를 확인한다.

## R7657 Qwen 수치 기억의 독립 쓰기와 복원

[실험 기록](experience-trust-followup.md#r7657-qwen-수치-기억의-독립-쓰기와-복원)에서 입력과 검증 범위를 확인한다.

## R7658 Gemma 수치 기억의 독립 쓰기와 복원

[실험 기록](experience-trust-followup.md#r7658-gemma-수치-기억의-독립-쓰기와-복원)에서 입력과 검증 범위를 확인한다.

## R7659 열여덟 판독과 두 기억의 모든 교체 조합 고정

[실험 기록](experience-trust-followup.md#r7659-열여덟-판독과-두-기억의-모든-교체-조합-고정)에서 입력과 검증 범위를 확인한다.

## R7662 간이 재확인과 원래 경험이 다를 때 정밀 확인할 위치 고정

[실험 기록](experience-trust-followup.md#r7662-간이-재확인과-원래-경험이-다를-때-정밀-확인할-위치-고정)에서 입력과 검증 범위를 확인한다.

## R7665 같은 출처를 믿을지 반대 출처를 믿을지 결정하는 정책 고정

[실험 기록](experience-trust-followup.md#r7665-같은-출처를-믿을지-반대-출처를-믿을지-결정하는-정책-고정)에서 입력과 검증 범위를 확인한다.

## R7660 수치 관계 채널은 다음 시험에 남기고 내부 우위는 기각

[실험 기록](experience-trust-followup.md#r7660-수치-관계-채널은-다음-시험에-남기고-내부-우위는-기각)에서 입력과 검증 범위를 확인한다.

## R7661 기억 판독과 수치 우선 계산의 독립 검산

[실험 기록](experience-trust-followup.md#r7661-기억-판독과-수치-우선-계산의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7663 과거와 새 결과 중 더 믿을 만한 출처가 달라질 때의 정밀 확인

[실험 기록](experience-trust-followup.md#r7663-과거와-새-결과-중-더-믿을-만한-출처가-달라질-때의-정밀-확인)에서 입력과 검증 범위를 확인한다.

## R7664 정밀 확인한 한쪽을 제외한 잔여 오류 검산

[실험 기록](experience-trust-followup.md#r7664-정밀-확인한-한쪽을-제외한-잔여-오류-검산)에서 입력과 검증 범위를 확인한다.

## R7666 한 도구의 검증을 다른 도구에 적용한 효과와 역전 손실

[실험 기록](experience-trust-followup.md#r7666-한-도구의-검증을-다른-도구에-적용한-효과와-역전-손실)에서 입력과 검증 범위를 확인한다.

## R7667 양쪽 동시 불일치의 확률 질량으로 독립 검산

[실험 기록](experience-trust-followup.md#r7667-양쪽-동시-불일치의-확률-질량으로-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7668 동일 기록에서 양쪽 보기 순서를 반전한 결합 고정

[실험 기록](experience-trust-followup.md#r7668-동일-기록에서-양쪽-보기-순서를-반전한-결합-고정)에서 입력과 검증 범위를 확인한다.

## R7669 두 도구의 보기를 함께 뒤집으면 내부 판독의 불일치가 줄었다

[실험 기록](experience-trust-followup.md#r7669-두-도구의-보기를-함께-뒤집으면-내부-판독의-불일치가-줄었다)에서 입력과 검증 범위를 확인한다.

## R7670 보기 순서 변환과 판단 일치율 재검산

[실험 기록](experience-trust-followup.md#r7670-보기-순서-변환과-판단-일치율-재검산)에서 입력과 검증 범위를 확인한다.

## R7671 보기 순서 일관성을 학습하는 새 과제와 훈련 배치 고정

[실험 기록](experience-trust-followup.md#r7671-보기-순서-일관성을-학습하는-새-과제와-훈련-배치-고정)에서 입력과 검증 범위를 확인한다.

## R7672 Qwen에서 보기 순서를 바꾼 훈련과 같은 배치의 대조 확보

[실험 기록](experience-trust-followup.md#r7672-qwen에서-보기-순서를-바꾼-훈련과-같은-배치의-대조-확보)에서 입력과 검증 범위를 확인한다.

## R7673 Gemma에 같은 훈련과 미학습 입력 적용

[실험 기록](experience-trust-followup.md#r7673-gemma에-같은-훈련과-미학습-입력-적용)에서 입력과 검증 범위를 확인한다.

## R7674 두 모델의 스무 판독과 한 번 제시한 선택 고정

[실험 기록](experience-trust-followup.md#r7674-두-모델의-스무-판독과-한-번-제시한-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7677 정밀 확인 두 번을 사건 두 건에 배분하는 정책 고정

[실험 기록](experience-trust-followup.md#r7677-정밀-확인-두-번을-사건-두-건에-배분하는-정책-고정)에서 입력과 검증 범위를 확인한다.

## R7680 변화와 복귀에 따른 다섯 시나리오의 사전 판단 고정

[실험 기록](experience-trust-followup.md#r7680-변화와-복귀에-따른-다섯-시나리오의-사전-판단-고정)에서 입력과 검증 범위를 확인한다.

## R7675 보기 일관성 손실을 채택하지 않았다

[실험 기록](experience-trust-followup.md#r7675-보기-일관성-손실을-채택하지-않았다)에서 입력과 검증 범위를 확인한다.

## R7676 각 답안 배치와 네 도구 보기의 재계산

[실험 기록](experience-trust-followup.md#r7676-각-답안-배치와-네-도구-보기의-재계산)에서 입력과 검증 범위를 확인한다.

## R7678 두 기록을 모두 복원한 비율은 확인 위치 변경으로 2.483%p, 이력 사용으로 0.158%p 상승

[실험 기록](experience-trust-followup.md#r7678-두-기록을-모두-복원한-비율은-확인-위치-변경으로-2483p-이력-사용으로-0158p-상승)에서 입력과 검증 범위를 확인한다.

## R7679 현재 검증이 과거 선택에 들어가지 않도록 분리해 검산

[실험 기록](experience-trust-followup.md#r7679-현재-검증이-과거-선택에-들어가지-않도록-분리해-검산)에서 입력과 검증 범위를 확인한다.

## R7681 이력 점수를 제한하면 역전 후 무제한 누적보다 0.357%p 상승

[실험 기록](experience-trust-followup.md#r7681-이력-점수를-제한하면-역전-후-무제한-누적보다-0357p-상승)에서 입력과 검증 범위를 확인한다.

## R7682 모든 시점에서 이력과 복원 기댓값 다시 계산

[실험 기록](experience-trust-followup.md#r7682-모든-시점에서-이력과-복원-기댓값-다시-계산)에서 입력과 검증 범위를 확인한다.

## R7683 한 번만 제시한 질문의 열 가지 판독 고정

[실험 기록](experience-trust-followup.md#r7683-한-번만-제시한-질문의-열-가지-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7684 한 표시에서 무편집 선호를 빼는 방식은 Qwen만 기준 통과

[실험 기록](experience-trust-followup.md#r7684-한-표시에서-무편집-선호를-빼는-방식은-qwen만-기준-통과)에서 입력과 검증 범위를 확인한다.

## R7685 한 표시 선택과 답안 순서 불일치 독립 검산

[실험 기록](experience-trust-followup.md#r7685-한-표시-선택과-답안-순서-불일치-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7686 기존 어댑터 이식과 교호작용 학습을 위한 미학습 자료 고정

[실험 기록](experience-trust-followup.md#r7686-기존-어댑터-이식과-교호작용-학습을-위한-미학습-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7687 Qwen의 과거 세 어댑터와 새 학습의 전체 실행

[실험 기록](experience-trust-followup.md#r7687-qwen의-과거-세-어댑터와-새-학습의-전체-실행)에서 입력과 검증 범위를 확인한다.

## R7688 Gemma의 같은 세 대조와 잘못된 쓰기 검사

[실험 기록](experience-trust-followup.md#r7688-gemma의-같은-세-대조와-잘못된-쓰기-검사)에서 입력과 검증 범위를 확인한다.

## R7689 두 백본의 한 표시 판독 스무 가지 고정

[실험 기록](experience-trust-followup.md#r7689-두-백본의-한-표시-판독-스무-가지-고정)에서 입력과 검증 범위를 확인한다.

## R7692 숨은 도구 상태에서 시점마다 한 도구를 관측한 결과 고정

[실험 기록](experience-trust-followup.md#r7692-숨은-도구-상태에서-시점마다-한-도구를-관측한-결과-고정)에서 입력과 검증 범위를 확인한다.

## R7695 한 시점 한쪽 확인으로 알 수 없는 원인과 공동 확인 일정 고정

[실험 기록](experience-trust-followup.md#r7695-한-시점-한쪽-확인으로-알-수-없는-원인과-공동-확인-일정-고정)에서 입력과 검증 범위를 확인한다.

## R7690 두 기억의 상호작용은 재현됐으나 직접 학습한 변경은 탈락

[실험 기록](experience-trust-followup.md#r7690-두-기억의-상호작용은-재현됐으나-직접-학습한-변경은-탈락)에서 입력과 검증 범위를 확인한다.

## R7691 한 표시의 스무 선택을 독립적으로 재구성

[실험 기록](experience-trust-followup.md#r7691-한-표시의-스무-선택을-독립적으로-재구성)에서 입력과 검증 범위를 확인한다.

## R7693 교대 확인에서 환경 변화 가능성을 반영한 복원율은 83.17%

[실험 기록](experience-trust-followup.md#r7693-교대-확인에서-환경-변화-가능성을-반영한-복원율은-8317)에서 입력과 검증 범위를 확인한다.

## R7694 공개되지 않은 한 비트만 남겨 교대 확인을 재계산

[실험 기록](experience-trust-followup.md#r7694-공개되지-않은-한-비트만-남겨-교대-확인을-재계산)에서 입력과 검증 범위를 확인한다.

## R7696 한쪽 확인의 정보 한계와 같은 예산에서의 원인 추정

[실험 기록](experience-trust-followup.md#r7696-한쪽-확인의-정보-한계와-같은-예산에서의-원인-추정)에서 입력과 검증 범위를 확인한다.

## R7697 누적 증거와 이번 원인의 결합 확률로 검산

[실험 기록](experience-trust-followup.md#r7697-누적-증거와-이번-원인의-결합-확률로-검산)에서 입력과 검증 범위를 확인한다.

## R7698 변경률을 잘못 가정한 21조건에서 마지막 경험을 덮어쓸 기준 고정

[실험 기록](experience-trust-followup.md#r7698-변경률을-잘못-가정한-21조건에서-마지막-경험을-덮어쓸-기준-고정)에서 입력과 검증 범위를 확인한다.

## R7699 75% 기준은 손실을 줄였지만 이력 추정을 거의 사용하지 않아 탈락

[실험 기록](experience-trust-followup.md#r7699-75-기준은-손실을-줄였지만-이력-추정을-거의-사용하지-않아-탈락)에서 입력과 검증 범위를 확인한다.

## R7700 실제 변화율을 보지 않는 여섯 상태 검산기로 임계값 확인

[실험 기록](experience-trust-followup.md#r7700-실제-변화율을-보지-않는-여섯-상태-검산기로-임계값-확인)에서 입력과 검증 범위를 확인한다.

## R7701 62.5% 기준의 독립 경로와 미시험 변경률 네 가지 고정

[실험 기록](experience-trust-followup.md#r7701-625-기준의-독립-경로와-미시험-변경률-네-가지-고정)에서 입력과 검증 범위를 확인한다.

## R7702 62.5% 기준은 새 변화 경로에서 재현됐지만 추가 변경률에서는 목표 미달

[실험 기록](experience-trust-followup.md#r7702-625-기준은-새-변화-경로에서-재현됐지만-추가-변경률에서는-목표-미달)에서 입력과 검증 범위를 확인한다.

## R7703 독립 필터의 모든 경로와 최저 손실 대조

[실험 기록](experience-trust-followup.md#r7703-독립-필터의-모든-경로와-최저-손실-대조)에서 입력과 검증 범위를 확인한다.

## R7704 양방향 쓰기로 교호작용을 판독할 독립 평가 자료 고정

[실험 기록](experience-trust-followup.md#r7704-양방향-쓰기로-교호작용을-판독할-독립-평가-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7705 Qwen의 부호를 바꾼 편집과 전체 순전파 검사

[실험 기록](experience-trust-followup.md#r7705-qwen의-부호를-바꾼-편집과-전체-순전파-검사)에서 입력과 검증 범위를 확인한다.

## R7706 Gemma의 같은 대조와 무관한 문장 검사

[실험 기록](experience-trust-followup.md#r7706-gemma의-같은-대조와-무관한-문장-검사)에서 입력과 검증 범위를 확인한다.

## R7707 새 과제에서 한 번에 한 표시에 대한 스무 판독 고정

[실험 기록](experience-trust-followup.md#r7707-새-과제에서-한-번에-한-표시에-대한-스무-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7710 관측에 따라 두 번의 확인 시점을 나눈 결과 고정

[실험 기록](experience-trust-followup.md#r7710-관측에-따라-두-번의-확인-시점을-나눈-결과-고정)에서 입력과 검증 범위를 확인한다.

## R7713 이전 과제의 선택을 모사하는 행렬과 새 예측 고정

[실험 기록](experience-trust-followup.md#r7713-이전-과제의-선택을-모사하는-행렬과-새-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7708 대칭 판독은 기존 대비 두 모델에서 각각 0.00%p와 0.10%p 차이

[실험 기록](experience-trust-followup.md#r7708-대칭-판독은-기존-대비-두-모델에서-각각-000p와-010p-차이)에서 입력과 검증 범위를 확인한다.

## R7709 별도 구현에서 스무 판독의 선택과 과제군별 점수 검산

[실험 기록](experience-trust-followup.md#r7709-별도-구현에서-스무-판독의-선택과-과제군별-점수-검산)에서 입력과 검증 범위를 확인한다.

## R7711 확인 시점을 관측에 따라 바꾸면 두 기록 동시 복원 기준 통과

[실험 기록](experience-trust-followup.md#r7711-확인-시점을-관측에-따라-바꾸면-두-기록-동시-복원-기준-통과)에서 입력과 검증 범위를 확인한다.

## R7712 관측 이력만으로 재계산한 확인 시점과 복원 및 답안 점수 일치

[실험 기록](experience-trust-followup.md#r7712-관측-이력만으로-재계산한-확인-시점과-복원-및-답안-점수-일치)에서 입력과 검증 범위를 확인한다.

## R7714 작은 모사기의 선택이 기존과 95.41%, 96.19% 일치

[실험 기록](experience-trust-followup.md#r7714-작은-모사기의-선택이-기존과-9541-9619-일치)에서 입력과 검증 범위를 확인한다.

## R7715 증강 최소제곱으로 모사기 재적합 및 새 과제의 마진 검산

[실험 기록](experience-trust-followup.md#r7715-증강-최소제곱으로-모사기-재적합-및-새-과제의-마진-검산)에서 입력과 검증 범위를 확인한다.

## R7716 세 관계 특징을 합과 내적으로 결합한 다섯 판독 고정

[실험 기록](experience-trust-followup.md#r7716-세-관계-특징을-합과-내적으로-결합한-다섯-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7717 단순 합의 곱은 관계 방향 단독과 두 모델에서 96.88% 일치

[실험 기록](experience-trust-followup.md#r7717-단순-합의-곱은-관계-방향-단독과-두-모델에서-9688-일치)에서 입력과 검증 범위를 확인한다.

## R7718 별도 계산으로 세 관계 특징의 마진과 선택 및 16군 점수 검산

[실험 기록](experience-trust-followup.md#r7718-별도-계산으로-세-관계-특징의-마진과-선택-및-16군-점수-검산)에서 입력과 검증 범위를 확인한다.

## R7719 관계 방향 단독과 개별 경험 선택을 비교할 독립 평가 자료 고정

[실험 기록](experience-trust-followup.md#r7719-관계-방향-단독과-개별-경험-선택을-비교할-독립-평가-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7720 Qwen의 관계 단독 편집과 기록 선택 실행

[실험 기록](experience-trust-followup.md#r7720-qwen의-관계-단독-편집과-기록-선택-실행)에서 입력과 검증 범위를 확인한다.

## R7721 Gemma의 같은 편집과 일반 질문 간섭 검사

[실험 기록](experience-trust-followup.md#r7721-gemma의-같은-편집과-일반-질문-간섭-검사)에서 입력과 검증 범위를 확인한다.

## R7722 두 백본과 24개 판독의 선택 고정

[실험 기록](experience-trust-followup.md#r7722-두-백본과-24개-판독의-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7725 기록과 관계 중 어느 쪽을 복원할지에 따른 확인 선택 고정

[실험 기록](experience-trust-followup.md#r7725-기록과-관계-중-어느-쪽을-복원할지에-따른-확인-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7728 고정된 간격에 가려진 두 원인과 확인 일정 고정

[실험 기록](experience-trust-followup.md#r7728-고정된-간격에-가려진-두-원인과-확인-일정-고정)에서 입력과 검증 범위를 확인한다.

## R7723 새 자료에서 관계 방향 단독의 내부 우위 미재현

[실험 기록](experience-trust-followup.md#r7723-새-자료에서-관계-방향-단독의-내부-우위-미재현)에서 입력과 검증 범위를 확인한다.

## R7724 이전 자료로 학습한 아홉 계수의 모사와 새 내부 판독의 선택 일치

[실험 기록](experience-trust-followup.md#r7724-이전-자료로-학습한-아홉-계수의-모사와-새-내부-판독의-선택-일치)에서 입력과 검증 범위를 확인한다.

## R7726 관계 점수를 최대화하려는 정책이 언제나 앞에서 두 번 확인

[실험 기록](experience-trust-followup.md#r7726-관계-점수를-최대화하려는-정책이-언제나-앞에서-두-번-확인)에서 입력과 검증 범위를 확인한다.

## R7727 변경률과 동시성에 대한 독립 사후확률 갱신과 관계 반전 검산

[실험 기록](experience-trust-followup.md#r7727-변경률과-동시성에-대한-독립-사후확률-갱신과-관계-반전-검산)에서 입력과 검증 범위를 확인한다.

## R7729 관측 간격을 바꿔 원인 식별률을 높였으나 관계 예측 기준 미달

[실험 기록](experience-trust-followup.md#r7729-관측-간격을-바꿔-원인-식별률을-높였으나-관계-예측-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7730 두 시점의 전이 행렬 일치 검산과 상한 해석 정정

[실험 기록](experience-trust-followup.md#r7730-두-시점의-전이-행렬-일치-검산과-상한-해석-정정)에서 입력과 검증 범위를 확인한다.

## R7731 경과 시간에 따른 예측과 두 특권 대조 고정

[실험 기록](experience-trust-followup.md#r7731-경과-시간에-따른-예측과-두-특권-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7732 경과 시간 보정으로 관계 복원율이 올랐지만 홀수 확인 대비 기준 미달

[실험 기록](experience-trust-followup.md#r7732-경과-시간-보정으로-관계-복원율이-올랐지만-홀수-확인-대비-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7733 경과 구간 전체의 변화 부호 및 숨은 원인 비사용 검산

[실험 기록](experience-trust-followup.md#r7733-경과-구간-전체의-변화-부호-및-숨은-원인-비사용-검산)에서 입력과 검증 범위를 확인한다.

## R7734 여덟 시점 중 1, 3, 5, 8에 확인하는 선택 고정

[실험 기록](experience-trust-followup.md#r7734-여덟-시점-중-1-3-5-8에-확인하는-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7735 간격 변경을 줄여도 홀수 확인 대비 2%p 목표 미달

[실험 기록](experience-trust-followup.md#r7735-간격-변경을-줄여도-홀수-확인-대비-2p-목표-미달)에서 입력과 검증 범위를 확인한다.

## R7736 기존 및 새 변경률에서 확인 시점과 경과 구간의 판정 검산

[실험 기록](experience-trust-followup.md#r7736-기존-및-새-변경률에서-확인-시점과-경과-구간의-판정-검산)에서 입력과 검증 범위를 확인한다.

## R7737 현재 질문의 문맥이 관계 특징에 미치는 영향을 비교할 독립 평가 자료 고정

[실험 기록](experience-trust-followup.md#r7737-현재-질문의-문맥이-관계-특징에-미치는-영향을-비교할-독립-평가-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7738 Qwen의 질문 상태 교체와 일반 문장 간섭 실험

[실험 기록](experience-trust-followup.md#r7738-qwen의-질문-상태-교체와-일반-문장-간섭-실험)에서 입력과 검증 범위를 확인한다.

## R7739 Gemma의 같은 질문 가중 실험

[실험 기록](experience-trust-followup.md#r7739-gemma의-같은-질문-가중-실험)에서 입력과 검증 범위를 확인한다.

## R7740 두 모델의 네 가중 조건 예측 고정

[실험 기록](experience-trust-followup.md#r7740-두-모델의-네-가중-조건-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7743 가중을 쓰지 않은 64비트 직접 계산과 두 모델의 동일 자료 적합

[실험 기록](experience-trust-followup.md#r7743-가중을-쓰지-않은-64비트-직접-계산과-두-모델의-동일-자료-적합)에서 입력과 검증 범위를 확인한다.

## R7746 같은 위험의 두 기록에서 확인할 요청 선택

[실험 기록](experience-trust-followup.md#r7746-같은-위험의-두-기록에서-확인할-요청-선택)에서 입력과 검증 범위를 확인한다.

## R7741 질문 가중을 평균이나 다른 문맥으로 바꿔도 선택이 같았다

[실험 기록](experience-trust-followup.md#r7741-질문-가중을-평균이나-다른-문맥으로-바꿔도-선택이-같았다)에서 입력과 검증 범위를 확인한다.

## R7742 세 가지 문맥 교체와 36개 판독 검산

[실험 기록](experience-trust-followup.md#r7742-세-가지-문맥-교체와-36개-판독-검산)에서 입력과 검증 범위를 확인한다.

## R7744 같은 훈련 자료로 다시 적합한 뒤에도 질문 가중의 이득이 없었다

[실험 기록](experience-trust-followup.md#r7744-같은-훈련-자료로-다시-적합한-뒤에도-질문-가중의-이득이-없었다)에서 입력과 검증 범위를 확인한다.

## R7745 두 훈련 묶음의 회귀를 증강 최소제곱으로 다시 적합했다

[실험 기록](experience-trust-followup.md#r7745-두-훈련-묶음의-회귀를-증강-최소제곱으로-다시-적합했다)에서 입력과 검증 범위를 확인한다.

## R7747 변화 확률이 같을 때 답의 점수 차가 큰 쪽의 확인이 유리했다

[실험 기록](experience-trust-followup.md#r7747-변화-확률이-같을-때-답의-점수-차가-큰-쪽의-확인이-유리했다)에서 입력과 검증 범위를 확인한다.

## R7748 쌍별 복원 가치를 정수 단위로 검산했다

[실험 기록](experience-trust-followup.md#r7748-쌍별-복원-가치를-정수-단위로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7749 세 묶음 모두 질문을 받아 가중을 정하는 첫 tanh가 포화됐다

[실험 기록](experience-trust-followup.md#r7749-세-묶음-모두-질문을-받아-가중을-정하는-첫-tanh가-포화됐다)에서 입력과 검증 범위를 확인한다.

## R7750 위험이 다른 요청을 재확인할 순서 고정

[실험 기록](experience-trust-followup.md#r7750-위험이-다른-요청을-재확인할-순서-고정)에서 입력과 검증 범위를 확인한다.

## R7751 위험과 예상 이득을 곱해도 위험 우선 대비 채택 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7751-위험과-예상-이득을-곱해도-위험-우선-대비-채택-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7752 위험과 이득의 순서 및 잘못된 위험 입력 결과 검산

[실험 기록](experience-trust-followup.md#r7752-위험과-이득의-순서-및-잘못된-위험-입력-결과-검산)에서 입력과 검증 범위를 확인한다.

## R7753 새 64과제와 질문별 세 배율의 훈련 계수 고정

[실험 기록](experience-trust-followup.md#r7753-새-64과제와-질문별-세-배율의-훈련-계수-고정)에서 입력과 검증 범위를 확인한다.

## R7754 Qwen에서 질문 잔차 배율과 세 대조 실행

[실험 기록](experience-trust-followup.md#r7754-qwen에서-질문-잔차-배율과-세-대조-실행)에서 입력과 검증 범위를 확인한다.

## R7755 Gemma에서 학습한 질문 배율과 동일 대조 실행

[실험 기록](experience-trust-followup.md#r7755-gemma에서-학습한-질문-배율과-동일-대조-실행)에서 입력과 검증 범위를 확인한다.

## R7756 36개 판독에서 배율만 바꾼 선택 고정

[실험 기록](experience-trust-followup.md#r7756-36개-판독에서-배율만-바꾼-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7759 이전 확인 규칙을 새 과제에 재학습 없이 적용

[실험 기록](experience-trust-followup.md#r7759-이전-확인-규칙을-새-과제에-재학습-없이-적용)에서 입력과 검증 범위를 확인한다.

## R7762 확인한 한 건의 결과만 쓰는 출처 판단을 고정

[실험 기록](experience-trust-followup.md#r7762-확인한-한-건의-결과만-쓰는-출처-판단을-고정)에서 입력과 검증 범위를 확인한다.

## R7765 관계 배율에 따른 두 계산식의 마진 구간 고정

[실험 기록](experience-trust-followup.md#r7765-관계-배율에-따른-두-계산식의-마진-구간-고정)에서 입력과 검증 범위를 확인한다.

## R7757 질문에 따른 배율은 달라졌지만 고정 배율보다 낮았다

[실험 기록](experience-trust-followup.md#r7757-질문에-따른-배율은-달라졌지만-고정-배율보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R7758 질문 잔차 계수와 배율 및 선택을 독립 재구성했다

[실험 기록](experience-trust-followup.md#r7758-질문-잔차-계수와-배율-및-선택을-독립-재구성했다)에서 입력과 검증 범위를 확인한다.

## R7760 한 번 확인할 때 큰 마진 우선의 효과는 양수지만 재현 기준에 미달했다

[실험 기록](experience-trust-followup.md#r7760-한-번-확인할-때-큰-마진-우선의-효과는-양수지만-재현-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R7761 동일 위험과 다른 위험의 재확인 배정을 정수로 검산했다

[실험 기록](experience-trust-followup.md#r7761-동일-위험과-다른-위험의-재확인-배정을-정수로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7763 출처 반전 후 신뢰의 누적 한도는 효과가 있었지만 마진 우선까지 넘지 못했다

[실험 기록](experience-trust-followup.md#r7763-출처-반전-후-신뢰의-누적-한도는-효과가-있었지만-마진-우선까지-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7764 출처 판단과 답 점수를 정수 경로 수로 검산했다

[실험 기록](experience-trust-followup.md#r7764-출처-판단과-답-점수를-정수-경로-수로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7766 아홉 계수 모사기의 선택은 양의 배율만 바꿔서는 대부분 고정됐다

[실험 기록](experience-trust-followup.md#r7766-아홉-계수-모사기의-선택은-양의-배율만-바꿔서는-대부분-고정됐다)에서 입력과 검증 범위를 확인한다.

## R7767 두 도구의 배율을 분리한 완화 구간과 공통 격자를 검산했다

[실험 기록](experience-trust-followup.md#r7767-두-도구의-배율을-분리한-완화-구간과-공통-격자를-검산했다)에서 입력과 검증 범위를 확인한다.

## R7768 잘못 보고될 수 있는 위험 정보에 대한 확률 갱신 고정

[실험 기록](experience-trust-followup.md#r7768-잘못-보고될-수-있는-위험-정보에-대한-확률-갱신-고정)에서 입력과 검증 범위를 확인한다.

## R7769 불규칙한 반전에서 확률 갱신은 단순한 누적 제한과 비슷했다

[실험 기록](experience-trust-followup.md#r7769-불규칙한-반전에서-확률-갱신은-단순한-누적-제한과-비슷했다)에서 입력과 검증 범위를 확인한다.

## R7770 상대 방향 기준의 상태 전파로 96시점과 정답률을 재현했다

[실험 기록](experience-trust-followup.md#r7770-상대-방향-기준의-상태-전파로-96시점과-정답률을-재현했다)에서 입력과 검증 범위를 확인한다.

## R7771 변환의 흔적을 읽는 계수와 새 과제 고정

[실험 기록](experience-trust-followup.md#r7771-변환의-흔적을-읽는-계수와-새-과제-고정)에서 입력과 검증 범위를 확인한다.

## R7772 Qwen3.5 0.8B Base의 변환 증거 주입

[실험 기록](experience-trust-followup.md#r7772-qwen35-08b-base의-변환-증거-주입)에서 입력과 검증 범위를 확인한다.

## R7773 Gemma 4 E2B의 변환 증거 주입

[실험 기록](experience-trust-followup.md#r7773-gemma-4-e2b의-변환-증거-주입)에서 입력과 검증 범위를 확인한다.

## R7774 서른일곱 가지 복합 판독 예측 고정

[실험 기록](experience-trust-followup.md#r7774-서른일곱-가지-복합-판독-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7777 개별 도구에 쓸 고정 기준 벡터

[실험 기록](experience-trust-followup.md#r7777-개별-도구에-쓸-고정-기준-벡터)에서 입력과 검증 범위를 확인한다.

## R7778 Qwen의 개별 판독과 중립 대조

[실험 기록](experience-trust-followup.md#r7778-qwen의-개별-판독과-중립-대조)에서 입력과 검증 범위를 확인한다.

## R7779 Gemma의 개별 판독과 중립 대조

[실험 기록](experience-trust-followup.md#r7779-gemma의-개별-판독과-중립-대조)에서 입력과 검증 범위를 확인한다.

## R7780 개별 마진과 선택 고정

[실험 기록](experience-trust-followup.md#r7780-개별-마진과-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7783 한 번의 과거 입력 재확인 위치 고정

[실험 기록](experience-trust-followup.md#r7783-한-번의-과거-입력-재확인-위치-고정)에서 입력과 검증 범위를 확인한다.

## R7775 개별 변환의 흔적이 두 도구의 비교에 미친 영향

[실험 기록](experience-trust-followup.md#r7775-개별-변환의-흔적이-두-도구의-비교에-미친-영향)에서 입력과 검증 범위를 확인한다.

## R7776 변환 계수 재적합과 서른일곱 예측 독립 검산

[실험 기록](experience-trust-followup.md#r7776-변환-계수-재적합과-서른일곱-예측-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7781 도구별 예측 개선과 두 오답의 상쇄

[실험 기록](experience-trust-followup.md#r7781-도구별-예측-개선과-두-오답의-상쇄)에서 입력과 검증 범위를 확인한다.

## R7782 도구별 부호 및 동점의 독립 검산

[실험 기록](experience-trust-followup.md#r7782-도구별-부호-및-동점의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7784 두 기록 중 점수 차가 큰 쪽을 다시 확인해도 개선 기준 미달

[실험 기록](experience-trust-followup.md#r7784-두-기록-중-점수-차가-큰-쪽을-다시-확인해도-개선-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7785 관측하지 않은 변화의 기댓값으로 재확인 효과 검산

[실험 기록](experience-trust-followup.md#r7785-관측하지-않은-변화의-기댓값으로-재확인-효과-검산)에서 입력과 검증 범위를 확인한다.

## R7786 한영 사용 목적 64쌍과 중간층 쓰기 고정

[실험 기록](experience-trust-followup.md#r7786-한영-사용-목적-64쌍과-중간층-쓰기-고정)에서 입력과 검증 범위를 확인한다.

## R7787 Qwen3.5 0.8B Base에서 요청과 과거 기록의 중간층 방향 계산

[실험 기록](experience-trust-followup.md#r7787-qwen35-08b-base에서-요청과-과거-기록의-중간층-방향-계산)에서 입력과 검증 범위를 확인한다.

## R7788 Gemma 4 E2B의 맥락 쓰기와 비활성 대조

[실험 기록](experience-trust-followup.md#r7788-gemma-4-e2b의-맥락-쓰기와-비활성-대조)에서 입력과 검증 범위를 확인한다.

## R7789 사용 목적 판독 11종과 두 표시의 마진 고정

[실험 기록](experience-trust-followup.md#r7789-사용-목적-판독-11종과-두-표시의-마진-고정)에서 입력과 검증 범위를 확인한다.

## R7792 교차 학습 계수와 두 모델의 목적 예측 고정

[실험 기록](experience-trust-followup.md#r7792-교차-학습-계수와-두-모델의-목적-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7795 두 환경을 사용하던 도구 쌍의 확인 우선순위 고정

[실험 기록](experience-trust-followup.md#r7795-두-환경을-사용하던-도구-쌍의-확인-우선순위-고정)에서 입력과 검증 범위를 확인한다.

## R7798 두 과거 기록 사이에서 다음 선택이 바뀌는지 확인

[실험 기록](experience-trust-followup.md#r7798-두-과거-기록-사이에서-다음-선택이-바뀌는지-확인)에서 입력과 검증 범위를 확인한다.

## R7790 맥락 쓰기의 효과와 표시 순서 의존성

[실험 기록](experience-trust-followup.md#r7790-맥락-쓰기의-효과와-표시-순서-의존성)에서 입력과 검증 범위를 확인한다.

## R7791 두 표시와 세 가지 문장 표현의 독립 검산

[실험 기록](experience-trust-followup.md#r7791-두-표시와-세-가지-문장-표현의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7793 개발·업무 간 학습 전이

[실험 기록](experience-trust-followup.md#r7793-개발업무-간-학습-전이)에서 입력과 검증 범위를 확인한다.

## R7794 대상 분야를 배제하고 여섯 판독을 재계산

[실험 기록](experience-trust-followup.md#r7794-대상-분야를-배제하고-여섯-판독을-재계산)에서 입력과 검증 범위를 확인한다.

## R7796 덜 확신하는 도구를 다시 확인할 때의 조건부 이득

[실험 기록](experience-trust-followup.md#r7796-덜-확신하는-도구를-다시-확인할-때의-조건부-이득)에서 입력과 검증 범위를 확인한다.

## R7797 네 관측 세계와 남은 버전 오류를 열거해 재확인 결과를 검증

[실험 기록](experience-trust-followup.md#r7797-네-관측-세계와-남은-버전-오류를-열거해-재확인-결과를-검증)에서 입력과 검증 범위를 확인한다.

## R7799 두 기록에서 답이 달라지는 도구를 우선하는 조건 추가

[실험 기록](experience-trust-followup.md#r7799-두-기록에서-답이-달라지는-도구를-우선하는-조건-추가)에서 입력과 검증 범위를 확인한다.

## R7800 표시별 확인 결정을 독립적으로 다시 계산

[실험 기록](experience-trust-followup.md#r7800-표시별-확인-결정을-독립적으로-다시-계산)에서 입력과 검증 범위를 확인한다.

## R7801 새 관측을 받아들이는 조건 고정

[실험 기록](experience-trust-followup.md#r7801-새-관측을-받아들이는-조건-고정)에서 입력과 검증 범위를 확인한다.

## R7802 재확인 결과의 신뢰도를 보고 채택 여부를 선택

[실험 기록](experience-trust-followup.md#r7802-재확인-결과의-신뢰도를-보고-채택-여부를-선택)에서 입력과 검증 범위를 확인한다.

## R7803 오류 분포 및 채택률의 독립 검산

[실험 기록](experience-trust-followup.md#r7803-오류-분포-및-채택률의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7804 새 분야 64개 도구 및 반대 순서의 상태를 학습하는 규칙 고정

[실험 기록](experience-trust-followup.md#r7804-새-분야-64개-도구-및-반대-순서의-상태를-학습하는-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7805 Qwen3.5 0.8B Base 과거 경험과 새 목적 실행

[실험 기록](experience-trust-followup.md#r7805-qwen35-08b-base-과거-경험과-새-목적-실행)에서 입력과 검증 범위를 확인한다.

## R7806 Gemma 4 E2B 과거 경험과 새 목적 실행

[실험 기록](experience-trust-followup.md#r7806-gemma-4-e2b-과거-경험과-새-목적-실행)에서 입력과 검증 범위를 확인한다.

## R7807 한 번만 읽는 순서 보정과 대조 예측 고정

[실험 기록](experience-trust-followup.md#r7807-한-번만-읽는-순서-보정과-대조-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7810 목적에 따른 실행 우선순위와 다음 출력 후보 고정

[실험 기록](experience-trust-followup.md#r7810-목적에-따른-실행-우선순위와-다음-출력-후보-고정)에서 입력과 검증 범위를 확인한다.

## R7813 독립 감사에서 채택 확률 고정

[실험 기록](experience-trust-followup.md#r7813-독립-감사에서-채택-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7816 출처가 겹치는 관측의 채택 확률 고정

[실험 기록](experience-trust-followup.md#r7816-출처가-겹치는-관측의-채택-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7808 한 표시에서 반대 순서의 상태를 추정한 점수

[실험 기록](experience-trust-followup.md#r7808-한-표시에서-반대-순서의-상태를-추정한-점수)에서 입력과 검증 범위를 확인한다.

## R7809 훈련 상태와 새 요청으로 독립 재계산

[실험 기록](experience-trust-followup.md#r7809-훈련-상태와-새-요청으로-독립-재계산)에서 입력과 검증 범위를 확인한다.

## R7811 새 도구에서 확인 위치의 효과

[실험 기록](experience-trust-followup.md#r7811-새-도구에서-확인-위치의-효과)에서 입력과 검증 범위를 확인한다.

## R7812 두 기록의 실행과 후보 선택 검산

[실험 기록](experience-trust-followup.md#r7812-두-기록의-실행과-후보-선택-검산)에서 입력과 검증 범위를 확인한다.

## R7814 재확인 신뢰도를 아는 경우와 추정하는 경우

[실험 기록](experience-trust-followup.md#r7814-재확인-신뢰도를-아는-경우와-추정하는-경우)에서 입력과 검증 범위를 확인한다.

## R7815 감사 분포와 채택 이후의 두 답 검산

[실험 기록](experience-trust-followup.md#r7815-감사-분포와-채택-이후의-두-답-검산)에서 입력과 검증 범위를 확인한다.

## R7817 세 사건이 열두 기록으로 보이는 경우

[실험 기록](experience-trust-followup.md#r7817-세-사건이-열두-기록으로-보이는-경우)에서 입력과 검증 범위를 확인한다.

## R7818 출처의 반복과 잘못된 식별자 검산

[실험 기록](experience-trust-followup.md#r7818-출처의-반복과-잘못된-식별자-검산)에서 입력과 검증 범위를 확인한다.

## R7819 고정된 12건의 감사에서 최근 네 건을 구분해 채택 확률 결정

[실험 기록](experience-trust-followup.md#r7819-고정된-12건의-감사에서-최근-네-건을-구분해-채택-확률-결정)에서 입력과 검증 범위를 확인한다.

## R7820 앞선 여덟 건과 최근 네 건 사이의 변화에 적응

[실험 기록](experience-trust-followup.md#r7820-앞선-여덟-건과-최근-네-건-사이의-변화에-적응)에서 입력과 검증 범위를 확인한다.

## R7821 두 구간의 관측과 사후평균 검산

[실험 기록](experience-trust-followup.md#r7821-두-구간의-관측과-사후평균-검산)에서 입력과 검증 범위를 확인한다.

## R7822 새 산술 도구 64개와 개별 관측·관계 기억 고정

[실험 기록](experience-trust-followup.md#r7822-새-산술-도구-64개와-개별-관측관계-기억-고정)에서 입력과 검증 범위를 확인한다.

## R7823 Qwen3.5 0.8B Base에서 산술 기억과 실제 내부 쓰기

[실험 기록](experience-trust-followup.md#r7823-qwen35-08b-base에서-산술-기억과-실제-내부-쓰기)에서 입력과 검증 범위를 확인한다.

## R7824 Gemma 4 E2B에서 산술 기억과 실제 내부 쓰기

[실험 기록](experience-trust-followup.md#r7824-gemma-4-e2b에서-산술-기억과-실제-내부-쓰기)에서 입력과 검증 범위를 확인한다.

## R7825 모델별 산술 기억과 대조의 답 고정

[실험 기록](experience-trust-followup.md#r7825-모델별-산술-기억과-대조의-답-고정)에서 입력과 검증 범위를 확인한다.

## R7828 두 관측의 관계와 신뢰도에 따른 선택 고정

[실험 기록](experience-trust-followup.md#r7828-두-관측의-관계와-신뢰도에-따른-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7831 미관측 확인값에 대한 가설 분할과 우선순위 고정

[실험 기록](experience-trust-followup.md#r7831-미관측-확인값에-대한-가설-분할과-우선순위-고정)에서 입력과 검증 범위를 확인한다.

## R7834 이전 출처 모형의 거부·수용 확률 고정

[실험 기록](experience-trust-followup.md#r7834-이전-출처-모형의-거부수용-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7826 산술식 증거와 내부 쓰기의 정확도

[실험 기록](experience-trust-followup.md#r7826-산술식-증거와-내부-쓰기의-정확도)에서 입력과 검증 범위를 확인한다.

## R7827 관측값별 가설과 세 가지 직접 대조 검산

[실험 기록](experience-trust-followup.md#r7827-관측값별-가설과-세-가지-직접-대조-검산)에서 입력과 검증 범위를 확인한다.

## R7829 이전 관측과 최근 관측이 충돌하는 경우

[실험 기록](experience-trust-followup.md#r7829-이전-관측과-최근-관측이-충돌하는-경우)에서 입력과 검증 범위를 확인한다.

## R7830 실제 버전과 관측된 두 값의 확률 검산

[실험 기록](experience-trust-followup.md#r7830-실제-버전과-관측된-두-값의-확률-검산)에서 입력과 검증 범위를 확인한다.

## R7832 어느 쪽을 한 번만 확인할지 예측한 결과

[실험 기록](experience-trust-followup.md#r7832-어느-쪽을-한-번만-확인할지-예측한-결과)에서 입력과 검증 범위를 확인한다.

## R7833 추가 실행 전 정보만으로 우선순위 재현

[실험 기록](experience-trust-followup.md#r7833-추가-실행-전-정보만으로-우선순위-재현)에서 입력과 검증 범위를 확인한다.

## R7835 신뢰도 변화 모형을 새 도구의 관측 신뢰 판단으로 전이

[실험 기록](experience-trust-followup.md#r7835-신뢰도-변화-모형을-새-도구의-관측-신뢰-판단으로-전이)에서 입력과 검증 범위를 확인한다.

## R7836 사후 추정과 오류 분포 검산

[실험 기록](experience-trust-followup.md#r7836-사후-추정과-오류-분포-검산)에서 입력과 검증 범위를 확인한다.

## R7837 구분력이 늘어날 때만 과거와 현재를 함께 사용하는 선택 고정

[실험 기록](experience-trust-followup.md#r7837-구분력이-늘어날-때만-과거와-현재를-함께-사용하는-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7838 더 잘 구별할 때만 통합한 결과

[실험 기록](experience-trust-followup.md#r7838-더-잘-구별할-때만-통합한-결과)에서 입력과 검증 범위를 확인한다.

## R7839 가설 구분력과 출처별 선택 검산

[실험 기록](experience-trust-followup.md#r7839-가설-구분력과-출처별-선택-검산)에서 입력과 검증 범위를 확인한다.

## R7840 학습형 기록 선택과 사전 고정된 확인 입력 두 개

[실험 기록](experience-trust-followup.md#r7840-학습형-기록-선택과-사전-고정된-확인-입력-두-개)에서 입력과 검증 범위를 확인한다.

## R7841 Qwen3.5 0.8B Base의 세 가지 기억 가중치 학습과 실제 개입

[실험 기록](experience-trust-followup.md#r7841-qwen35-08b-base의-세-가지-기억-가중치-학습과-실제-개입)에서 입력과 검증 범위를 확인한다.

## R7842 Gemma 4 E2B의 세 가지 기억 가중치 학습과 실제 개입

[실험 기록](experience-trust-followup.md#r7842-gemma-4-e2b의-세-가지-기억-가중치-학습과-실제-개입)에서 입력과 검증 범위를 확인한다.

## R7843 표시 순서별 모델 판독과 계산 대조의 답 고정

[실험 기록](experience-trust-followup.md#r7843-표시-순서별-모델-판독과-계산-대조의-답-고정)에서 입력과 검증 범위를 확인한다.

## R7846 관측 전에 고른 입력과 대조 고정

[실험 기록](experience-trust-followup.md#r7846-관측-전에-고른-입력과-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7849 관측별 비중과 단일 경로 조합 고정

[실험 기록](experience-trust-followup.md#r7849-관측별-비중과-단일-경로-조합-고정)에서 입력과 검증 범위를 확인한다.

## R7852 검증 이력과 구별력에 따른 과거 선택 비율 고정

[실험 기록](experience-trust-followup.md#r7852-검증-이력과-구별력에-따른-과거-선택-비율-고정)에서 입력과 검증 범위를 확인한다.

## R7844 학습한 비중과 통합 고정의 비교 통과

[실험 기록](experience-trust-followup.md#r7844-학습한-비중과-통합-고정의-비교-통과)에서 입력과 검증 범위를 확인한다.

## R7845 산술식, 훈련 질량, 판독과 정답률 검산

[실험 기록](experience-trust-followup.md#r7845-산술식-훈련-질량-판독과-정답률-검산)에서 입력과 검증 범위를 확인한다.

## R7847 추가 확인 한 번의 입력을 선택하는 기준 통과

[실험 기록](experience-trust-followup.md#r7847-추가-확인-한-번의-입력을-선택하는-기준-통과)에서 입력과 검증 범위를 확인한다.

## R7848 관측 전 우선순위와 실제 확인의 효용 검산

[실험 기록](experience-trust-followup.md#r7848-관측-전-우선순위와-실제-확인의-효용-검산)에서 입력과 검증 범위를 확인한다.

## R7850 최근 기록의 비중은 늘었지만 과거 비중 하락과 정확도 기준 미달

[실험 기록](experience-trust-followup.md#r7850-최근-기록의-비중은-늘었지만-과거-비중-하락과-정확도-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7851 경로 가중치와 강제 판독의 독립 재구성

[실험 기록](experience-trust-followup.md#r7851-경로-가중치와-강제-판독의-독립-재구성)에서 입력과 검증 범위를 확인한다.

## R7853 감사 이력과 구별력을 곱해 과거로 돌아가는 정책 미달

[실험 기록](experience-trust-followup.md#r7853-감사-이력과-구별력을-곱해-과거로-돌아가는-정책-미달)에서 입력과 검증 범위를 확인한다.

## R7854 출처 검증 횟수와 아홉 경로별 득점 검산

[실험 기록](experience-trust-followup.md#r7854-출처-검증-횟수와-아홉-경로별-득점-검산)에서 입력과 검증 범위를 확인한다.

## R7855 신뢰도와 구별력을 동시에 고려한 과거 선택 확률 고정

[실험 기록](experience-trust-followup.md#r7855-신뢰도와-구별력을-동시에-고려한-과거-선택-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7856 최근 확인이 정확할 때 손실 일부 완화, 전체 기준 미달

[실험 기록](experience-trust-followup.md#r7856-최근-확인이-정확할-때-손실-일부-완화-전체-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7857 두 조건이 같은 검증 이력에서 동시에 성립하는 확률 검산

[실험 기록](experience-trust-followup.md#r7857-두-조건이-같은-검증-이력에서-동시에-성립하는-확률-검산)에서 입력과 검증 범위를 확인한다.

## R7858 어느 기록이 틀려도 정정할 수 있는 새 도구 64개와 비교 설계

[실험 기록](experience-trust-followup.md#r7858-어느-기록이-틀려도-정정할-수-있는-새-도구-64개와-비교-설계)에서 입력과 검증 범위를 확인한다.

## R7859 Qwen3.5 0.8B Base의 두 방향 정정 학습 및 실제 내부 개입

[실험 기록](experience-trust-followup.md#r7859-qwen35-08b-base의-두-방향-정정-학습-및-실제-내부-개입)에서 입력과 검증 범위를 확인한다.

## R7860 Gemma 4 E2B의 두 방향 정정 학습 및 실제 내부 개입

[실험 기록](experience-trust-followup.md#r7860-gemma-4-e2b의-두-방향-정정-학습-및-실제-내부-개입)에서 입력과 검증 범위를 확인한다.

## R7861 어느 한 기록의 정정 전후 판정과 열다섯 판독 고정

[실험 기록](experience-trust-followup.md#r7861-어느-한-기록의-정정-전후-판정과-열다섯-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7864 출처 신뢰도의 차이에 따른 자리 바꿈 확률 고정

[실험 기록](experience-trust-followup.md#r7864-출처-신뢰도의-차이에-따른-자리-바꿈-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7867 다시 실행할 관측의 선택 확률 고정

[실험 기록](experience-trust-followup.md#r7867-다시-실행할-관측의-선택-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7870 기대 손실을 1%p 이내로 제한하는 오류 횟수 차이 고정

[실험 기록](experience-trust-followup.md#r7870-기대-손실을-1p-이내로-제한하는-오류-횟수-차이-고정)에서 입력과 검증 범위를 확인한다.

## R7873 개별 관측 및 관계의 독립 판독과 점수 잔차 고정

[실험 기록](experience-trust-followup.md#r7873-개별-관측-및-관계의-독립-판독과-점수-잔차-고정)에서 입력과 검증 범위를 확인한다.

## R7862 양방향 정정 학습의 손실과 이득

[실험 기록](experience-trust-followup.md#r7862-양방향-정정-학습의-손실과-이득)에서 입력과 검증 범위를 확인한다.

## R7863 두 시간 순서와 관측별 교정 사례 검산

[실험 기록](experience-trust-followup.md#r7863-두-시간-순서와-관측별-교정-사례-검산)에서 입력과 검증 범위를 확인한다.

## R7865 최근 자리에 신뢰도 높은 기록을 배치하는 정책 통과

[실험 기록](experience-trust-followup.md#r7865-최근-자리에-신뢰도-높은-기록을-배치하는-정책-통과)에서 입력과 검증 범위를 확인한다.

## R7866 감사 횟수 차이와 시간 순서 교환 검산

[실험 기록](experience-trust-followup.md#r7866-감사-횟수-차이와-시간-순서-교환-검산)에서 입력과 검증 범위를 확인한다.

## R7868 입력별 구별력을 더한 재실행 선택 미달

[실험 기록](experience-trust-followup.md#r7868-입력별-구별력을-더한-재실행-선택-미달)에서 입력과 검증 범위를 확인한다.

## R7869 구별력 학습과 한 건 재실행의 독립 대조

[실험 기록](experience-trust-followup.md#r7869-구별력-학습과-한-건-재실행의-독립-대조)에서 입력과 검증 범위를 확인한다.

## R7871 세 건 차이에서만 순서를 바꾸는 제한 통과

[실험 기록](experience-trust-followup.md#r7871-세-건-차이에서만-순서를-바꾸는-제한-통과)에서 입력과 검증 범위를 확인한다.

## R7872 정수 이항 가중치와 전수 순서 교환 검산

[실험 기록](experience-trust-followup.md#r7872-정수-이항-가중치와-전수-순서-교환-검산)에서 입력과 검증 범위를 확인한다.

## R7874 통합 기억을 더한 효과와 개별 채널의 한계

[실험 기록](experience-trust-followup.md#r7874-통합-기억을-더한-효과와-개별-채널의-한계)에서 입력과 검증 범위를 확인한다.

## R7875 개별 경로의 판독 합과 양방향 답 변화 검산

[실험 기록](experience-trust-followup.md#r7875-개별-경로의-판독-합과-양방향-답-변화-검산)에서 입력과 검증 범위를 확인한다.

## R7876 다시 실행한 기록의 순서와 대조 고정

[실험 기록](experience-trust-followup.md#r7876-다시-실행한-기록의-순서와-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7877 실제로 다시 실행한 응답을 최근 자리에 넣는 순서 채택, 선택 근거 강화 미달

[실험 기록](experience-trust-followup.md#r7877-실제로-다시-실행한-응답을-최근-자리에-넣는-순서-채택-선택-근거-강화-미달)에서 입력과 검증 범위를 확인한다.

## R7878 한 건의 재실행 위치와 시간 순서 검산

[실험 기록](experience-trust-followup.md#r7878-한-건의-재실행-위치와-시간-순서-검산)에서 입력과 검증 범위를 확인한다.

## R7879 관측 특징의 중복과 표시별 판정 고정

[실험 기록](experience-trust-followup.md#r7879-관측-특징의-중복과-표시별-판정-고정)에서 입력과 검증 범위를 확인한다.

## R7880 같은 입력 특징에서 원문 활용의 한계

[실험 기록](experience-trust-followup.md#r7880-같은-입력-특징에서-원문-활용의-한계)에서 입력과 검증 범위를 확인한다.

## R7881 정답 충돌과 0인 기억 신호 검산

[실험 기록](experience-trust-followup.md#r7881-정답-충돌과-0인-기억-신호-검산)에서 입력과 검증 범위를 확인한다.

## R7882 관측의 숫자와 위치를 보존하는 171개 특징과 새 도구 64개

[실험 기록](experience-trust-followup.md#r7882-관측의-숫자와-위치를-보존하는-171개-특징과-새-도구-64개)에서 입력과 검증 범위를 확인한다.

## R7883 Qwen3.5 0.8B Base에서 숫자 특징을 추가한 내부 쓰기와 재실행

[실험 기록](experience-trust-followup.md#r7883-qwen35-08b-base에서-숫자-특징을-추가한-내부-쓰기와-재실행)에서 입력과 검증 범위를 확인한다.

## R7884 Gemma 4 E2B에서 숫자 특징을 추가한 내부 쓰기와 재실행

[실험 기록](experience-trust-followup.md#r7884-gemma-4-e2b에서-숫자-특징을-추가한-내부-쓰기와-재실행)에서 입력과 검증 범위를 확인한다.

## R7885 두 방향의 정정과 열일곱 판독의 예측 고정

[실험 기록](experience-trust-followup.md#r7885-두-방향의-정정과-열일곱-판독의-예측-고정)에서 입력과 검증 범위를 확인한다.

## R7888 선행 실험의 입력 소실과 새 도구의 충돌 진단 고정

[실험 기록](experience-trust-followup.md#r7888-선행-실험의-입력-소실과-새-도구의-충돌-진단-고정)에서 입력과 검증 범위를 확인한다.

## R7891 이전과 같은 선택으로 관측 한 건을 새로 확인하는 규칙 고정

[실험 기록](experience-trust-followup.md#r7891-이전과-같은-선택으로-관측-한-건을-새로-확인하는-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7894 재확인 출처에도 오류가 있을 때의 수용 기준 고정

[실험 기록](experience-trust-followup.md#r7894-재확인-출처에도-오류가-있을-때의-수용-기준-고정)에서 입력과 검증 범위를 확인한다.

## R7897 재확인 출처의 앞선 이력을 약화하는 확률 고정

[실험 기록](experience-trust-followup.md#r7897-재확인-출처의-앞선-이력을-약화하는-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7886 새 숫자 경로의 개선은 두 모델에서 각각 3건과 4건에 그쳤다

[실험 기록](experience-trust-followup.md#r7886-새-숫자-경로의-개선은-두-모델에서-각각-3건과-4건에-그쳤다)에서 입력과 검증 범위를 확인한다.

## R7887 수치 가설과 직접 계산 및 정정 검산

[실험 기록](experience-trust-followup.md#r7887-수치-가설과-직접-계산-및-정정-검산)에서 입력과 검증 범위를 확인한다.

## R7889 정보 소실을 막아도 정답이 되지는 않았다

[실험 기록](experience-trust-followup.md#r7889-정보-소실을-막아도-정답이-되지는-않았다)에서 입력과 검증 범위를 확인한다.

## R7890 같은 숫자의 판정 수와 정답 수 재검산

[실험 기록](experience-trust-followup.md#r7890-같은-숫자의-판정-수와-정답-수-재검산)에서 입력과 검증 범위를 확인한다.

## R7892 재실행 응답을 마지막에 반영하는 효과를 새 도구에서 재현했다

[실험 기록](experience-trust-followup.md#r7892-재실행-응답을-마지막에-반영하는-효과를-새-도구에서-재현했다)에서 입력과 검증 범위를 확인한다.

## R7893 출처별 확인 선택부터 다시 계산한 재현 검산

[실험 기록](experience-trust-followup.md#r7893-출처별-확인-선택부터-다시-계산한-재현-검산)에서 입력과 검증 범위를 확인한다.

## R7895 재확인의 오류가 많을 때 새 응답의 비중을 줄이는 효과

[실험 기록](experience-trust-followup.md#r7895-재확인의-오류가-많을-때-새-응답의-비중을-줄이는-효과)에서 입력과 검증 범위를 확인한다.

## R7896 세 출처의 정수 확률과 양쪽 기록의 기여 검산

[실험 기록](experience-trust-followup.md#r7896-세-출처의-정수-확률과-양쪽-기록의-기여-검산)에서 입력과 검증 범위를 확인한다.

## R7898 초기 이력까지 반영한 확률 추정은 최근 네 건 사용과 비슷했다

[실험 기록](experience-trust-followup.md#r7898-초기-이력까지-반영한-확률-추정은-최근-네-건-사용과-비슷했다)에서 입력과 검증 범위를 확인한다.

## R7899 이력 변화와 확인 결과 수용에 대한 독립 검산

[실험 기록](experience-trust-followup.md#r7899-이력-변화와-확인-결과-수용에-대한-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7900 추론에서만 위치와 수치 표현을 가리는 새 도구 64개와 고정 가중치

[실험 기록](experience-trust-followup.md#r7900-추론에서만-위치와-수치-표현을-가리는-새-도구-64개와-고정-가중치)에서 입력과 검증 범위를 확인한다.

## R7901 Qwen3.5 0.8B Base에 저장한 경로와 동일한 정보 차단 적용

[실험 기록](experience-trust-followup.md#r7901-qwen35-08b-base에-저장한-경로와-동일한-정보-차단-적용)에서 입력과 검증 범위를 확인한다.

## R7902 Gemma 4 E2B에 저장한 경로와 동일한 정보 차단 적용

[실험 기록](experience-trust-followup.md#r7902-gemma-4-e2b에-저장한-경로와-동일한-정보-차단-적용)에서 입력과 검증 범위를 확인한다.

## R7903 두 모델의 열아홉 판독과 복원 판정 고정

[실험 기록](experience-trust-followup.md#r7903-두-모델의-열아홉-판독과-복원-판정-고정)에서 입력과 검증 범위를 확인한다.

## R7906 재확인 없이 신뢰도순으로 기존 두 기록만 쓰는 대조 고정

[실험 기록](experience-trust-followup.md#r7906-재확인-없이-신뢰도순으로-기존-두-기록만-쓰는-대조-고정)에서 입력과 검증 범위를 확인한다.

## R7909 과거 정정의 기여로 확인할지 건너뛸지 결정

[실험 기록](experience-trust-followup.md#r7909-과거-정정의-기여로-확인할지-건너뛸지-결정)에서 입력과 검증 범위를 확인한다.

## R7912 이력 변화가 확인 요청에 미치는 영향 고정

[실험 기록](experience-trust-followup.md#r7912-이력-변화가-확인-요청에-미치는-영향-고정)에서 입력과 검증 범위를 확인한다.

## R7904 추론에서 위치 특징을 차단한 효과는 기존 RTM을 넘지 못했다

[실험 기록](experience-trust-followup.md#r7904-추론에서-위치-특징을-차단한-효과는-기존-rtm을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R7905 두 표시의 예측과 양쪽 정정 및 정보 차단을 독립 검산

[실험 기록](experience-trust-followup.md#r7905-두-표시의-예측과-양쪽-정정-및-정보-차단을-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7907 신뢰도순 배치 효과가 재현됐으나 같은 순서로 항상 수용하는 대조와 차이는 작았다

[실험 기록](experience-trust-followup.md#r7907-신뢰도순-배치-효과가-재현됐으나-같은-순서로-항상-수용하는-대조와-차이는-작았다)에서 입력과 검증 범위를 확인한다.

## R7908 재확인을 쓰지 않는 순서 대조의 독립 검산

[실험 기록](experience-trust-followup.md#r7908-재확인을-쓰지-않는-순서-대조의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7910 호출률 9.80%p 감소와 확인 출처의 높은 오류에서 손실 축소

[실험 기록](experience-trust-followup.md#r7910-호출률-980p-감소와-확인-출처의-높은-오류에서-손실-축소)에서 입력과 검증 범위를 확인한다.

## R7911 세 행동의 예상 손실과 동률 분기 검산

[실험 기록](experience-trust-followup.md#r7911-세-행동의-예상-손실과-동률-분기-검산)에서 입력과 검증 범위를 확인한다.

## R7913 확인 출처의 순위가 뒤집히면 최근 4건을 쓰는 방식이 기준을 통과했다

[실험 기록](experience-trust-followup.md#r7913-확인-출처의-순위가-뒤집히면-최근-4건을-쓰는-방식이-기준을-통과했다)에서 입력과 검증 범위를 확인한다.

## R7914 확인 출처의 과거 8건과 최근 4건에 대한 분수 검산

[실험 기록](experience-trust-followup.md#r7914-확인-출처의-과거-8건과-최근-4건에-대한-분수-검산)에서 입력과 검증 범위를 확인한다.

## R7915 두 경로의 동일 입력별 판정 차 고정

[실험 기록](experience-trust-followup.md#r7915-두-경로의-동일-입력별-판정-차-고정)에서 입력과 검증 범위를 확인한다.

## R7916 선택자에게 답까지 보여 줘도 Gemma의 차단한 두 경로는 기준에 미달한다

[실험 기록](experience-trust-followup.md#r7916-선택자에게-답까지-보여-줘도-gemma의-차단한-두-경로는-기준에-미달한다)에서 입력과 검증 범위를 확인한다.

## R7917 모든 고정 판정 차이와 통계 하한 검산

[실험 기록](experience-trust-followup.md#r7917-모든-고정-판정-차이와-통계-하한-검산)에서 입력과 검증 범위를 확인한다.

## R7918 일곱 후보가 공유할 학습·시험 입력 고정

[실험 기록](experience-trust-followup.md#r7918-일곱-후보가-공유할-학습시험-입력-고정)에서 입력과 검증 범위를 확인한다.

## R7924 독립 이력 변화에 따른 호출 확률 고정

[실험 기록](experience-trust-followup.md#r7924-독립-이력-변화에-따른-호출-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7925 과거 8건의 가중치를 4분의 1로 고정하는 규칙 미달

[실험 기록](experience-trust-followup.md#r7925-과거-8건의-가중치를-4분의-1로-고정하는-규칙-미달)에서 입력과 검증 범위를 확인한다.

## R7926 정수 확률과 두 위치의 판정 차로 독립 검산

[실험 기록](experience-trust-followup.md#r7926-정수-확률과-두-위치의-판정-차로-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7927 세 가지 연속성 가정의 선택 확률 고정

[실험 기록](experience-trust-followup.md#r7927-세-가지-연속성-가정의-선택-확률-고정)에서 입력과 검증 범위를 확인한다.

## R7928 모수 연속성이 없는 경우와 지속되는 경우의 차이

[실험 기록](experience-trust-followup.md#r7928-모수-연속성이-없는-경우와-지속되는-경우의-차이)에서 입력과 검증 범위를 확인한다.

## R7929 세 분포에서 가능한 이력별 최저 손실 독립 합산

[실험 기록](experience-trust-followup.md#r7929-세-분포에서-가능한-이력별-최저-손실-독립-합산)에서 입력과 검증 범위를 확인한다.

## R7930 새 도구 64개와 두 구현의 반환값 고정

[실험 기록](experience-trust-followup.md#r7930-새-도구-64개와-두-구현의-반환값-고정)에서 입력과 검증 범위를 확인한다.

## R7936 출처가 그대로이거나 달라질 때의 최대 기회손실을 줄이는 규칙 고정

[실험 기록](experience-trust-followup.md#r7936-출처가-그대로이거나-달라질-때의-최대-기회손실을-줄이는-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7919 Qwen에서 상태를 공유한 일곱 학습 경로와 세 편집 조건 수집

[실험 기록](experience-trust-followup.md#r7919-qwen에서-상태를-공유한-일곱-학습-경로와-세-편집-조건-수집)에서 입력과 검증 범위를 확인한다.

## R7920 Gemma에서 신뢰도에 따른 쓰기와 정정 결과 수집

[실험 기록](experience-trust-followup.md#r7920-gemma에서-신뢰도에-따른-쓰기와-정정-결과-수집)에서 입력과 검증 범위를 확인한다.

## R7921 신뢰도 세 조건의 판정과 이력별 혼합 비율 고정

[실험 기록](experience-trust-followup.md#r7921-신뢰도-세-조건의-판정과-이력별-혼합-비율-고정)에서 입력과 검증 범위를 확인한다.

## R7937 지속성을 모를 때 두 끝의 기회손실을 같게 만든 결과

[실험 기록](experience-trust-followup.md#r7937-지속성을-모를-때-두-끝의-기회손실을-같게-만든-결과)에서 입력과 검증 범위를 확인한다.

## R7938 이력별 최소 손실에서 독립적으로 계산한 하한과 대조

[실험 기록](experience-trust-followup.md#r7938-이력별-최소-손실에서-독립적으로-계산한-하한과-대조)에서 입력과 검증 범위를 확인한다.

## R7922 같은 가중치의 중립 입력보다 개선했지만 재훈련 대조와 직접 계산 기준 미달

[실험 기록](experience-trust-followup.md#r7922-같은-가중치의-중립-입력보다-개선했지만-재훈련-대조와-직접-계산-기준-미달)에서 입력과 검증 범위를 확인한다.

## R7923 신뢰도별 훈련 질량과 판정 및 대조 재계산

[실험 기록](experience-trust-followup.md#r7923-신뢰도별-훈련-질량과-판정-및-대조-재계산)에서 입력과 검증 범위를 확인한다.

## R7939 169가지 검증 이력에서 각 경로가 사용할 신뢰도 입력 고정

[실험 기록](experience-trust-followup.md#r7939-169가지-검증-이력에서-각-경로가-사용할-신뢰도-입력-고정)에서 입력과 검증 범위를 확인한다.

## R7931 Qwen에서 독립 도구의 신뢰도별 예측과 정정 수집

[실험 기록](experience-trust-followup.md#r7931-qwen에서-독립-도구의-신뢰도별-예측과-정정-수집)에서 입력과 검증 범위를 확인한다.

## R7932 Gemma에서 독립 도구의 신뢰도별 예측과 정정 수집

[실험 기록](experience-trust-followup.md#r7932-gemma에서-독립-도구의-신뢰도별-예측과-정정-수집)에서 입력과 검증 범위를 확인한다.

## R7933 새 도구의 판정 고정과 가중치 대조

[실험 기록](experience-trust-followup.md#r7933-새-도구의-판정-고정과-가중치-대조)에서 입력과 검증 범위를 확인한다.

## R7934 새 도구에서 중립 기준 대비 향상과 강한 대조 대비 미달

[실험 기록](experience-trust-followup.md#r7934-새-도구에서-중립-기준-대비-향상과-강한-대조-대비-미달)에서 입력과 검증 범위를 확인한다.

## R7935 새 자료의 정정과 일반 문장 및 판정 검산

[실험 기록](experience-trust-followup.md#r7935-새-자료의-정정과-일반-문장-및-판정-검산)에서 입력과 검증 범위를 확인한다.

## R7940 판독별 신뢰도 보정은 기존 규칙을 넘는 최소 개선폭 미달

[실험 기록](experience-trust-followup.md#r7940-판독별-신뢰도-보정은-기존-규칙을-넘는-최소-개선폭-미달)에서 입력과 검증 범위를 확인한다.

## R7941 169개 이력별 선택과 확정 판정의 독립 검산

[실험 기록](experience-trust-followup.md#r7941-169개-이력별-선택과-확정-판정의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7942 세 신뢰도 입력에 대한 도구별 평균 정답률 고정

[실험 기록](experience-trust-followup.md#r7942-세-신뢰도-입력에-대한-도구별-평균-정답률-고정)에서 입력과 검증 범위를 확인한다.

## R7943 같은 판정에서 입력만 바꿔서는 두 모델 모두 릿지 기준에 미달

[실험 기록](experience-trust-followup.md#r7943-같은-판정에서-입력만-바꿔서는-두-모델-모두-릿지-기준에-미달)에서 입력과 검증 범위를 확인한다.

## R7944 세 정보 조건에서 가능한 선택의 상한을 정수로 독립 검산

[실험 기록](experience-trust-followup.md#r7944-세-정보-조건에서-가능한-선택의-상한을-정수로-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7945 훈련 표시 쌍과 세 기억을 분리하는 경로 고정

[실험 기록](experience-trust-followup.md#r7945-훈련-표시-쌍과-세-기억을-분리하는-경로-고정)에서 입력과 검증 범위를 확인한다.

## R7946 Qwen에서 세 개의 인코더와 제거 판정 수집

[실험 기록](experience-trust-followup.md#r7946-qwen에서-세-개의-인코더와-제거-판정-수집)에서 입력과 검증 범위를 확인한다.

## R7947 Gemma에서 같은 제약의 분리 학습과 정정 확인

[실험 기록](experience-trust-followup.md#r7947-gemma에서-같은-제약의-분리-학습과-정정-확인)에서 입력과 검증 범위를 확인한다.

## R7948 새 구조와 기존 대조를 포함해 17개 경로의 판정 고정

[실험 기록](experience-trust-followup.md#r7948-새-구조와-기존-대조를-포함해-17개-경로의-판정-고정)에서 입력과 검증 범위를 확인한다.

## R7951 두 출처의 검증 이력 169쌍에서 다섯 가지 재확인 선택 고정

[실험 기록](experience-trust-followup.md#r7951-두-출처의-검증-이력-169쌍에서-다섯-가지-재확인-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7954 재실행의 오류까지 고려한 이력 2197가지에서 같은 호출 예산 고정

[실험 기록](experience-trust-followup.md#r7954-재실행의-오류까지-고려한-이력-2197가지에서-같은-호출-예산-고정)에서 입력과 검증 범위를 확인한다.

## R7949 분리한 세 기억의 내부 쓰기 판정

[실험 기록](experience-trust-followup.md#r7949-분리한-세-기억의-내부-쓰기-판정)에서 입력과 검증 범위를 확인한다.

## R7950 세 경로와 표시 쌍 판정 독립 검산

[실험 기록](experience-trust-followup.md#r7950-세-경로와-표시-쌍-판정-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7952 정확한 확인 한 번의 배정 결과

[실험 기록](experience-trust-followup.md#r7952-정확한-확인-한-번의-배정-결과)에서 입력과 검증 범위를 확인한다.

## R7953 정확한 확인의 선택과 정정 검산

[실험 기록](experience-trust-followup.md#r7953-정확한-확인의-선택과-정정-검산)에서 입력과 검증 범위를 확인한다.

## R7955 대체 출처가 틀릴 때 재검증의 득실

[실험 기록](experience-trust-followup.md#r7955-대체-출처가-틀릴-때-재검증의-득실)에서 입력과 검증 범위를 확인한다.

## R7956 재확인 실패 가능성과 호출 예산 검산

[실험 기록](experience-trust-followup.md#r7956-재확인-실패-가능성과-호출-예산-검산)에서 입력과 검증 범위를 확인한다.

## R7957 실제 반환값을 구별할 수 있는 위치 고정

[실험 기록](experience-trust-followup.md#r7957-실제-반환값을-구별할-수-있는-위치-고정)에서 입력과 검증 범위를 확인한다.

## R7958 정확한 정정 후의 손해와 이득

[실험 기록](experience-trust-followup.md#r7958-정확한-정정-후의-손해와-이득)에서 입력과 검증 범위를 확인한다.

## R7959 정정의 두 항을 정수 확률 질량으로 검산

[실험 기록](experience-trust-followup.md#r7959-정정의-두-항을-정수-확률-질량으로-검산)에서 입력과 검증 범위를 확인한다.

## R7960 검증을 받은 출처의 신뢰도 갱신 규칙 고정

[실험 기록](experience-trust-followup.md#r7960-검증을-받은-출처의-신뢰도-갱신-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7961 확인한 출처의 이력을 갱신한 결과

[실험 기록](experience-trust-followup.md#r7961-확인한-출처의-이력을-갱신한-결과)에서 입력과 검증 범위를 확인한다.

## R7962 확인 후의 신뢰도와 재배정 방지 검산

[실험 기록](experience-trust-followup.md#r7962-확인-후의-신뢰도와-재배정-방지-검산)에서 입력과 검증 범위를 확인한다.

## R7963 분야를 분리한 재확인 가치 학습과 선택 고정

[실험 기록](experience-trust-followup.md#r7963-분야를-분리한-재확인-가치-학습과-선택-고정)에서 입력과 검증 범위를 확인한다.

## R7964 학습한 위치 선택과 직접 계산의 비교

[실험 기록](experience-trust-followup.md#r7964-학습한-위치-선택과-직접-계산의-비교)에서 입력과 검증 범위를 확인한다.

## R7965 교차 적합의 목적 함수와 네 분야 묶음 검산

[실험 기록](experience-trust-followup.md#r7965-교차-적합의-목적-함수와-네-분야-묶음-검산)에서 입력과 검증 범위를 확인한다.

## R7966 새 도구 64개와 재확인 선택 규칙 여섯 개 고정

[실험 기록](experience-trust-followup.md#r7966-새-도구-64개와-재확인-선택-규칙-여섯-개-고정)에서 입력과 검증 범위를 확인한다.

## R7967 고정한 Qwen의 새 도구 판독

[실험 기록](experience-trust-followup.md#r7967-고정한-qwen의-새-도구-판독)에서 입력과 검증 범위를 확인한다.

## R7968 고정한 Gemma의 새 도구 판독

[실험 기록](experience-trust-followup.md#r7968-고정한-gemma의-새-도구-판독)에서 입력과 검증 범위를 확인한다.

## R7969 새 도구 판정과 여섯 가지 재확인 배정 고정

[실험 기록](experience-trust-followup.md#r7969-새-도구-판정과-여섯-가지-재확인-배정-고정)에서 입력과 검증 범위를 확인한다.

## R7972 새 값을 받아들이거나 거절할 규칙 고정

[실험 기록](experience-trust-followup.md#r7972-새-값을-받아들이거나-거절할-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7970 새 도구에서의 재확인 위치 학습 결과

[실험 기록](experience-trust-followup.md#r7970-새-도구에서의-재확인-위치-학습-결과)에서 입력과 검증 범위를 확인한다.

## R7971 학습과 새 도구 적용의 독립 검산

[실험 기록](experience-trust-followup.md#r7971-학습과-새-도구-적용의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7973 응답 수용과 거절의 새 도구 성능

[실험 기록](experience-trust-followup.md#r7973-응답-수용과-거절의-새-도구-성능)에서 입력과 검증 범위를 확인한다.

## R7974 수용 비율과 기록 대체의 독립 검산

[실험 기록](experience-trust-followup.md#r7974-수용-비율과-기록-대체의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R7975 같은 확인과 수용에서 요소를 지운 대조 구성

[실험 기록](experience-trust-followup.md#r7975-같은-확인과-수용에서-요소를-지운-대조-구성)에서 입력과 검증 범위를 확인한다.

## R7976 관계 경로를 지운 손실과 전체 성능의 차이

[실험 기록](experience-trust-followup.md#r7976-관계-경로를-지운-손실과-전체-성능의-차이)에서 입력과 검증 범위를 확인한다.

## R7977 확인 여부와 분야 구성에 따른 통합 경로 기여 검산

[실험 기록](experience-trust-followup.md#r7977-확인-여부와-분야-구성에-따른-통합-경로-기여-검산)에서 입력과 검증 범위를 확인한다.

## R7978 과거와 최근의 쓰기를 선택할 회귀식 고정

[실험 기록](experience-trust-followup.md#r7978-과거와-최근의-쓰기를-선택할-회귀식-고정)에서 입력과 검증 범위를 확인한다.

## R7981 쓰기 선택의 독립 시험 자료 고정

[실험 기록](experience-trust-followup.md#r7981-쓰기-선택의-독립-시험-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7979 개별 쓰기 선택의 개발 자료 결과

[실험 기록](experience-trust-followup.md#r7979-개별-쓰기-선택의-개발-자료-결과)에서 입력과 검증 범위를 확인한다.

## R7980 개발 선택 검산과 적용 빈도

[실험 기록](experience-trust-followup.md#r7980-개발-선택-검산과-적용-빈도)에서 입력과 검증 범위를 확인한다.

## R7982 Qwen에서 개별 쓰기와 일반 문장 제어값 수집

[실험 기록](experience-trust-followup.md#r7982-qwen에서-개별-쓰기와-일반-문장-제어값-수집)에서 입력과 검증 범위를 확인한다.

## R7983 Gemma에서 같은 선택과 복원 조건 수집

[실험 기록](experience-trust-followup.md#r7983-gemma에서-같은-선택과-복원-조건-수집)에서 입력과 검증 범위를 확인한다.

## R7984 새 도구의 차단 선택과 판독 고정

[실험 기록](experience-trust-followup.md#r7984-새-도구의-차단-선택과-판독-고정)에서 입력과 검증 범위를 확인한다.

## R7985 새 도구에서 선택 차단의 이득이 재현되지 않았다

[실험 기록](experience-trust-followup.md#r7985-새-도구에서-선택-차단의-이득이-재현되지-않았다)에서 입력과 검증 범위를 확인한다.

## R7986 실제 반환값과 선택 판정을 다시 검산했다

[실험 기록](experience-trust-followup.md#r7986-실제-반환값과-선택-판정을-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R7987 같은 관측을 주는 버전 이력을 묶었다

[실험 기록](experience-trust-followup.md#r7987-같은-관측을-주는-버전-이력을-묶었다)에서 입력과 검증 범위를 확인한다.

## R7988 세 후보를 잘 고르면 더 높은 점수가 가능한 범위다

[실험 기록](experience-trust-followup.md#r7988-세-후보를-잘-고르면-더-높은-점수가-가능한-범위다)에서 입력과 검증 범위를 확인한다.

## R7989 정수 가중치와 반환값 쌍으로 상한을 검산했다

[실험 기록](experience-trust-followup.md#r7989-정수-가중치와-반환값-쌍으로-상한을-검산했다)에서 입력과 검증 범위를 확인한다.

## R7990 재확인 전후 판독을 결합하는 다섯 규칙 고정

[실험 기록](experience-trust-followup.md#r7990-재확인-전후-판독을-결합하는-다섯-규칙-고정)에서 입력과 검증 범위를 확인한다.

## R7991 신뢰도 가중 결합과 감사 횟수만으로 교체하는 방식의 비교

[실험 기록](experience-trust-followup.md#r7991-신뢰도-가중-결합과-감사-횟수만으로-교체하는-방식의-비교)에서 입력과 검증 범위를 확인한다.

## R7992 두 자료의 재확인 판정을 정수 이항계수로 검산했다

[실험 기록](experience-trust-followup.md#r7992-두-자료의-재확인-판정을-정수-이항계수로-검산했다)에서 입력과 검증 범위를 확인한다.

## R7993 같은 모델 문맥에서 두 기록의 쓰기만 바꾸는 시험 자료 고정

[실험 기록](experience-trust-followup.md#r7993-같은-모델-문맥에서-두-기록의-쓰기만-바꾸는-시험-자료-고정)에서 입력과 검증 범위를 확인한다.

## R7994 Qwen 같은 문맥에서 쓰기 벡터와 특징 결합 비교

[실험 기록](experience-trust-followup.md#r7994-qwen-같은-문맥에서-쓰기-벡터와-특징-결합-비교)에서 입력과 검증 범위를 확인한다.

## R7995 Gemma 같은 문맥에서 쓰기 벡터와 특징 결합 비교

[실험 기록](experience-trust-followup.md#r7995-gemma-같은-문맥에서-쓰기-벡터와-특징-결합-비교)에서 입력과 검증 범위를 확인한다.

## R7996 정정 전후의 기록에 대한 열다섯 가지 판정 고정

[실험 기록](experience-trust-followup.md#r7996-정정-전후의-기록에-대한-열다섯-가지-판정-고정)에서 입력과 검증 범위를 확인한다.

## R7997 같은 문맥에서 내부 쓰기 결합은 출력 결합과 거의 같은 판정을 했다

[실험 기록](experience-trust-followup.md#r7997-같은-문맥에서-내부-쓰기-결합은-출력-결합과-거의-같은-판정을-했다)에서 입력과 검증 범위를 확인한다.

## R7998 출처별 이력과 정답을 독립적으로 다시 세어 점수 차이의 상한을 확인했다

[실험 기록](experience-trust-followup.md#r7998-출처별-이력과-정답을-독립적으로-다시-세어-점수-차이의-상한을-확인했다)에서 입력과 검증 범위를 확인한다.

## R7999 두 관측에 공통인 계산식의 복잡도로 재확인 판정 고정

[실험 기록](experience-trust-followup.md#r7999-두-관측에-공통인-계산식의-복잡도로-재확인-판정-고정)에서 입력과 검증 범위를 확인한다.

## R8000 공통식의 단순성만으로는 기록의 신뢰도를 판단하기 어렵다

[실험 기록](experience-trust-followup.md#r8000-공통식의-단순성만으로는-기록의-신뢰도를-판단하기-어렵다)에서 입력과 검증 범위를 확인한다.

## R8001 두 입력에 동시에 적용한 식과 개발 점수를 독립 검산했다

[실험 기록](experience-trust-followup.md#r8001-두-입력에-동시에-적용한-식과-개발-점수를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8002 개별 기록과 통합 관계를 다르게 갱신할 새 도구와 선택 고정

[실험 기록](experience-trust-followup.md#r8002-개별-기록과-통합-관계를-다르게-갱신할-새-도구와-선택-고정)에서 입력과 검증 범위를 확인한다.

## R8003 새 도구에서 Qwen의 개별 기록과 관계를 분리해 실제 적용

[실험 기록](experience-trust-followup.md#r8003-새-도구에서-qwen의-개별-기록과-관계를-분리해-실제-적용)에서 입력과 검증 범위를 확인한다.

## R8004 Gemma의 같은 문맥에서 관계만 다르게 쓰는 변경과 복원

[실험 기록](experience-trust-followup.md#r8004-gemma의-같은-문맥에서-관계만-다르게-쓰는-변경과-복원)에서 입력과 검증 범위를 확인한다.

## R8005 개별 경험과 통합 관계의 조합 18개 판정 고정

[실험 기록](experience-trust-followup.md#r8005-개별-경험과-통합-관계의-조합-18개-판정-고정)에서 입력과 검증 범위를 확인한다.

## R8008 다른 기록의 신뢰도로 보정한 공통식 선택 고정

[실험 기록](experience-trust-followup.md#r8008-다른-기록의-신뢰도로-보정한-공통식-선택-고정)에서 입력과 검증 범위를 확인한다.

## R8006 통합 관계만 다른 기준으로 바꾸면 새 도구에서 보호 기준을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8006-통합-관계만-다른-기준으로-바꾸면-새-도구에서-보호-기준을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8007 실제 반환값과 18개 대안의 독립 검산

[실험 기록](experience-trust-followup.md#r8007-실제-반환값과-18개-대안의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8009 공통식의 신뢰도를 보정하면 감사만 쓸 때보다 조금 나아졌다

[실험 기록](experience-trust-followup.md#r8009-공통식의-신뢰도를-보정하면-감사만-쓸-때보다-조금-나아졌다)에서 입력과 검증 범위를 확인한다.

## R8010 보정의 선택 조건과 여덟 판독 결과 검산

[실험 기록](experience-trust-followup.md#r8010-보정의-선택-조건과-여덟-판독-결과-검산)에서 입력과 검증 범위를 확인한다.

## R8011 관측 가능한 감사 정보와 공통식 선호로 묶을 판정 차이 고정

[실험 기록](experience-trust-followup.md#r8011-관측-가능한-감사-정보와-공통식-선호로-묶을-판정-차이-고정)에서 입력과 검증 범위를 확인한다.

## R8012 감사와 공통식 우열만으로는 교체 선택의 허용 범위가 좁다

[실험 기록](experience-trust-followup.md#r8012-감사와-공통식-우열만으로는-교체-선택의-허용-범위가-좁다)에서 입력과 검증 범위를 확인한다.

## R8013 교체 결정의 상한을 정수 사건 수로 독립 검산했다

[실험 기록](experience-trust-followup.md#r8013-교체-결정의-상한을-정수-사건-수로-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8014 재확인 전에 감사 이력으로만 호출과 위치 배정 고정

[실험 기록](experience-trust-followup.md#r8014-재확인-전에-감사-이력으로만-호출과-위치-배정-고정)에서 입력과 검증 범위를 확인한다.

## R8015 감사 기록으로 재확인 위치를 정하고 일부 호출을 생략한 결과

[실험 기록](experience-trust-followup.md#r8015-감사-기록으로-재확인-위치를-정하고-일부-호출을-생략한-결과)에서 입력과 검증 범위를 확인한다.

## R8016 위치 선택과 호출비를 독립 검산했다

[실험 기록](experience-trust-followup.md#r8016-위치-선택과-호출비를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8017 분야와 출처 비중이 바뀌어도 지킬 목표를 고정했다

[실험 기록](experience-trust-followup.md#r8017-분야와-출처-비중이-바뀌어도-지킬-목표를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8018 분야만 바꾸면 호출을 아끼지만 출처가 항상 정확하면 절감이 사라진다

[실험 기록](experience-trust-followup.md#r8018-분야만-바꾸면-호출을-아끼지만-출처가-항상-정확하면-절감이-사라진다)에서 입력과 검증 범위를 확인한다.

## R8019 극점 열거와 이분법으로 분포 변화의 허용 범위를 확인했다

[실험 기록](experience-trust-followup.md#r8019-극점-열거와-이분법으로-분포-변화의-허용-범위를-확인했다)에서 입력과 검증 범위를 확인한다.

## R8020 도구별 두 수식의 중복을 점수와 분리해 고정했다

[실험 기록](experience-trust-followup.md#r8020-도구별-두-수식의-중복을-점수와-분리해-고정했다)에서 입력과 검증 범위를 확인한다.

## R8021 이전 수식을 제외해도 재확인을 생략한 손실은 작았으나 위치 선택의 이득은 사라졌다

[실험 기록](experience-trust-followup.md#r8021-이전-수식을-제외해도-재확인을-생략한-손실은-작았으나-위치-선택의-이득은-사라졌다)에서 입력과 검증 범위를 확인한다.

## R8022 수식 중복 제거 전후 도구별 여섯 배정과 여덟 판독을 검산했다

[실험 기록](experience-trust-followup.md#r8022-수식-중복-제거-전후-도구별-여섯-배정과-여덟-판독을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8023 지역별 도구의 두 확인 결과와 실제로 채울 인자를 고정했다

[실험 기록](experience-trust-followup.md#r8023-지역별-도구의-두-확인-결과와-실제로-채울-인자를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8024 Qwen의 확인 위치를 교체하고 전체 어휘로 인자를 생성했다

[실험 기록](experience-trust-followup.md#r8024-qwen의-확인-위치를-교체하고-전체-어휘로-인자를-생성했다)에서 입력과 검증 범위를 확인한다.

## R8025 Gemma에 같은 관측과 질문을 주고 경로와 수량을 생성했다

[실험 기록](experience-trust-followup.md#r8025-gemma에-같은-관측과-질문을-주고-경로와-수량을-생성했다)에서 입력과 검증 범위를 확인한다.

## R8026 두 모델의 생성 원문 384개를 고정하고 쌍별 차단 대조를 확인했다

[실험 기록](experience-trust-followup.md#r8026-두-모델의-생성-원문-384개를-고정하고-쌍별-차단-대조를-확인했다)에서 입력과 검증 범위를 확인한다.

## R8027 앞쪽 상태가 점수는 바꿨으나 정책 두 상태를 모두 맞힌 수량 쌍은 없었다

[실험 기록](experience-trust-followup.md#r8027-앞쪽-상태가-점수는-바꿨으나-정책-두-상태를-모두-맞힌-수량-쌍은-없었다)에서 입력과 검증 범위를 확인한다.

## R8028 두 경로의 허용 수량을 열거해 실제 요청 목표를 다시 검산했다

[실험 기록](experience-trust-followup.md#r8028-두-경로의-허용-수량을-열거해-실제-요청-목표를-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R8029 예시의 한 자리만 바꾸고 나머지 입력을 고정했다

[실험 기록](experience-trust-followup.md#r8029-예시의-한-자리만-바꾸고-나머지-입력을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8030 같은 Qwen에서 예시 수량을 2로 바꿔 다시 생성했다

[실험 기록](experience-trust-followup.md#r8030-같은-qwen에서-예시-수량을-2로-바꿔-다시-생성했다)에서 입력과 검증 범위를 확인한다.

## R8031 Gemma의 같은 블록과 같은 확인 상태에서 예시 수량을 바꿨다

[실험 기록](experience-trust-followup.md#r8031-gemma의-같은-블록과-같은-확인-상태에서-예시-수량을-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8032 생성 요청 384건과 예시 숫자가 바뀐 위치를 고정했다

[실험 기록](experience-trust-followup.md#r8032-생성-요청-384건과-예시-숫자가-바뀐-위치를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8033 정답과 무관한 예시 숫자 한 자리가 실제 요청 수량을 바꿨다

[실험 기록](experience-trust-followup.md#r8033-정답과-무관한-예시-숫자-한-자리가-실제-요청-수량을-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8034 두 예시 조건의 수량과 실제 승인 및 목표를 독립 검산했다

[실험 기록](experience-trust-followup.md#r8034-두-예시-조건의-수량과-실제-승인-및-목표를-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8035 형식 예시에서만 경로명과 수량을 빈칸으로 바꿨다

[실험 기록](experience-trust-followup.md#r8035-형식-예시에서만-경로명과-수량을-빈칸으로-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8036 Qwen에서 실제 값이 없는 서식으로 192건을 생성했다

[실험 기록](experience-trust-followup.md#r8036-qwen에서-실제-값이-없는-서식으로-192건을-생성했다)에서 입력과 검증 범위를 확인한다.

## R8037 Gemma에서 같은 예시 변경과 원래 상태 복원을 실행했다

[실험 기록](experience-trust-followup.md#r8037-gemma에서-같은-예시-변경과-원래-상태-복원을-실행했다)에서 입력과 검증 범위를 확인한다.

## R8038 서식만 바꾼 두 모델에서 확인 상태까지의 입력과 384개 생성을 고정했다

[실험 기록](experience-trust-followup.md#r8038-서식만-바꾼-두-모델에서-확인-상태까지의-입력과-384개-생성을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8039 서식의 빈칸도 복사해 두 인자 생성이 모두 실패했다

[실험 기록](experience-trust-followup.md#r8039-서식의-빈칸도-복사해-두-인자-생성이-모두-실패했다)에서 입력과 검증 범위를 확인한다.

## R8040 두 구체적 예시와 비교하고 빈칸 조건의 판정을 다시 점검했다

[실험 기록](experience-trust-followup.md#r8040-두-구체적-예시와-비교하고-빈칸-조건의-판정을-다시-점검했다)에서 입력과 검증 범위를 확인한다.

## R8041 추가 확인 후에도 같은 관측에 서로 다른 최적 행동이 남는 지역 정책을 고정했다

[실험 기록](experience-trust-followup.md#r8041-추가-확인-후에도-같은-관측에-서로-다른-최적-행동이-남는-지역-정책을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8042 Qwen에 네 슬롯과 출력 대조를 같은 배치로 학습했다

[실험 기록](experience-trust-followup.md#r8042-qwen에-네-슬롯과-출력-대조를-같은-배치로-학습했다)에서 입력과 검증 범위를 확인한다.

## R8043 Gemma 11번 블록의 개별 기록과 공동 표현을 학습했다

[실험 기록](experience-trust-followup.md#r8043-gemma-11번-블록의-개별-기록과-공동-표현을-학습했다)에서 입력과 검증 범위를 확인한다.

## R8044 남부의 경로와 수량 예측 및 다섯 직접 계산 대조를 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r8044-남부의-경로와-수량-예측-및-다섯-직접-계산-대조를-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8047 과거가 필요하거나 필요 없는 상황의 짝을 고정했다

[실험 기록](experience-trust-followup.md#r8047-과거가-필요하거나-필요-없는-상황의-짝을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8045 Gemma는 현재의 추가 확인을 쓰지만 과거 이력을 조건에 맞게 이용하지 못했다

[실험 기록](experience-trust-followup.md#r8045-gemma는-현재의-추가-확인을-쓰지만-과거-이력을-조건에-맞게-이용하지-못했다)에서 입력과 검증 범위를 확인한다.

## R8046 지역별 최대 효용과 선택 상한을 독립 계산했다

[실험 기록](experience-trust-followup.md#r8046-지역별-최대-효용과-선택-상한을-독립-계산했다)에서 입력과 검증 범위를 확인한다.

## R8048 모호한 정책에서 과거만 뒤집어도 두 모델의 실제 선택은 유지됐다

[실험 기록](experience-trust-followup.md#r8048-모호한-정책에서-과거만-뒤집어도-두-모델의-실제-선택은-유지됐다)에서 입력과 검증 범위를 확인한다.

## R8049 관측이 같은 행과 과거 반전 행을 원래 필드로 다시 짝지었다

[실험 기록](experience-trust-followup.md#r8049-관측이-같은-행과-과거-반전-행을-원래-필드로-다시-짝지었다)에서 입력과 검증 범위를 확인한다.

## R8050 공동 슬롯의 입력 곱 10개를 추가하고 동일한 첫 예측을 확인했다

[실험 기록](experience-trust-followup.md#r8050-공동-슬롯의-입력-곱-10개를-추가하고-동일한-첫-예측을-확인했다)에서 입력과 검증 범위를 확인한다.

## R8051 Qwen 공동 슬롯에 관측의 곱을 넣고 두 가지 위치를 학습했다

[실험 기록](experience-trust-followup.md#r8051-qwen-공동-슬롯에-관측의-곱을-넣고-두-가지-위치를-학습했다)에서 입력과 검증 범위를 확인한다.

## R8052 Gemma에서 같은 조합 항의 영향을 검사했다

[실험 기록](experience-trust-followup.md#r8052-gemma에서-같은-조합-항의-영향을-검사했다)에서 입력과 검증 범위를 확인한다.

## R8053 기존 구조와 입력 및 학습 조건을 대조해 새 예측을 저장했다

[실험 기록](experience-trust-followup.md#r8053-기존-구조와-입력-및-학습-조건을-대조해-새-예측을-저장했다)에서 입력과 검증 범위를 확인한다.

## R8054 공동 슬롯에서 입력 곱을 학습해도 두 모델의 최종 요청은 그대로였다

[실험 기록](experience-trust-followup.md#r8054-공동-슬롯에서-입력-곱을-학습해도-두-모델의-최종-요청은-그대로였다)에서 입력과 검증 범위를 확인한다.

## R8055 관측 간 곱을 추가한 구조에서 통제 조건과 점수를 검산했다

[실험 기록](experience-trust-followup.md#r8055-관측-간-곱을-추가한-구조에서-통제-조건과-점수를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8056 두 인자 각각을 선택하기 직전의 네 위치를 고정했다

[실험 기록](experience-trust-followup.md#r8056-두-인자-각각을-선택하기-직전의-네-위치를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8057 Qwen의 두 인자를 결정하기 직전에 기억을 넣었다

[실험 기록](experience-trust-followup.md#r8057-qwen의-두-인자를-결정하기-직전에-기억을-넣었다)에서 입력과 검증 범위를 확인한다.

## R8058 Gemma의 입력을 그대로 두고 기억을 쓰는 위치를 옮겼다

[실험 기록](experience-trust-followup.md#r8058-gemma의-입력을-그대로-두고-기억을-쓰는-위치를-옮겼다)에서 입력과 검증 범위를 확인한다.

## R8059 위치 변경의 영향을 받지 않아야 할 세 대조의 선택을 대조했다

[실험 기록](experience-trust-followup.md#r8059-위치-변경의-영향을-받지-않아야-할-세-대조의-선택을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8060 선택 직전의 쓰기에서 Qwen은 현재 두 확인으로 풀리는 정책을 모두 맞혔다

[실험 기록](experience-trust-followup.md#r8060-선택-직전의-쓰기에서-qwen은-현재-두-확인으로-풀리는-정책을-모두-맞혔다)에서 입력과 검증 범위를 확인한다.

## R8061 위치 변경과 세 대조의 불변성을 확인하고 정책 판정을 다시 계산했다

[실험 기록](experience-trust-followup.md#r8061-위치-변경과-세-대조의-불변성을-확인하고-정책-판정을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8062 관측이 같은 북부 수량 사례를 두 쌍씩 함께 학습하도록 순서를 고정했다

[실험 기록](experience-trust-followup.md#r8062-관측이-같은-북부-수량-사례를-두-쌍씩-함께-학습하도록-순서를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8063 Qwen에서 관측이 같은 사례를 함께 학습했다

[실험 기록](experience-trust-followup.md#r8063-qwen에서-관측이-같은-사례를-함께-학습했다)에서 입력과 검증 범위를 확인한다.

## R8064 Gemma에서 같은 사례 묶음으로 두 읽기 방식을 학습했다

[실험 기록](experience-trust-followup.md#r8064-gemma에서-같은-사례-묶음으로-두-읽기-방식을-학습했다)에서 입력과 검증 범위를 확인한다.

## R8065 수량 학습 순서 외의 입력과 두 대조를 확인해 원본을 고정했다

[실험 기록](experience-trust-followup.md#r8065-수량-학습-순서-외의-입력과-두-대조를-확인해-원본을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8066 같은 관측을 함께 학습하자 Gemma에서 과거의 의미에 따라 수량을 바꿨다

[실험 기록](experience-trust-followup.md#r8066-같은-관측을-함께-학습하자-gemma에서-과거의-의미에-따라-수량을-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8067 북부의 학습 배치를 복원하고 승인과 조건부 선택을 별도로 검산했다

[실험 기록](experience-trust-followup.md#r8067-북부의-학습-배치를-복원하고-승인과-조건부-선택을-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8068 이미 고정한 요청과 지역 정책에서 과거의 조건부 신뢰도만 바꿨다

[실험 기록](experience-trust-followup.md#r8068-이미-고정한-요청과-지역-정책에서-과거의-조건부-신뢰도만-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8069 과거와 표지가 주는 판단이 맞을 확률이 절반을 넘을 때 이득이 났다

[실험 기록](experience-trust-followup.md#r8069-과거와-표지가-주는-판단이-맞을-확률이-절반을-넘을-때-이득이-났다)에서 입력과 검증 범위를 확인한다.

## R8070 각 조건의 질량을 정수로 다시 세어 신뢰도별 차이를 확인했다

[실험 기록](experience-trust-followup.md#r8070-각-조건의-질량을-정수로-다시-세어-신뢰도별-차이를-확인했다)에서 입력과 검증 범위를 확인한다.

## R8071 초기화 세 가지로 두 수량 학습 순서를 짝지었다

[실험 기록](experience-trust-followup.md#r8071-초기화-세-가지로-두-수량-학습-순서를-짝지었다)에서 입력과 검증 범위를 확인한다.

## R8077 앞선 확인만 사용한 여섯 가지 제어의 행동을 고정했다

[실험 기록](experience-trust-followup.md#r8077-앞선-확인만-사용한-여섯-가지-제어의-행동을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8078 별도 확인은 유용했지만 보류 방식이 전송별 최신 확인을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8078-별도-확인은-유용했지만-보류-방식이-전송별-최신-확인을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8079 독립 필터와 정수 행동으로 확인의 인과 순서와 구간을 검산했다

[실험 기록](experience-trust-followup.md#r8079-독립-필터와-정수-행동으로-확인의-인과-순서와-구간을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8072 Qwen에서 세 초기값과 두 학습 순서의 원본을 수집했다

[실험 기록](experience-trust-followup.md#r8072-qwen에서-세-초기값과-두-학습-순서의-원본을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8080 새 환경에서 동일한 15개 독립 확인을 직전 또는 직후에 적용했다

[실험 기록](experience-trust-followup.md#r8080-새-환경에서-동일한-15개-독립-확인을-직전-또는-직후에-적용했다)에서 입력과 검증 범위를 확인한다.

## R8081 묶음 직전의 확인이 Gemma의 전환 직후 정답률을 높였다

[실험 기록](experience-trust-followup.md#r8081-묶음-직전의-확인이-gemma의-전환-직후-정답률을-높였다)에서 입력과 검증 범위를 확인한다.

## R8082 확인 응답을 먼저 반영한 확률과 실제 요청을 검산했다

[실험 기록](experience-trust-followup.md#r8082-확인-응답을-먼저-반영한-확률과-실제-요청을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8073 Gemma에서도 세 초기값으로 두 학습 순서를 반복했다

[실험 기록](experience-trust-followup.md#r8073-gemma에서도-세-초기값으로-두-학습-순서를-반복했다)에서 입력과 검증 범위를 확인한다.

## R8074 학습 전 가중치와 두 수량 순서의 대응을 확인하고 모든 선택을 고정했다

[실험 기록](experience-trust-followup.md#r8074-학습-전-가중치와-두-수량-순서의-대응을-확인하고-모든-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8083 세 초기값의 행동을 새 환경의 직전과 직후 확인에 연결했다

[실험 기록](experience-trust-followup.md#r8083-세-초기값의-행동을-새-환경의-직전과-직후-확인에-연결했다)에서 입력과 검증 범위를 확인한다.

## R8075 공개 입력이 같은 사례를 묶은 효과는 초기값에 따라 달랐다

[실험 기록](experience-trust-followup.md#r8075-공개-입력이-같은-사례를-묶은-효과는-초기값에-따라-달랐다)에서 입력과 검증 범위를 확인한다.

## R8076 시드별 학습 순서와 조건부 선택을 별도 계수로 검산했다

[실험 기록](experience-trust-followup.md#r8076-시드별-학습-순서와-조건부-선택을-별도-계수로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8084 확인 시점의 수치 기준을 새 초기화 표본에서 넘긴 조합은 없었다

[실험 기록](experience-trust-followup.md#r8084-확인-시점의-수치-기준을-새-초기화-표본에서-넘긴-조합은-없었다)에서 입력과 검증 범위를 확인한다.

## R8085 동일한 확인과 공개 관측을 받는 직접 계산까지 대조했다

[실험 기록](experience-trust-followup.md#r8085-동일한-확인과-공개-관측을-받는-직접-계산까지-대조했다)에서 입력과 검증 범위를 확인한다.

## R8086 같은 요청에 두 서비스의 실제 확인 기록을 결합하는 새 과제를 고정했다

[실험 기록](experience-trust-followup.md#r8086-같은-요청에-두-서비스의-실제-확인-기록을-결합하는-새-과제를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8087 Qwen에 동일한 문장과 확인 정보를 주고 두 위치에서 학습했다

[실험 기록](experience-trust-followup.md#r8087-qwen에-동일한-문장과-확인-정보를-주고-두-위치에서-학습했다)에서 입력과 검증 범위를 확인한다.

## R8088 Gemma의 문장 평균을 전체 유효 토큰에서 구한 뒤 같은 시험을 실행했다

[실험 기록](experience-trust-followup.md#r8088-gemma의-문장-평균을-전체-유효-토큰에서-구한-뒤-같은-시험을-실행했다)에서 입력과 검증 범위를 확인한다.

## R8089 남부의 두 인자 예측과 아홉 직접 계산을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r8089-남부의-두-인자-예측과-아홉-직접-계산을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8092 같은 계수로 기록을 고른 뒤 직접 계산하는 경로를 추가로 고정했다

[실험 기록](experience-trust-followup.md#r8092-같은-계수로-기록을-고른-뒤-직접-계산하는-경로를-추가로-고정했다)에서 입력과 검증 범위를 확인한다.

## R8095 추가 확인을 쓸 여덟 쌍을 신호별로 먼저 정했다

[실험 기록](experience-trust-followup.md#r8095-추가-확인을-쓸-여덟-쌍을-신호별로-먼저-정했다)에서 입력과 검증 범위를 확인한다.

## R8098 새 서비스 32쌍과 첫 기록의 순서를 독립적으로 정했다

[실험 기록](experience-trust-followup.md#r8098-새-서비스-32쌍과-첫-기록의-순서를-독립적으로-정했다)에서 입력과 검증 범위를 확인한다.

## R8090 Gemma는 외부 투영을 앞섰으나 최강 직접 계산에 못 미쳤다

[실험 기록](experience-trust-followup.md#r8090-gemma는-외부-투영을-앞섰으나-최강-직접-계산에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R8091 허용 행동과 직접 대조를 재구성해 주 지표와 구간을 검산했다

[실험 기록](experience-trust-followup.md#r8091-허용-행동과-직접-대조를-재구성해-주-지표와-구간을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8093 Qwen은 선택한 경험을 쓰는 단계에서 잃었고 Gemma는 대부분 유지했다

[실험 기록](experience-trust-followup.md#r8093-qwen은-선택한-경험을-쓰는-단계에서-잃었고-gemma는-대부분-유지했다)에서 입력과 검증 범위를 확인한다.

## R8094 기록 교환과 실제 행동의 일치 여부를 독립적으로 다시 계산했다

[실험 기록](experience-trust-followup.md#r8094-기록-교환과-실제-행동의-일치-여부를-독립적으로-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8096 내부 확률로 추가 확인을 배정해도 무작위 기대를 안정적으로 넘지 못했다

[실험 기록](experience-trust-followup.md#r8096-내부-확률로-추가-확인을-배정해도-무작위-기대를-안정적으로-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8097 확인 전 신호와 확인 후의 두 복원 조건을 독립 검산했다

[실험 기록](experience-trust-followup.md#r8097-확인-전-신호와-확인-후의-두-복원-조건을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8099 Qwen의 기존 가중치를 불러와 새 요청에 대해 수량을 비교했다

[실험 기록](experience-trust-followup.md#r8099-qwen의-기존-가중치를-불러와-새-요청에-대해-수량을-비교했다)에서 입력과 검증 범위를 확인한다.

## R8100 Gemma의 기존 가중치를 새 서비스에도 그대로 적용했다

[실험 기록](experience-trust-followup.md#r8100-gemma의-기존-가중치를-새-서비스에도-그대로-적용했다)에서 입력과 검증 범위를 확인한다.

## R8101 두 요청을 함께 판단하는 방식과 재확인 대상을 고정했다

[실험 기록](experience-trust-followup.md#r8101-두-요청을-함께-판단하는-방식과-재확인-대상을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8102 두 요청을 비교한 Gemma는 새로운 32쌍 중 31쌍을 맞혔고 직접 계산과 동률이었다

[실험 기록](experience-trust-followup.md#r8102-두-요청을-비교한-gemma는-새로운-32쌍-중-31쌍을-맞혔고-직접-계산과-동률이었다)에서 입력과 검증 범위를 확인한다.

## R8103 공동 결정의 예측과 검증 예산 및 비교 구간을 다시 계산했다

[실험 기록](experience-trust-followup.md#r8103-공동-결정의-예측과-검증-예산-및-비교-구간을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8104 두 서비스가 독립적으로 바뀌는 새 과제에서 기억만 뒤집는 시험을 고정했다

[실험 기록](experience-trust-followup.md#r8104-두-서비스가-독립적으로-바뀌는-새-과제에서-기억만-뒤집는-시험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8105 Qwen에서 현재 승인 두 개만 내부적으로 반전해 비교했다

[실험 기록](experience-trust-followup.md#r8105-qwen에서-현재-승인-두-개만-내부적으로-반전해-비교했다)에서 입력과 검증 범위를 확인한다.

## R8106 Gemma에서도 같은 512행을 동일한 입력 변경으로 평가했다

[실험 기록](experience-trust-followup.md#r8106-gemma에서도-같은-512행을-동일한-입력-변경으로-평가했다)에서 입력과 검증 범위를 확인한다.

## R8107 네 가지 변화 조합과 19개 결정 방식을 고정했다

[실험 기록](experience-trust-followup.md#r8107-네-가지-변화-조합과-19개-결정-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8110 매 시점 한 서비스만 선택해 128개 변화 이력의 확인을 기록했다

[실험 기록](experience-trust-followup.md#r8110-매-시점-한-서비스만-선택해-128개-변화-이력의-확인을-기록했다)에서 입력과 검증 범위를 확인한다.

## R8113 오류율이 다른 네 기록 중 원본을 확인할 위치를 먼저 골랐다

[실험 기록](experience-trust-followup.md#r8113-오류율이-다른-네-기록-중-원본을-확인할-위치를-먼저-골랐다)에서 입력과 검증 범위를 확인한다.

## R8108 기억을 뒤집어 편향을 줄였지만 기록과 요청을 함께 연결한 직접 계산이 더 좋았다

[실험 기록](experience-trust-followup.md#r8108-기억을-뒤집어-편향을-줄였지만-기록과-요청을-함께-연결한-직접-계산이-더-좋았다)에서 입력과 검증 범위를 확인한다.

## R8109 각 기록의 변경 방향에서 정답을 재구성해 19개 방식을 검산했다

[실험 기록](experience-trust-followup.md#r8109-각-기록의-변경-방향에서-정답을-재구성해-19개-방식을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8111 확인 대상을 선택한 효과는 두 모델에 있었지만 내부 방식이 직접 계산에 미치지 못했다

[실험 기록](experience-trust-followup.md#r8111-확인-대상을-선택한-효과는-두-모델에-있었지만-내부-방식이-직접-계산에-미치지-못했다)에서 입력과 검증 범위를 확인한다.

## R8112 관측 이력만으로 두 서비스와 원인의 16개 조합을 추적해 재검산했다

[실험 기록](experience-trust-followup.md#r8112-관측-이력만으로-두-서비스와-원인의-16개-조합을-추적해-재검산했다)에서 입력과 검증 범위를 확인한다.

## R8114 원본 대조로 오류를 줄였으나 최신 기록 확인을 앞서지 못했다

[실험 기록](experience-trust-followup.md#r8114-원본-대조로-오류를-줄였으나-최신-기록-확인을-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R8115 실제 비트열을 열거하고 선택한 원본 하나로만 조건화해 재검산했다

[실험 기록](experience-trust-followup.md#r8115-실제-비트열을-열거하고-선택한-원본-하나로만-조건화해-재검산했다)에서 입력과 검증 범위를 확인한다.

## R8116 도중에 신뢰도 표지의 의미가 뒤집히는 조건과 고정된 조건을 구분했다

[실험 기록](experience-trust-followup.md#r8116-도중에-신뢰도-표지의-의미가-뒤집히는-조건과-고정된-조건을-구분했다)에서 입력과 검증 범위를 확인한다.

## R8117 신뢰도 해석이 바뀌면 적응 방식은 최신 관측을 일부 거부했지만 사전 기준에 미달했다

[실험 기록](experience-trust-followup.md#r8117-신뢰도-해석이-바뀌면-적응-방식은-최신-관측을-일부-거부했지만-사전-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R8118 원본 대조 직전까지만 이용한 상태 예측을 별도 전이행렬로 검산했다

[실험 기록](experience-trust-followup.md#r8118-원본-대조-직전까지만-이용한-상태-예측을-별도-전이행렬로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8119 두 상태 추정에 맞춰 요청을 함께 읽는 방식을 고정했다

[실험 기록](experience-trust-followup.md#r8119-두-상태-추정에-맞춰-요청을-함께-읽는-방식을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8120 관계에 맞춘 공동 판단은 바뀐 환경에서 두 모델의 개별 판단보다 개선됐다

[실험 기록](experience-trust-followup.md#r8120-관계에-맞춘-공동-판단은-바뀐-환경에서-두-모델의-개별-판단보다-개선됐다)에서 입력과 검증 범위를 확인한다.

## R8121 예측 원본과 동결한 상태 추정에서 공동 판단의 차이를 다시 계산했다

[실험 기록](experience-trust-followup.md#r8121-예측-원본과-동결한-상태-추정에서-공동-판단의-차이를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8122 두 요청을 동시에 읽고 세 개별 기록과 관계를 쓰는 시험을 고정했다

[실험 기록](experience-trust-followup.md#r8122-두-요청을-동시에-읽고-세-개별-기록과-관계를-쓰는-시험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8128 두 서비스에서 두 번씩 확인할 때 원본 대조 시점을 고정했다

[실험 기록](experience-trust-followup.md#r8128-두-서비스에서-두-번씩-확인할-때-원본-대조-시점을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8129 원본을 확인해도 시점을 고르는 방식이 일정한 확인을 앞서지 못했다

[실험 기록](experience-trust-followup.md#r8129-원본을-확인해도-시점을-고르는-방식이-일정한-확인을-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R8130 이후 확인 위치를 고정한 상태에서 한 번의 대조만 생략한 경로를 검산했다

[실험 기록](experience-trust-followup.md#r8130-이후-확인-위치를-고정한-상태에서-한-번의-대조만-생략한-경로를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8131 과거 오류를 한 출처 안에서 얼마나 공유할지 정하는 여섯 방법을 고정했다

[실험 기록](experience-trust-followup.md#r8131-과거-오류를-한-출처-안에서-얼마나-공유할지-정하는-여섯-방법을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8132 공유 여부의 불확실성을 남기면 평균은 좋아졌으나 조건별 기준은 미달했다

[실험 기록](experience-trust-followup.md#r8132-공유-여부의-불확실성을-남기면-평균은-좋아졌으나-조건별-기준은-미달했다)에서 입력과 검증 범위를 확인한다.

## R8133 기록원 여덟 명의 가능한 성향 조합을 전부 열거해 혼합 결과를 대조했다

[실험 기록](experience-trust-followup.md#r8133-기록원-여덟-명의-가능한-성향-조합을-전부-열거해-혼합-결과를-대조했다)에서 입력과 검증 범위를 확인한다.

## R8134 추가 확인 전 쓸 수 있는 과거 기록을 세 가지 예산으로 고정했다

[실험 기록](experience-trust-followup.md#r8134-추가-확인-전-쓸-수-있는-과거-기록을-세-가지-예산으로-고정했다)에서 입력과 검증 범위를 확인한다.

## R8123 Qwen에서 세 방식을 같은 초기값과 64회 학습으로 비교했다

[실험 기록](experience-trust-followup.md#r8123-qwen에서-세-방식을-같은-초기값과-64회-학습으로-비교했다)에서 입력과 검증 범위를 확인한다.

## R8135 기록 네 건의 한계는 판정 경계에 걸렸고 여덟 건에서는 두 조건 모두 허용치 안에 들었다

[실험 기록](experience-trust-followup.md#r8135-기록-네-건의-한계는-판정-경계에-걸렸고-여덟-건에서는-두-조건-모두-허용치-안에-들었다)에서 입력과 검증 범위를 확인한다.

## R8136 현재 64가지 사건의 조건부 로그 확률을 직접 합해 계산을 검산했다

[실험 기록](experience-trust-followup.md#r8136-현재-64가지-사건의-조건부-로그-확률을-직접-합해-계산을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8137 과거 네 건 조건의 독립 재검증 자료를 고정했다

[실험 기록](experience-trust-followup.md#r8137-과거-네-건-조건의-독립-재검증-자료를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8138 네 건 조건의 독립 시험에서 평균 초과 손실의 99% 하한이 0.01을 넘었다

[실험 기록](experience-trust-followup.md#r8138-네-건-조건의-독립-시험에서-평균-초과-손실의-99-하한이-001을-넘었다)에서 입력과 검증 범위를 확인한다.

## R8139 같은 새 표본을 직접 확률 계산으로 대조했다

[실험 기록](experience-trust-followup.md#r8139-같은-새-표본을-직접-확률-계산으로-대조했다)에서 입력과 검증 범위를 확인한다.

## R8124 Gemma에서도 같은 초기화와 훈련 순서로 세 경로를 비교했다

[실험 기록](experience-trust-followup.md#r8124-gemma에서도-같은-초기화와-훈련-순서로-세-경로를-비교했다)에서 입력과 검증 범위를 확인한다.

## R8125 두 표시 순서를 합치지 않고 요청별로 스물두 방식의 수량을 고정했다

[실험 기록](experience-trust-followup.md#r8125-두-표시-순서를-합치지-않고-요청별로-스물두-방식의-수량을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8140 같은 두 보고에 과거 네 건과 여덟 건을 각각 적용한 선택을 고정했다

[실험 기록](experience-trust-followup.md#r8140-같은-두-보고에-과거-네-건과-여덟-건을-각각-적용한-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8126 두 요청을 함께 읽는 내부 학습이 단독 학습을 앞섰으나 거절 문장에서는 기준에 미달했다

[실험 기록](experience-trust-followup.md#r8126-두-요청을-함께-읽는-내부-학습이-단독-학습을-앞섰으나-거절-문장에서는-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R8127 입력과 직접 계산 및 서비스 단위 판정을 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r8127-입력과-직접-계산-및-서비스-단위-판정을-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8141 원본 하나의 추가 확인으로 두 모델의 동시 정답률이 올랐지만 직접 계산과 격차가 남았다

[실험 기록](experience-trust-followup.md#r8141-원본-하나의-추가-확인으로-두-모델의-동시-정답률이-올랐지만-직접-계산과-격차가-남았다)에서 입력과 검증 범위를 확인한다.

## R8142 네 건과 여덟 건의 확인 전후 결정을 복원하고 모든 표시에서 두 수량을 대조했다

[실험 기록](experience-trust-followup.md#r8142-네-건과-여덟-건의-확인-전후-결정을-복원하고-모든-표시에서-두-수량을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8143 새 영어와 한국어 서비스에서 선택 기록을 고정하는 시험을 준비했다

[실험 기록](experience-trust-followup.md#r8143-새-영어와-한국어-서비스에서-선택-기록을-고정하는-시험을-준비했다)에서 입력과 검증 범위를 확인한다.

## R8149 두 번의 확인으로 기록 오류와 적용 관계의 변화를 구별하는 시험을 고정했다

[실험 기록](experience-trust-followup.md#r8149-두-번의-확인으로-기록-오류와-적용-관계의-변화를-구별하는-시험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8150 관계와 원본을 골라 확인하면 고정 조합보다 좋아졌지만 두 단계 계획의 추가 이득은 작았다

[실험 기록](experience-trust-followup.md#r8150-관계와-원본을-골라-확인하면-고정-조합보다-좋아졌지만-두-단계-계획의-추가-이득은-작았다)에서 입력과 검증 범위를 확인한다.

## R8151 첫 응답별로 두 번째 확인을 달리하는 계획 36개를 열거해 대조했다

[실험 기록](experience-trust-followup.md#r8151-첫-응답별로-두-번째-확인을-달리하는-계획-36개를-열거해-대조했다)에서 입력과 검증 범위를 확인한다.

## R8144 Qwen에서 같은 본문에 두 기록을 각각 적용하고 하나의 내부 응답을 반전했다

[실험 기록](experience-trust-followup.md#r8144-qwen에서-같은-본문에-두-기록을-각각-적용하고-하나의-내부-응답을-반전했다)에서 입력과 검증 범위를 확인한다.

## R8152 현재 추정과 다음 상황의 세 가지 예측을 다섯 검사 중 세 번 확인한 뒤 고정했다

[실험 기록](experience-trust-followup.md#r8152-현재-추정과-다음-상황의-세-가지-예측을-다섯-검사-중-세-번-확인한-뒤-고정했다)에서 입력과 검증 범위를 확인한다.

## R8153 다음 예측도 고려하면 새 규칙을 더 자주 찾아냈지만 모든 관계를 시험하는 방식에는 뒤졌다

[실험 기록](experience-trust-followup.md#r8153-다음-예측도-고려하면-새-규칙을-더-자주-찾아냈지만-모든-관계를-시험하는-방식에는-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R8154 상태와 규칙 32가지 조합에서 순차 확인과 다음 상태의 예측을 재계산했다

[실험 기록](experience-trust-followup.md#r8154-상태와-규칙-32가지-조합에서-순차-확인과-다음-상태의-예측을-재계산했다)에서 입력과 검증 범위를 확인한다.

## R8155 두 단독 개입을 먼저 배정하고 원본 또는 동시 변경을 마지막에 고르도록 했다

[실험 기록](experience-trust-followup.md#r8155-두-단독-개입을-먼저-배정하고-원본-또는-동시-변경을-마지막에-고르도록-했다)에서 입력과 검증 범위를 확인한다.

## R8145 Gemma에서도 같은 기록 선택과 변경·복원 전후를 저장했다

[실험 기록](experience-trust-followup.md#r8145-gemma에서도-같은-기록-선택과-변경복원-전후를-저장했다)에서 입력과 검증 범위를 확인한다.

## R8146 두 모델의 선택과 수량 예측을 같은 표시·요청 순서로 고정했다

[실험 기록](experience-trust-followup.md#r8146-두-모델의-선택과-수량-예측을-같은-표시요청-순서로-고정했다)에서 입력과 검증 범위를 확인한다.

## R8158 관측한 다음 상황의 예측을 실제 정답 공개 전에 고정했다

[실험 기록](experience-trust-followup.md#r8158-관측한-다음-상황의-예측을-실제-정답-공개-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8147 거절이 섞인 문장은 좋아졌고 직접 U와 수량 답이 완전히 일치했다

[실험 기록](experience-trust-followup.md#r8147-거절이-섞인-문장은-좋아졌고-직접-u와-수량-답이-완전히-일치했다)에서 입력과 검증 범위를 확인한다.

## R8148 고정한 선택과 출력을 다시 계산하고 오류를 나눴다

[실험 기록](experience-trust-followup.md#r8148-고정한-선택과-출력을-다시-계산하고-오류를-나눴다)에서 입력과 검증 범위를 확인한다.

## R8156 반례를 먼저 확인하는 이득이 크고 과거 신뢰도를 절반으로 낮추는 추가 이득은 작았다

[실험 기록](experience-trust-followup.md#r8156-반례를-먼저-확인하는-이득이-크고-과거-신뢰도를-절반으로-낮추는-추가-이득은-작았다)에서 입력과 검증 범위를 확인한다.

## R8157 실제 반전 유무에 따라 어느 쪽이 유리한지 다시 검산했다

[실험 기록](experience-trust-followup.md#r8157-실제-반전-유무에-따라-어느-쪽이-유리한지-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R8159 두 요청을 동시에 맞힌 비율은 높아졌고 같은 근거의 직접 계산과 차이는 없거나 작았다

[실험 기록](experience-trust-followup.md#r8159-두-요청을-동시에-맞힌-비율은-높아졌고-같은-근거의-직접-계산과-차이는-없거나-작았다)에서 입력과 검증 범위를 확인한다.

## R8160 현재와 다음, 기존 관계와 새로운 관계를 나눠 수량을 다시 대조했다

[실험 기록](experience-trust-followup.md#r8160-현재와-다음-기존-관계와-새로운-관계를-나눠-수량을-다시-대조했다)에서 입력과 검증 범위를 확인한다.

## R8161 과거 반전 확률이 바뀌는 환경과 일정한 환경에서 다섯 방법의 선택을 고정했다

[실험 기록](experience-trust-followup.md#r8161-과거-반전-확률이-바뀌는-환경과-일정한-환경에서-다섯-방법의-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8162 반전 위험을 다시 추정하면 과거를 계속 누적할 때보다 작은 이득이 있었다

[실험 기록](experience-trust-followup.md#r8162-반전-위험을-다시-추정하면-과거를-계속-누적할-때보다-작은-이득이-있었다)에서 입력과 검증 범위를 확인한다.

## R8163 구간별 반전 위험과 선택 시점을 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r8163-구간별-반전-위험과-선택-시점을-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8164 변화가 언제 어느 방향으로 일어나는지 감춘 채 같은 다섯 방법을 다시 실행했다

[실험 기록](experience-trust-followup.md#r8164-변화가-언제-어느-방향으로-일어나는지-감춘-채-같은-다섯-방법을-다시-실행했다)에서 입력과 검증 범위를 확인한다.

## R8165 전환 방향과 시점이 달라져도 과거 신뢰도를 조절한 방식이 기준을 통과했다

[실험 기록](experience-trust-followup.md#r8165-전환-방향과-시점이-달라져도-과거-신뢰도를-조절한-방식이-기준을-통과했다)에서 입력과 검증 범위를 확인한다.

## R8166 어느 방향에서 시작하든 재신뢰 구간과 반대 구간에서 평균 추정 방향이 바뀌었다

[실험 기록](experience-trust-followup.md#r8166-어느-방향에서-시작하든-재신뢰-구간과-반대-구간에서-평균-추정-방향이-바뀌었다)에서 입력과 검증 범위를 확인한다.

## R8167 수량을 공유하고 다음 인수에 필요한 조건 판단을 분리했다

[실험 기록](experience-trust-followup.md#r8167-수량을-공유하고-다음-인수에-필요한-조건-판단을-분리했다)에서 입력과 검증 범위를 확인한다.

## R8173 두 개입의 보고가 함께 틀리는 경우에 마지막 원본을 고르게 했다

[실험 기록](experience-trust-followup.md#r8173-두-개입의-보고가-함께-틀리는-경우에-마지막-원본을-고르게-했다)에서 입력과 검증 범위를 확인한다.

## R8174 두 보고가 함께 틀릴 수 있으면 원본 재확인에 마지막 한 번을 쓸 가치가 있었다

[실험 기록](experience-trust-followup.md#r8174-두-보고가-함께-틀릴-수-있으면-원본-재확인에-마지막-한-번을-쓸-가치가-있었다)에서 입력과 검증 범위를 확인한다.

## R8175 모든 잠재 상태를 열거하고 재확인에서 얻고 잃은 정답을 셌다

[실험 기록](experience-trust-followup.md#r8175-모든-잠재-상태를-열거하고-재확인에서-얻고-잃은-정답을-셌다)에서 입력과 검증 범위를 확인한다.

## R8168 Qwen에서 공통 자료로 세 방식의 조건 학습과 원본 복원을 실행했다

[실험 기록](experience-trust-followup.md#r8168-qwen에서-공통-자료로-세-방식의-조건-학습과-원본-복원을-실행했다)에서 입력과 검증 범위를 확인한다.

## R8176 관계 변화와 전달 오류의 원인이 다른 시점에 바뀌도록 했다

[실험 기록](experience-trust-followup.md#r8176-관계-변화와-전달-오류의-원인이-다른-시점에-바뀌도록-했다)에서 입력과 검증 범위를 확인한다.

## R8169 Gemma에서도 세 방식의 학습과 내부 변경·복원 추론을 기록했다

[실험 기록](experience-trust-followup.md#r8169-gemma에서도-세-방식의-학습과-내부-변경복원-추론을-기록했다)에서 입력과 검증 범위를 확인한다.

## R8170 두 모델의 조건별 결정과 직접 계산을 정답 대조 전에 고정했다

[실험 기록](experience-trust-followup.md#r8170-두-모델의-조건별-결정과-직접-계산을-정답-대조-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8179 각 시점의 상태 추정과 후속 인수 결정을 결합했다

[실험 기록](experience-trust-followup.md#r8179-각-시점의-상태-추정과-후속-인수-결정을-결합했다)에서 입력과 검증 범위를 확인한다.

## R8171 단일 서비스 변화를 묻는 조건에서 직접 계산과 큰 차이가 나타났다

[실험 기록](experience-trust-followup.md#r8171-단일-서비스-변화를-묻는-조건에서-직접-계산과-큰-차이가-나타났다)에서 입력과 검증 범위를 확인한다.

## R8172 계수와 직접 계산을 독립 복원하고 내부 변경의 선택성을 확인했다

[실험 기록](experience-trust-followup.md#r8172-계수와-직접-계산을-독립-복원하고-내부-변경의-선택성을-확인했다)에서 입력과 검증 범위를 확인한다.

## R8177 재확인한 원본을 이후 사례의 신뢰도 갱신에도 쓰자 정답이 늘었다

[실험 기록](experience-trust-followup.md#r8177-재확인한-원본을-이후-사례의-신뢰도-갱신에도-쓰자-정답이-늘었다)에서 입력과 검증 범위를 확인한다.

## R8178 검산에서 반전 난수의 방향을 바로잡고 아홉 위험 조합을 다시 확인했다

[실험 기록](experience-trust-followup.md#r8178-검산에서-반전-난수의-방향을-바로잡고-아홉-위험-조합을-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R8180 결합분포의 인수 정확도는 직접 최고에 두 모델 모두 약 2.4%p 뒤졌다

[실험 기록](experience-trust-followup.md#r8180-결합분포의-인수-정확도는-직접-최고에-두-모델-모두-약-24p-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R8181 모든 조건과 시간별 행동을 별도 상태 열거로 검산했다

[실험 기록](experience-trust-followup.md#r8181-모든-조건과-시간별-행동을-별도-상태-열거로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8182 같은 북부 학습 자료에서 반대 사례를 포함한 표현군 전체를 제외했다

[실험 기록](experience-trust-followup.md#r8182-같은-북부-학습-자료에서-반대-사례를-포함한-표현군-전체를-제외했다)에서 입력과 검증 범위를 확인한다.

## R8183 Qwen의 새 학습과 이전 가중치의 교차 평가

[실험 기록](experience-trust-followup.md#r8183-qwen의-새-학습과-이전-가중치의-교차-평가)에서 입력과 검증 범위를 확인한다.

## R8184 Gemma에 동일한 표현군 제외와 교차 평가를 적용했다

[실험 기록](experience-trust-followup.md#r8184-gemma에-동일한-표현군-제외와-교차-평가를-적용했다)에서 입력과 검증 범위를 확인한다.

## R8185 새로운 조건 128개에서 열한 모델 경로와 열두 직접 계산 열을 고정했다

[실험 기록](experience-trust-followup.md#r8185-새로운-조건-128개에서-열한-모델-경로와-열두-직접-계산-열을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8188 질문에 따라 마지막으로 확인할 원본을 골랐다

[실험 기록](experience-trust-followup.md#r8188-질문에-따라-마지막으로-확인할-원본을-골랐다)에서 입력과 검증 범위를 확인한다.

## R8186 한 서비스 변화 64문장의 정답 수가 Qwen 3개에서 39개로 Gemma 4개에서 46개로 늘었다

[실험 기록](experience-trust-followup.md#r8186-한-서비스-변화-64문장의-정답-수가-qwen-3개에서-39개로-gemma-4개에서-46개로-늘었다)에서 입력과 검증 범위를 확인한다.

## R8187 내부가 선택한 답은 같은 경험을 직접 계산한 답과 두 모델 모두 전부 같았다

[실험 기록](experience-trust-followup.md#r8187-내부가-선택한-답은-같은-경험을-직접-계산한-답과-두-모델-모두-전부-같았다)에서 입력과 검증 범위를 확인한다.

## R8189 요청한 행동을 기준으로 검사를 바꾸자 정답이 106개와 128개 늘었다

[실험 기록](experience-trust-followup.md#r8189-요청한-행동을-기준으로-검사를-바꾸자-정답이-106개와-128개-늘었다)에서 입력과 검증 범위를 확인한다.

## R8190 흐름과 문장 표현군을 함께 바꿔 추출하자 검사 변경의 이득 구간에 0이 들어왔다

[실험 기록](experience-trust-followup.md#r8190-흐름과-문장-표현군을-함께-바꿔-추출하자-검사-변경의-이득-구간에-0이-들어왔다)에서 입력과 검증 범위를 확인한다.

## R8191 관측하지 않은 일곱 상황을 평가할 새 문장과 도구 기록을 고정했다

[실험 기록](experience-trust-followup.md#r8191-관측하지-않은-일곱-상황을-평가할-새-문장과-도구-기록을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8192 Qwen은 고정한 세 가중치로 확인 결과 두 가지에 대한 행동을 미리 예측했다

[실험 기록](experience-trust-followup.md#r8192-qwen은-고정한-세-가중치로-확인-결과-두-가지에-대한-행동을-미리-예측했다)에서 입력과 검증 범위를 확인한다.

## R8193 Gemma에서도 출처 확인 전후와 복원을 같은 순서로 평가했다

[실험 기록](experience-trust-followup.md#r8193-gemma에서도-출처-확인-전후와-복원을-같은-순서로-평가했다)에서 입력과 검증 범위를 확인한다.

## R8194 확인할 상황 하나와 두 응답에 대한 예측을 모두 고정했다

[실험 기록](experience-trust-followup.md#r8194-확인할-상황-하나와-두-응답에-대한-예측을-모두-고정했다)에서 입력과 검증 범위를 확인한다.

## R8197 감사 이력과 수신 규칙을 고정했다

[실험 기록](experience-trust-followup.md#r8197-감사-이력과-수신-규칙을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8200 대상과 같은 유형의 감사를 선택할 때와 다른 유형의 감사를 선택할 때를 구분했다

[실험 기록](experience-trust-followup.md#r8200-대상과-같은-유형의-감사를-선택할-때와-다른-유형의-감사를-선택할-때를-구분했다)에서 입력과 검증 범위를 확인한다.

## R8203 같은 확인 방식과 새 표현군을 사용해 일치하는 한 경험을 유지하는 시험을 준비했다

[실험 기록](experience-trust-followup.md#r8203-같은-확인-방식과-새-표현군을-사용해-일치하는-한-경험을-유지하는-시험을-준비했다)에서 입력과 검증 범위를 확인한다.

## R8195 응답을 반영한 평균은 확인 전 최근접 판단에서 맞았던 문장도 잃었다

[실험 기록](experience-trust-followup.md#r8195-응답을-반영한-평균은-확인-전-최근접-판단에서-맞았던-문장도-잃었다)에서 입력과 검증 범위를 확인한다.

## R8196 충돌하는 경험을 고친 이득과 올바른 경험을 잃은 비용을 분리했다

[실험 기록](experience-trust-followup.md#r8196-충돌하는-경험을-고친-이득과-올바른-경험을-잃은-비용을-분리했다)에서 입력과 검증 범위를 확인한다.

## R8198 출처의 신뢰도를 추정하면 늘 따르기보다는 좋아졌지만 전환이 빨라지면 반전 이득이 사라졌다

[실험 기록](experience-trust-followup.md#r8198-출처의-신뢰도를-추정하면-늘-따르기보다는-좋아졌지만-전환이-빨라지면-반전-이득이-사라졌다)에서 입력과 검증 범위를 확인한다.

## R8199 출처가 바뀐 첫 묶음에서 두 모델 모두 확인을 보류한 방법에 뒤졌다

[실험 기록](experience-trust-followup.md#r8199-출처가-바뀐-첫-묶음에서-두-모델-모두-확인을-보류한-방법에-뒤졌다)에서 입력과 검증 범위를 확인한다.

## R8201 대상 유형과 같은 감사를 쓰자 전이가 어긋난 조건에서 11.26%p와 13.57%p 개선됐다

[실험 기록](experience-trust-followup.md#r8201-대상-유형과-같은-감사를-쓰자-전이가-어긋난-조건에서-1126p와-1357p-개선됐다)에서 입력과 검증 범위를 확인한다.

## R8202 감사 대상에 따른 오류 차이를 없애자 두 판단은 전부 일치했다

[실험 기록](experience-trust-followup.md#r8202-감사-대상에-따른-오류-차이를-없애자-두-판단은-전부-일치했다)에서 입력과 검증 범위를 확인한다.

## R8204 Qwen에서 두 응답과 가장 가까운 일치 사례 및 일치 사례의 평균을 각각 실행했다

[실험 기록](experience-trust-followup.md#r8204-qwen에서-두-응답과-가장-가까운-일치-사례-및-일치-사례의-평균을-각각-실행했다)에서 입력과 검증 범위를 확인한다.

## R8205 같은 조건으로 Gemma의 열여섯 경로를 실행했다

[실험 기록](experience-trust-followup.md#r8205-같은-조건으로-gemma의-열여섯-경로를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8206 최초 경험과 확인이 충돌할 때만 바꾸는 선택과 응답 양쪽의 행동을 고정했다

[실험 기록](experience-trust-followup.md#r8206-최초-경험과-확인이-충돌할-때만-바꾸는-선택과-응답-양쪽의-행동을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8209 학습 문장에서 정한 유사도 기준과 감사 기록으로 보고를 반영할지 결정했다

[실험 기록](experience-trust-followup.md#r8209-학습-문장에서-정한-유사도-기준과-감사-기록으로-보고를-반영할지-결정했다)에서 입력과 검증 범위를 확인한다.

## R8212 같은 과거 경험과 출처 확률로 두 가지 직접 예측을 추가 고정했다

[실험 기록](experience-trust-followup.md#r8212-같은-과거-경험과-출처-확률로-두-가지-직접-예측을-추가-고정했다)에서 입력과 검증 범위를 확인한다.

## R8207 확인과 모순되는 경험만 교체하자 24개와 25개를 고치고 기존 정답은 유지했다

[실험 기록](experience-trust-followup.md#r8207-확인과-모순되는-경험만-교체하자-24개와-25개를-고치고-기존-정답은-유지했다)에서 입력과 검증 범위를 확인한다.

## R8208 선택한 경험의 번호와 두 모델의 직접 계산 대비 오답을 대조했다

[실험 기록](experience-trust-followup.md#r8208-선택한-경험의-번호와-두-모델의-직접-계산-대비-오답을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8210 유사도에 따라 보고를 수용할 문턱을 바꾸면 고정 문턱보다 좋아졌지만 일괄 보류를 일관되게 앞서지 못했다

[실험 기록](experience-trust-followup.md#r8210-유사도에-따라-보고를-수용할-문턱을-바꾸면-고정-문턱보다-좋아졌지만-일괄-보류를-일관되게-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R8211 표현군 제외로 학습한 배율과 각 상황의 선택을 독립 검산했다

[실험 기록](experience-trust-followup.md#r8211-표현군-제외로-학습한-배율과-각-상황의-선택을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8213 한 규칙을 고르는 방식이 일곱 판단 전체를 맞히는 데 유리했다

[실험 기록](experience-trust-followup.md#r8213-한-규칙을-고르는-방식이-일곱-판단-전체를-맞히는-데-유리했다)에서 입력과 검증 범위를 확인한다.

## R8214 확인 보고가 어느 쪽이든 다른 경험으로 바꿀지 정하는 규칙과 직접 사후 최대 규칙이 일치했다

[실험 기록](experience-trust-followup.md#r8214-확인-보고가-어느-쪽이든-다른-경험으로-바꿀지-정하는-규칙과-직접-사후-최대-규칙이-일치했다)에서 입력과 검증 범위를 확인한다.

## R8215 확인한 상황을 학습 손실에서 제외하고 여덟 규칙의 유사도를 분리했다

[실험 기록](experience-trust-followup.md#r8215-확인한-상황을-학습-손실에서-제외하고-여덟-규칙의-유사도를-분리했다)에서 입력과 검증 범위를 확인한다.

## R8216 Qwen의 중간층과 출력단에서 같은 후보를 별도로 학습했다

[실험 기록](experience-trust-followup.md#r8216-qwen의-중간층과-출력단에서-같은-후보를-별도로-학습했다)에서 입력과 검증 범위를 확인한다.

## R8217 Gemma에서도 같은 확인과 질의 대조를 실행했다

[실험 기록](experience-trust-followup.md#r8217-gemma에서도-같은-확인과-질의-대조를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8218 두 응답과 확인 생략의 행동을 먼저 고정했다

[실험 기록](experience-trust-followup.md#r8218-두-응답과-확인-생략의-행동을-먼저-고정했다)에서 입력과 검증 범위를 확인한다.

## R8219 선택과 판독을 내부에서 함께 학습한 방식은 실패했다

[실험 기록](experience-trust-followup.md#r8219-선택과-판독을-내부에서-함께-학습한-방식은-실패했다)에서 입력과 검증 범위를 확인한다.

## R8220 학습 입력과 두 응답의 예측을 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r8220-학습-입력과-두-응답의-예측을-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8221 확인 결과를 보기 전에 32건의 확인 우선순위를 고정했다

[실험 기록](experience-trust-followup.md#r8221-확인-결과를-보기-전에-32건의-확인-우선순위를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8222 확인 32건의 배정을 바꿔도 내부 성공률이 개선되지 않았다

[실험 기록](experience-trust-followup.md#r8222-확인-32건의-배정을-바꿔도-내부-성공률이-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R8223 재표집마다 확인 예산을 다시 배정했다

[실험 기록](experience-trust-followup.md#r8223-재표집마다-확인-예산을-다시-배정했다)에서 입력과 검증 범위를 확인한다.

## R8224 작은 판독기의 학습에서 관계 선택과 결과 판독 신호를 분리했다

[실험 기록](experience-trust-followup.md#r8224-작은-판독기의-학습에서-관계-선택과-결과-판독-신호를-분리했다)에서 입력과 검증 범위를 확인한다.

## R8225 보조 손실이 있는 직접 판독기는 확인을 활용했지만 직접 최고를 넘지 못했다

[실험 기록](experience-trust-followup.md#r8225-보조-손실이-있는-직접-판독기는-확인을-활용했지만-직접-최고를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8226 작은 판독기의 가중치와 판정 경로를 재구성했다

[실험 기록](experience-trust-followup.md#r8226-작은-판독기의-가중치와-판정-경로를-재구성했다)에서 입력과 검증 범위를 확인한다.

## R8227 점검을 언제 했는지에 따라 여섯 가지 확인 정책을 고정했다

[실험 기록](experience-trust-followup.md#r8227-점검을-언제-했는지에-따라-여섯-가지-확인-정책을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8228 출처가 바뀌면 지금 확인한 예시가 직접 계산에 도움이 됐다

[실험 기록](experience-trust-followup.md#r8228-출처가-바뀌면-지금-확인한-예시가-직접-계산에-도움이-됐다)에서 입력과 검증 범위를 확인한다.

## R8229 출처 전환과 점검 기록의 모든 경우를 독립적으로 열거했다

[실험 기록](experience-trust-followup.md#r8229-출처-전환과-점검-기록의-모든-경우를-독립적으로-열거했다)에서 입력과 검증 범위를 확인한다.

## R8230 새 문장 128개에 관계 선택을 따로 학습하는 비교를 고정했다

[실험 기록](experience-trust-followup.md#r8230-새-문장-128개에-관계-선택을-따로-학습하는-비교를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8231 Qwen의 관계 학습과 기존 가중치를 같은 문장에서 비교했다

[실험 기록](experience-trust-followup.md#r8231-qwen의-관계-학습과-기존-가중치를-같은-문장에서-비교했다)에서 입력과 검증 범위를 확인한다.

## R8232 Gemma의 두 응답과 여덟 후보 점수를 저장했다

[실험 기록](experience-trust-followup.md#r8232-gemma의-두-응답과-여덟-후보-점수를-저장했다)에서 입력과 검증 범위를 확인한다.

## R8233 실제 도구 응답을 보기 전에 두 분기의 예측을 묶었다

[실험 기록](experience-trust-followup.md#r8233-실제-도구-응답을-보기-전에-두-분기의-예측을-묶었다)에서 입력과 검증 범위를 확인한다.

## R8234 관계 선택을 학습하자 두 모델 모두 더 많은 문장을 맞혔다

[실험 기록](experience-trust-followup.md#r8234-관계-선택을-학습하자-두-모델-모두-더-많은-문장을-맞혔다)에서 입력과 검증 범위를 확인한다.

## R8235 문장별 선택과 행동이 갈리는 지점을 다시 계산했다

[실험 기록](experience-trust-followup.md#r8235-문장별-선택과-행동이-갈리는-지점을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8236 모델이 고른 후보로 바로 답하는 두 방법을 고정했다

[실험 기록](experience-trust-followup.md#r8236-모델이-고른-후보로-바로-답하는-두-방법을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8237 Qwen은 관계를 고른 뒤 답으로 옮기는 과정에서 많이 잃었다

[실험 기록](experience-trust-followup.md#r8237-qwen은-관계를-고른-뒤-답으로-옮기는-과정에서-많이-잃었다)에서 입력과 검증 범위를 확인한다.

## R8238 후보별 부호와 완전 정답 구간을 독립 구현으로 확인했다

[실험 기록](experience-trust-followup.md#r8238-후보별-부호와-완전-정답-구간을-독립-구현으로-확인했다)에서 입력과 검증 범위를 확인한다.

## R8239 질의 위치를 맞추고 마지막 한 토큰만 바꾸는 실험을 고정했다

[실험 기록](experience-trust-followup.md#r8239-질의-위치를-맞추고-마지막-한-토큰만-바꾸는-실험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8240 Qwen에서 쓰기 전 표현과 두 위치의 출력을 수집했다

[실험 기록](experience-trust-followup.md#r8240-qwen에서-쓰기-전-표현과-두-위치의-출력을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8241 Gemma에서 같은 질의 위치를 사용한 출력을 수집했다

[실험 기록](experience-trust-followup.md#r8241-gemma에서-같은-질의-위치를-사용한-출력을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8242 두 쓰기 위치에서 변경 전 질의가 같은지 검증했다

[실험 기록](experience-trust-followup.md#r8242-두-쓰기-위치에서-변경-전-질의가-같은지-검증했다)에서 입력과 검증 범위를 확인한다.

## R8243 한 위치로 모으면 Qwen은 크게 개선됐고 Gemma는 개선되지 않았다

[실험 기록](experience-trust-followup.md#r8243-한-위치로-모으면-qwen은-크게-개선됐고-gemma는-개선되지-않았다)에서 입력과 검증 범위를 확인한다.

## R8244 쓰기 위치와 정보 활용의 차이를 따로 검산했다

[실험 기록](experience-trust-followup.md#r8244-쓰기-위치와-정보-활용의-차이를-따로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8245 일반 문장에서 기억 쓰기를 피하는 문턱을 정했다

[실험 기록](experience-trust-followup.md#r8245-일반-문장에서-기억-쓰기를-피하는-문턱을-정했다)에서 입력과 검증 범위를 확인한다.

## R8246 일반 문장 간섭은 사라졌으나 필요한 쓰기도 줄었다

[실험 기록](experience-trust-followup.md#r8246-일반-문장-간섭은-사라졌으나-필요한-쓰기도-줄었다)에서 입력과 검증 범위를 확인한다.

## R8247 표현군 제외와 두 경로의 결합을 다시 계산했다

[실험 기록](experience-trust-followup.md#r8247-표현군-제외와-두-경로의-결합을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8248 경험과 보고가 충돌할 때 쓸 여섯 가지 판단을 고정했다

[실험 기록](experience-trust-followup.md#r8248-경험과-보고가-충돌할-때-쓸-여섯-가지-판단을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8249 틀릴 수 있는 보고를 무조건 따를 때보다 나았지만 단순 기준을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8249-틀릴-수-있는-보고를-무조건-따를-때보다-나았지만-단순-기준을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8250 점검 순서와 보고 오류를 열거해 여섯 정책을 대조했다

[실험 기록](experience-trust-followup.md#r8250-점검-순서와-보고-오류를-열거해-여섯-정책을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8251 일곱 예측을 함께 보고 보고값별로 경로를 골랐다

[실험 기록](experience-trust-followup.md#r8251-일곱-예측을-함께-보고-보고값별로-경로를-골랐다)에서 입력과 검증 범위를 확인한다.

## R8252 보고별 선택의 이득은 한 모델의 한 조건에만 나타났다

[실험 기록](experience-trust-followup.md#r8252-보고별-선택의-이득은-한-모델의-한-조건에만-나타났다)에서 입력과 검증 범위를 확인한다.

## R8253 선택 경로와 최빈 규칙 및 직접 대조까지 독립적으로 재현했다

[실험 기록](experience-trust-followup.md#r8253-선택-경로와-최빈-규칙-및-직접-대조까지-독립적으로-재현했다)에서 입력과 검증 범위를 확인한다.

## R8254 새 한영 문장과 승인 상태를 구성했다

[실험 기록](experience-trust-followup.md#r8254-새-한영-문장과-승인-상태를-구성했다)에서 입력과 검증 범위를 확인한다.

## R8255 Qwen의 기억 한 건을 바꾸고 되돌리는 과정을 기록했다

[실험 기록](experience-trust-followup.md#r8255-qwen의-기억-한-건을-바꾸고-되돌리는-과정을-기록했다)에서 입력과 검증 범위를 확인한다.

## R8256 Gemma에서 동일한 응답과 과거 기록 변경을 비교했다

[실험 기록](experience-trust-followup.md#r8256-gemma에서-동일한-응답과-과거-기록-변경을-비교했다)에서 입력과 검증 범위를 확인한다.

## R8257 사례와 확인이 충분히 강할 때 질의 항을 줄이는 예측을 고정했다

[실험 기록](experience-trust-followup.md#r8257-사례와-확인이-충분히-강할-때-질의-항을-줄이는-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8258 질의 조절은 질의를 항상 끄는 방식까지 넘지 못했다

[실험 기록](experience-trust-followup.md#r8258-질의-조절은-질의를-항상-끄는-방식까지-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8259 가중치와 문장에서 후보를 다시 계산하고 응답 효과를 대조했다

[실험 기록](experience-trust-followup.md#r8259-가중치와-문장에서-후보를-다시-계산하고-응답-효과를-대조했다)에서 입력과 검증 범위를 확인한다.

## R8260 최근접 기록을 한 건씩 바꿔 직접 계산 대조를 다시 만들었다

[실험 기록](experience-trust-followup.md#r8260-최근접-기록을-한-건씩-바꿔-직접-계산-대조를-다시-만들었다)에서 입력과 검증 범위를 확인한다.

## R8261 잘못된 경험이 있을 때 한 번의 정확한 확인으로 일부 회복했다

[실험 기록](experience-trust-followup.md#r8261-잘못된-경험이-있을-때-한-번의-정확한-확인으로-일부-회복했다)에서 입력과 검증 범위를 확인한다.

## R8262 기억 오류가 일으킨 손실과 우연한 개선을 다시 집계했다

[실험 기록](experience-trust-followup.md#r8262-기억-오류가-일으킨-손실과-우연한-개선을-다시-집계했다)에서 입력과 검증 범위를 확인한다.

## R8263 확인과 맞는 관계 하나를 고정해 내부 쓰기를 실행했다

[실험 기록](experience-trust-followup.md#r8263-확인과-맞는-관계-하나를-고정해-내부-쓰기를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8264 한 관계를 지정하면 두 모델 모두 직접 계산과 같은 성적에 도달했다

[실험 기록](experience-trust-followup.md#r8264-한-관계를-지정하면-두-모델-모두-직접-계산과-같은-성적에-도달했다)에서 입력과 검증 범위를 확인한다.

## R8265 같은 관계를 내부와 직접 계산에 적용한 행별 답을 대조했다

[실험 기록](experience-trust-followup.md#r8265-같은-관계를-내부와-직접-계산에-적용한-행별-답을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8266 현재 요청과 과거 기록 중 한 번의 확인을 어디에 쓸지 정했다

[실험 기록](experience-trust-followup.md#r8266-현재-요청과-과거-기록-중-한-번의-확인을-어디에-쓸지-정했다)에서 입력과 검증 범위를 확인한다.

## R8267 오류율 절반에서 확인 대상을 고르는 이득이 두 모델에서 나타났다

[실험 기록](experience-trust-followup.md#r8267-오류율-절반에서-확인-대상을-고르는-이득이-두-모델에서-나타났다)에서 입력과 검증 범위를 확인한다.

## R8268 확인 대상 선택의 이득이 어디에 집중됐는지 확인했다

[실험 기록](experience-trust-followup.md#r8268-확인-대상-선택의-이득이-어디에-집중됐는지-확인했다)에서 입력과 검증 범위를 확인한다.

## R8269 다른 경험도 같은 수정을 지지할 때만 고치는 비교를 고정했다

[실험 기록](experience-trust-followup.md#r8269-다른-경험도-같은-수정을-지지할-때만-고치는-비교를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8270 현재 보고도 틀릴 수 있을 때 선별 정정의 이득은 조건에 따라 달랐다

[실험 기록](experience-trust-followup.md#r8270-현재-보고도-틀릴-수-있을-때-선별-정정의-이득은-조건에-따라-달랐다)에서 입력과 검증 범위를 확인한다.

## R8271 신뢰도 두 가지를 분리해 다시 계산했다

[실험 기록](experience-trust-followup.md#r8271-신뢰도-두-가지를-분리해-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8272 같은 뜻의 한영 문장과 별도 과거 기록을 준비했다

[실험 기록](experience-trust-followup.md#r8272-같은-뜻의-한영-문장과-별도-과거-기록을-준비했다)에서 입력과 검증 범위를 확인한다.

## R8273 Qwen에서 일부 오류와 전체 반전의 예측을 분리했다

[실험 기록](experience-trust-followup.md#r8273-qwen에서-일부-오류와-전체-반전의-예측을-분리했다)에서 입력과 검증 범위를 확인한다.

## R8274 Gemma에서 한영 짝 자료의 두 응답을 저장했다

[실험 기록](experience-trust-followup.md#r8274-gemma에서-한영-짝-자료의-두-응답을-저장했다)에서 입력과 검증 범위를 확인한다.

## R8275 현재 확인과 과거 확인의 예측을 따로 고정했다

[실험 기록](experience-trust-followup.md#r8275-현재-확인과-과거-확인의-예측을-따로-고정했다)에서 입력과 검증 범위를 확인한다.

## R8276 손상된 기억의 비중을 줄여도 직접 계산을 앞서지 못했다

[실험 기록](experience-trust-followup.md#r8276-손상된-기억의-비중을-줄여도-직접-계산을-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R8277 문장과 기록에서 정답 및 대조군을 다시 구성했다

[실험 기록](experience-trust-followup.md#r8277-문장과-기록에서-정답-및-대조군을-다시-구성했다)에서 입력과 검증 범위를 확인한다.

## R8278 기존 과거 확인 전략을 짝지은 문장에 재적용했다

[실험 기록](experience-trust-followup.md#r8278-기존-과거-확인-전략을-짝지은-문장에-재적용했다)에서 입력과 검증 범위를 확인한다.

## R8279 한 건 전체 반전에서는 Gemma에서만 확인 선택 기준을 통과했다

[실험 기록](experience-trust-followup.md#r8279-한-건-전체-반전에서는-gemma에서만-확인-선택-기준을-통과했다)에서 입력과 검증 범위를 확인한다.

## R8280 기존 이득이 영어 밖으로 옮겨갔는지 검산했다

[실험 기록](experience-trust-followup.md#r8280-기존-이득이-영어-밖으로-옮겨갔는지-검산했다)에서 입력과 검증 범위를 확인한다.

## R8281 두 칸 손상의 모든 위치에서 확인 대상 선택을 고정했다

[실험 기록](experience-trust-followup.md#r8281-두-칸-손상의-모든-위치에서-확인-대상-선택을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8282 두 칸 오류에서는 현재 확인이 과거 확인보다 유리했다

[실험 기록](experience-trust-followup.md#r8282-두-칸-오류에서는-현재-확인이-과거-확인보다-유리했다)에서 입력과 검증 범위를 확인한다.

## R8283 손상 위치를 독립 표본으로 세지 않고 다시 검산했다

[실험 기록](experience-trust-followup.md#r8283-손상-위치를-독립-표본으로-세지-않고-다시-검산했다)에서 입력과 검증 범위를 확인한다.

## R8284 상위 두 관계의 답이 갈리는 질문을 고정했다

[실험 기록](experience-trust-followup.md#r8284-상위-두-관계의-답이-갈리는-질문을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8285 상위 두 관계를 가르는 질문의 실측 이득은 작았다

[실험 기록](experience-trust-followup.md#r8285-상위-두-관계를-가르는-질문의-실측-이득은-작았다)에서 입력과 검증 범위를 확인한다.

## R8286 한 비트의 이론상 상한과 관측 결과를 대조했다

[실험 기록](experience-trust-followup.md#r8286-한-비트의-이론상-상한과-관측-결과를-대조했다)에서 입력과 검증 범위를 확인한다.

## R8287 이번 요청에서 기억 사용이 철회됐는지 묻는 문구를 구성했다

[실험 기록](experience-trust-followup.md#r8287-이번-요청에서-기억-사용이-철회됐는지-묻는-문구를-구성했다)에서 입력과 검증 범위를 확인한다.

## R8288 Qwen의 지시문별 쓰기 직전 표현과 출력 변화를 기록했다

[실험 기록](experience-trust-followup.md#r8288-qwen의-지시문별-쓰기-직전-표현과-출력-변화를-기록했다)에서 입력과 검증 범위를 확인한다.

## R8289 Gemma에서 같은 지시 철회 비교를 수집했다

[실험 기록](experience-trust-followup.md#r8289-gemma에서-같은-지시-철회-비교를-수집했다)에서 입력과 검증 범위를 확인한다.

## R8290 훈련 문장의 내부 표현으로 두 허용 판단기를 고정했다

[실험 기록](experience-trust-followup.md#r8290-훈련-문장의-내부-표현으로-두-허용-판단기를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8291 마지막 토큰의 선형 판단은 지시 철회에 실패했다

[실험 기록](experience-trust-followup.md#r8291-마지막-토큰의-선형-판단은-지시-철회에-실패했다)에서 입력과 검증 범위를 확인한다.

## R8292 철회 지시의 의미와 같은 길이의 문장 쌍을 다시 확인했다

[실험 기록](experience-trust-followup.md#r8292-철회-지시의-의미와-같은-길이의-문장-쌍을-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R8293 현재 요청과 지시의 역할을 따로 바꾼 한영 문장을 준비했다

[실험 기록](experience-trust-followup.md#r8293-현재-요청과-지시의-역할을-따로-바꾼-한영-문장을-준비했다)에서 입력과 검증 범위를 확인한다.

## R8294 Qwen에서 지시의 두 부분을 모델 안에서 읽었다

[실험 기록](experience-trust-followup.md#r8294-qwen에서-지시의-두-부분을-모델-안에서-읽었다)에서 입력과 검증 범위를 확인한다.

## R8295 Gemma에서 두 표적을 학습하고 지시별 내부 쓰기를 실행했다

[실험 기록](experience-trust-followup.md#r8295-gemma에서-두-표적을-학습하고-지시별-내부-쓰기를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8296 두 역할과 한 벡터 대조의 예측을 고정했다

[실험 기록](experience-trust-followup.md#r8296-두-역할과-한-벡터-대조의-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8297 지시 구분과 철회 출력 보존을 두 모델이 통과했다

[실험 기록](experience-trust-followup.md#r8297-지시-구분과-철회-출력-보존을-두-모델이-통과했다)에서 입력과 검증 범위를 확인한다.

## R8298 문장의 역할과 가중치를 권한 판단과 분리해 검산했다

[실험 기록](experience-trust-followup.md#r8298-문장의-역할과-가중치를-권한-판단과-분리해-검산했다)에서 입력과 검증 범위를 확인한다.

## R8299 원문 판독과 도구 행동을 조합해 예측을 저장했다

[실험 기록](experience-trust-followup.md#r8299-원문-판독과-도구-행동을-조합해-예측을-저장했다)에서 입력과 검증 범위를 확인한다.

## R8300 지시를 맞혀도 직접 행동 계산에 뒤처졌다

[실험 기록](experience-trust-followup.md#r8300-지시를-맞혀도-직접-행동-계산에-뒤처졌다)에서 입력과 검증 범위를 확인한다.

## R8301 직접 44가지 조합과 지시별 정답을 대조했다

[실험 기록](experience-trust-followup.md#r8301-직접-44가지-조합과-지시별-정답을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8302 두 역할을 직접 가르치는 효과와 문장 위치의 효과를 나눴다

[실험 기록](experience-trust-followup.md#r8302-두-역할을-직접-가르치는-효과와-문장-위치의-효과를-나눴다)에서 입력과 검증 범위를 확인한다.

## R8303 선형 단일 표적은 뒤처졌지만 2차 판독은 비슷했다

[실험 기록](experience-trust-followup.md#r8303-선형-단일-표적은-뒤처졌지만-2차-판독은-비슷했다)에서 입력과 검증 범위를 확인한다.

## R8304 허용 판단 오류가 어느 역할에서 생겼는지 다시 계산했다

[실험 기록](experience-trust-followup.md#r8304-허용-판단-오류가-어느-역할에서-생겼는지-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8305 기억을 읽기 전의 판단과 재허용 시험을 준비했다

[실험 기록](experience-trust-followup.md#r8305-기억을-읽기-전의-판단과-재허용-시험을-준비했다)에서 입력과 검증 범위를 확인한다.

## R8306 Qwen에서 허용된 요청만 기록을 불러오게 했다

[실험 기록](experience-trust-followup.md#r8306-qwen에서-허용된-요청만-기록을-불러오게-했다)에서 입력과 검증 범위를 확인한다.

## R8307 Gemma에서 지시를 뒤집고 같은 지시로 되돌렸다

[실험 기록](experience-trust-followup.md#r8307-gemma에서-지시를-뒤집고-같은-지시로-되돌렸다)에서 입력과 검증 범위를 확인한다.

## R8308 실제 조회 번호와 지시별 행동을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r8308-실제-조회-번호와-지시별-행동을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8309 새 표현에서 두 모델 모두 철회 보존 기준에 미달했다

[실험 기록](experience-trust-followup.md#r8309-새-표현에서-두-모델-모두-철회-보존-기준에-미달했다)에서 입력과 검증 범위를 확인한다.

## R8310 문장 역할과 조회 기록을 독립적으로 대조했다

[실험 기록](experience-trust-followup.md#r8310-문장-역할과-조회-기록을-독립적으로-대조했다)에서 입력과 검증 범위를 확인한다.

## R8311 같은 판정으로 세 쓰기와 직접 계산 및 쓰기 끔을 비교했다

[실험 기록](experience-trust-followup.md#r8311-같은-판정으로-세-쓰기와-직접-계산-및-쓰기-끔을-비교했다)에서 입력과 검증 범위를 확인한다.

## R8312 여러 후보를 함께 쓰는 방식이 직접 계산과 한 규칙 쓰기를 넘지 못했다

[실험 기록](experience-trust-followup.md#r8312-여러-후보를-함께-쓰는-방식이-직접-계산과-한-규칙-쓰기를-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8313 모든 행동 후보와 재표집 구간을 원본에서 다시 계산했다

[실험 기록](experience-trust-followup.md#r8313-모든-행동-후보와-재표집-구간을-원본에서-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8314 같은 횟수로 본 두 표현을 섞는 방법만 바꿨다

[실험 기록](experience-trust-followup.md#r8314-같은-횟수로-본-두-표현을-섞는-방법만-바꿨다)에서 입력과 검증 범위를 확인한다.

## R8315 Qwen에서 고정 짝과 전체 조합을 따로 학습했다

[실험 기록](experience-trust-followup.md#r8315-qwen에서-고정-짝과-전체-조합을-따로-학습했다)에서 입력과 검증 범위를 확인한다.

## R8316 Gemma에서 같은 지시와 조회 경로를 시험했다

[실험 기록](experience-trust-followup.md#r8316-gemma에서-같은-지시와-조회-경로를-시험했다)에서 입력과 검증 범위를 확인한다.

## R8317 판독기 여섯 가지를 고정하고 조회 기록을 대조했다

[실험 기록](experience-trust-followup.md#r8317-판독기-여섯-가지를-고정하고-조회-기록을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8318 지시 조합 전체를 학습해도 고정 짝에 앞서지 못했다

[실험 기록](experience-trust-followup.md#r8318-지시-조합-전체를-학습해도-고정-짝에-앞서지-못했다)에서 입력과 검증 범위를 확인한다.

## R8319 두 언어의 배치와 학습 문장 빈도를 검산했다

[실험 기록](experience-trust-followup.md#r8319-두-언어의-배치와-학습-문장-빈도를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8320 가장 가까운 과거의 설명이 하나일 때만 그 기록을 사용했다

[실험 기록](experience-trust-followup.md#r8320-가장-가까운-과거의-설명이-하나일-때만-그-기록을-사용했다)에서 입력과 검증 범위를 확인한다.

## R8321 기억을 쓴 효과와 모델 안에서만 생기는 이득을 구분했다

[실험 기록](experience-trust-followup.md#r8321-기억을-쓴-효과와-모델-안에서만-생기는-이득을-구분했다)에서 입력과 검증 범위를 확인한다.

## R8322 두 응답에서 쓰기 세 가지와 모든 직접 행동을 대조했다

[실험 기록](experience-trust-followup.md#r8322-두-응답에서-쓰기-세-가지와-모든-직접-행동을-대조했다)에서 입력과 검증 범위를 확인한다.

## R8323 가장 가까운 기록 여덟 칸의 모든 손상을 시험했다

[실험 기록](experience-trust-followup.md#r8323-가장-가까운-기록-여덟-칸의-모든-손상을-시험했다)에서 입력과 검증 범위를 확인한다.

## R8324 세 칸이 틀렸을 때는 모호한 기록만 빼는 방법이 불리했다

[실험 기록](experience-trust-followup.md#r8324-세-칸이-틀렸을-때는-모호한-기록만-빼는-방법이-불리했다)에서 입력과 검증 범위를 확인한다.

## R8325 모든 마스크의 질문과 두 응답을 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r8325-모든-마스크의-질문과-두-응답을-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8326 한 번의 질문으로 두 가설의 최저 기대 성공률을 최대화했다

[실험 기록](experience-trust-followup.md#r8326-한-번의-질문으로-두-가설의-최저-기대-성공률을-최대화했다)에서 입력과 검증 범위를 확인한다.

## R8327 실제 최저 성적은 가장 가까운 과거를 제외한 대조가 높았다

[실험 기록](experience-trust-followup.md#r8327-실제-최저-성적은-가장-가까운-과거를-제외한-대조가-높았다)에서 입력과 검증 범위를 확인한다.

## R8328 한 질문의 모든 상태와 답에 따른 규칙 배정을 열거했다

[실험 기록](experience-trust-followup.md#r8328-한-질문의-모든-상태와-답에-따른-규칙-배정을-열거했다)에서 입력과 검증 범위를 확인한다.

## R8329 한 번만 질문하는 두 전략의 혼합 비율을 계산했다

[실험 기록](experience-trust-followup.md#r8329-한-번만-질문하는-두-전략의-혼합-비율을-계산했다)에서 입력과 검증 범위를 확인한다.

## R8330 모형에서 보장하는 최저 기대값이 높아져도 실제 성적은 부족했다

[실험 기록](experience-trust-followup.md#r8330-모형에서-보장하는-최저-기대값이-높아져도-실제-성적은-부족했다)에서 입력과 검증 범위를 확인한다.

## R8331 쌍대 최적값과 실제 관측의 차이를 구분했다

[실험 기록](experience-trust-followup.md#r8331-쌍대-최적값과-실제-관측의-차이를-구분했다)에서 입력과 검증 범위를 확인한다.

## R8332 같은 관측표에서 가능한 네 원인을 같은 횟수로 제시했다

[실험 기록](experience-trust-followup.md#r8332-같은-관측표에서-가능한-네-원인을-같은-횟수로-제시했다)에서 입력과 검증 범위를 확인한다.

## R8333 Qwen의 응답별 내부 쓰기 경로를 저장했다

[실험 기록](experience-trust-followup.md#r8333-qwen의-응답별-내부-쓰기-경로를-저장했다)에서 입력과 검증 범위를 확인한다.

## R8334 Gemma의 응답별 내부 쓰기 경로를 저장했다

[실험 기록](experience-trust-followup.md#r8334-gemma의-응답별-내부-쓰기-경로를-저장했다)에서 입력과 검증 범위를 확인한다.

## R8335 같은 기록에서 출발하는 질문과 조건부 예측을 고정했다

[실험 기록](experience-trust-followup.md#r8335-같은-기록에서-출발하는-질문과-조건부-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8336 두 번의 신뢰 가능한 확인으로 두 모델이 모든 표를 복원했다

[실험 기록](experience-trust-followup.md#r8336-두-번의-신뢰-가능한-확인으로-두-모델이-모든-표를-복원했다)에서 입력과 검증 범위를 확인한다.

## R8337 관측이 같은 요청의 네 원인과 개입 복원을 검산했다

[실험 기록](experience-trust-followup.md#r8337-관측이-같은-요청의-네-원인과-개입-복원을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8338 같은 응답에서 내부 쓰기 여섯 가지와 직접 계산 일곱 가지를 고정했다

[실험 기록](experience-trust-followup.md#r8338-같은-응답에서-내부-쓰기-여섯-가지와-직접-계산-일곱-가지를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8339 문장과 과거 후보를 함께 쓰면 개선됐지만 직접 계산을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8339-문장과-과거-후보를-함께-쓰면-개선됐지만-직접-계산을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8340 훈련 판독부터 답이 선택되지 않은 분기까지 다시 계산했다

[실험 기록](experience-trust-followup.md#r8340-훈련-판독부터-답이-선택되지-않은-분기까지-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8341 현재 문장과 충돌하면 과거 후보 제한을 해제하도록 고정했다

[실험 기록](experience-trust-followup.md#r8341-현재-문장과-충돌하면-과거-후보-제한을-해제하도록-고정했다)에서 입력과 검증 범위를 확인한다.

## R8342 기록을 뒤집은 조건에서 회복했지만 절반씩 섞으면 항상 해제에 졌다

[실험 기록](experience-trust-followup.md#r8342-기록을-뒤집은-조건에서-회복했지만-절반씩-섞으면-항상-해제에-졌다)에서 입력과 검증 범위를 확인한다.

## R8343 해제를 선택한 행과 과거의 유효성에 따른 차이를 검산했다

[실험 기록](experience-trust-followup.md#r8343-해제를-선택한-행과-과거의-유효성에-따른-차이를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8344 두 번째 확인 32회를 배정할 기준을 고정했다

[실험 기록](experience-trust-followup.md#r8344-두-번째-확인-32회를-배정할-기준을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8345 확신이 낮은 요청부터 확인하면 무작위 기대보다 개선됐다

[실험 기록](experience-trust-followup.md#r8345-확신이-낮은-요청부터-확인하면-무작위-기대보다-개선됐다)에서 입력과 검증 범위를 확인한다.

## R8346 확인 예산과 똑같은 일곱 칸을 채점한 결과를 검산했다

[실험 기록](experience-trust-followup.md#r8346-확인-예산과-똑같은-일곱-칸을-채점한-결과를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8347 현재 응답도 틀릴 수 있을 때 재확인과 새 질문을 선택했다

[실험 기록](experience-trust-followup.md#r8347-현재-응답도-틀릴-수-있을-때-재확인과-새-질문을-선택했다)에서 입력과 검증 범위를 확인한다.

## R8348 재확인은 유용했지만 간단한 충돌 규칙을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8348-재확인은-유용했지만-간단한-충돌-규칙을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8349 질문을 바꿀 때 첫 응답의 오류도 따라가도록 검산했다

[실험 기록](experience-trust-followup.md#r8349-질문을-바꿀-때-첫-응답의-오류도-따라가도록-검산했다)에서 입력과 검증 범위를 확인한다.

## R8350 조건 문장을 먼저 읽는 새 한영 시험을 고정했다

[실험 기록](experience-trust-followup.md#r8350-조건-문장을-먼저-읽는-새-한영-시험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8351 Qwen에서 조건을 영수증보다 먼저 읽었다

[실험 기록](experience-trust-followup.md#r8351-qwen에서-조건을-영수증보다-먼저-읽었다)에서 입력과 검증 범위를 확인한다.

## R8352 Gemma에서 상태를 바꿔 조건 표현을 확인했다

[실험 기록](experience-trust-followup.md#r8352-gemma에서-상태를-바꿔-조건-표현을-확인했다)에서 입력과 검증 범위를 확인한다.

## R8353 상태별 판독과 문장별 판독의 예측을 고정했다

[실험 기록](experience-trust-followup.md#r8353-상태별-판독과-문장별-판독의-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8354 한 번의 현재 확인과 조건 우선 판독을 비교했다

[실험 기록](experience-trust-followup.md#r8354-한-번의-현재-확인과-조건-우선-판독을-비교했다)에서 입력과 검증 범위를 확인한다.

## R8355 훈련 표적과 두 응답의 열 가지 선택을 검산했다

[실험 기록](experience-trust-followup.md#r8355-훈련-표적과-두-응답의-열-가지-선택을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8356 과거가 지지하는 규칙에 유한한 점수를 더했다

[실험 기록](experience-trust-followup.md#r8356-과거가-지지하는-규칙에-유한한-점수를-더했다)에서 입력과 검증 범위를 확인한다.

## R8357 유효한 과거와 반전 기록을 9대1로 평가했다

[실험 기록](experience-trust-followup.md#r8357-유효한-과거와-반전-기록을-9대1로-평가했다)에서 입력과 검증 범위를 확인한다.

## R8358 잘못된 과거를 포함한 가중 성공을 재구성했다

[실험 기록](experience-trust-followup.md#r8358-잘못된-과거를-포함한-가중-성공을-재구성했다)에서 입력과 검증 범위를 확인한다.

## R8359 추가 질문 예산 64회의 조건별 순위를 고정했다

[실험 기록](experience-trust-followup.md#r8359-추가-질문-예산-64회의-조건별-순위를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8360 한 번 더 물을 대상을 불확실한 순서로 골랐다

[실험 기록](experience-trust-followup.md#r8360-한-번-더-물을-대상을-불확실한-순서로-골랐다)에서 입력과 검증 범위를 확인한다.

## R8361 중복 추출에서도 64개만 다시 골랐다

[실험 기록](experience-trust-followup.md#r8361-중복-추출에서도-64개만-다시-골랐다)에서 입력과 검증 범위를 확인한다.

## R8362 서로 다른 세 가지 질문의 역할을 열거했다

[실험 기록](experience-trust-followup.md#r8362-서로-다른-세-가지-질문의-역할을-열거했다)에서 입력과 검증 범위를 확인한다.

## R8363 Qwen에서 반대편 두 번째 관계도 실행했다

[실험 기록](experience-trust-followup.md#r8363-qwen에서-반대편-두-번째-관계도-실행했다)에서 입력과 검증 범위를 확인한다.

## R8364 Gemma에서 반대편 두 번째 관계도 실행했다

[실험 기록](experience-trust-followup.md#r8364-gemma에서-반대편-두-번째-관계도-실행했다)에서 입력과 검증 범위를 확인한다.

## R8365 상위 두 원인을 가르는 질문을 선택했다

[실험 기록](experience-trust-followup.md#r8365-상위-두-원인을-가르는-질문을-선택했다)에서 입력과 검증 범위를 확인한다.

## R8366 유효성 확인과 원인 구별을 동일한 질문 수로 비교했다

[실험 기록](experience-trust-followup.md#r8366-유효성-확인과-원인-구별을-동일한-질문-수로-비교했다)에서 입력과 검증 범위를 확인한다.

## R8367 모든 질문의 실제 응답과 선택된 예측을 검산했다

[실험 기록](experience-trust-followup.md#r8367-모든-질문의-실제-응답과-선택된-예측을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8368 훈련 문장만으로 판독 점수의 배율을 정했다

[실험 기록](experience-trust-followup.md#r8368-훈련-문장만으로-판독-점수의-배율을-정했다)에서 입력과 검증 범위를 확인한다.

## R8369 보정한 배율을 과거의 신뢰도와 결합했다

[실험 기록](experience-trust-followup.md#r8369-보정한-배율을-과거의-신뢰도와-결합했다)에서 입력과 검증 범위를 확인한다.

## R8370 보류한 문장을 빼고 어휘와 중심을 처음부터 재구성했다

[실험 기록](experience-trust-followup.md#r8370-보류한-문장을-빼고-어휘와-중심을-처음부터-재구성했다)에서 입력과 검증 범위를 확인한다.

## R8371 모델별 16384개 단일 관계 행동을 정답 없이 정렬했다

[실험 기록](experience-trust-followup.md#r8371-모델별-16384개-단일-관계-행동을-정답-없이-정렬했다)에서 입력과 검증 범위를 확인한다.

## R8372 같은 관계를 선택할 때 얻을 수 있는 이득 상한을 계산했다

[실험 기록](experience-trust-followup.md#r8372-같은-관계를-선택할-때-얻을-수-있는-이득-상한을-계산했다)에서 입력과 검증 범위를 확인한다.

## R8373 전체 단일 관계 쓰기를 원래 로짓에서 재구성했다

[실험 기록](experience-trust-followup.md#r8373-전체-단일-관계-쓰기를-원래-로짓에서-재구성했다)에서 입력과 검증 범위를 확인한다.

## R8374 후보 행동이 다른 행에서 모델의 로짓 차이를 읽었다

[실험 기록](experience-trust-followup.md#r8374-후보-행동이-다른-행에서-모델의-로짓-차이를-읽었다)에서 입력과 검증 범위를 확인한다.

## R8375 가중 쓰기의 로짓으로 질문 우선순위를 정했다

[실험 기록](experience-trust-followup.md#r8375-가중-쓰기의-로짓으로-질문-우선순위를-정했다)에서 입력과 검증 범위를 확인한다.

## R8376 첫 응답 양쪽의 행 선택과 점수 차이를 검산했다

[실험 기록](experience-trust-followup.md#r8376-첫-응답-양쪽의-행-선택과-점수-차이를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8377 개별 배송 기록과 공급사별 자료를 분리했다

[실험 기록](experience-trust-followup.md#r8377-개별-배송-기록과-공급사별-자료를-분리했다)에서 입력과 검증 범위를 확인한다.

## R8378 Qwen에 과거 공급사와 확인 뒤 공급사 분포를 함께 썼다

[실험 기록](experience-trust-followup.md#r8378-qwen에-과거-공급사와-확인-뒤-공급사-분포를-함께-썼다)에서 입력과 검증 범위를 확인한다.

## R8379 Gemma에서 같은 경험과 관계를 학습했다

[실험 기록](experience-trust-followup.md#r8379-gemma에서-같은-경험과-관계를-학습했다)에서 입력과 검증 범위를 확인한다.

## R8380 두 질문의 모든 분기와 네 직접 계산을 고정했다

[실험 기록](experience-trust-followup.md#r8380-두-질문의-모든-분기와-네-직접-계산을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8381 한 번 확인한 뒤 학습한 관계와 개별 경험의 기여를 분리했다

[실험 기록](experience-trust-followup.md#r8381-한-번-확인한-뒤-학습한-관계와-개별-경험의-기여를-분리했다)에서 입력과 검증 범위를 확인한다.

## R8382 가능한 공급사 전환과 예외 유지 가설을 열거해 검산했다

[실험 기록](experience-trust-followup.md#r8382-가능한-공급사-전환과-예외-유지-가설을-열거해-검산했다)에서 입력과 검증 범위를 확인한다.

## R8383 조회 전과 첫 답 이후의 질문을 정했다

[실험 기록](experience-trust-followup.md#r8383-조회-전과-첫-답-이후의-질문을-정했다)에서 입력과 검증 범위를 확인한다.

## R8384 Qwen에서 두 응답으로 예외 상태를 갱신했다

[실험 기록](experience-trust-followup.md#r8384-qwen에서-두-응답으로-예외-상태를-갱신했다)에서 입력과 검증 범위를 확인한다.

## R8385 Gemma에서 같은 순서로 공급사와 예외 상태를 갱신했다

[실험 기록](experience-trust-followup.md#r8385-gemma에서-같은-순서로-공급사와-예외-상태를-갱신했다)에서 입력과 검증 범위를 확인한다.

## R8386 가능한 두 응답의 16가지 조합을 고정했다

[실험 기록](experience-trust-followup.md#r8386-가능한-두-응답의-16가지-조합을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8387 철회된 예외와 유지된 예외를 따로 채점했다

[실험 기록](experience-trust-followup.md#r8387-철회된-예외와-유지된-예외를-따로-채점했다)에서 입력과 검증 범위를 확인한다.

## R8388 추가 확인의 통계와 식별 한계를 검산했다

[실험 기록](experience-trust-followup.md#r8388-추가-확인의-통계와-식별-한계를-검산했다)에서 입력과 검증 범위를 확인한다.

## R8389 추가 확인으로 첫 답이 바뀌는 가치를 미리 계산했다

[실험 기록](experience-trust-followup.md#r8389-추가-확인으로-첫-답이-바뀌는-가치를-미리-계산했다)에서 입력과 검증 범위를 확인한다.

## R8390 네 건 중 한 건에만 추가 확인을 배정했다

[실험 기록](experience-trust-followup.md#r8390-네-건-중-한-건에만-추가-확인을-배정했다)에서 입력과 검증 범위를 확인한다.

## R8391 제한된 예산을 다시 배정해 검산했다

[실험 기록](experience-trust-followup.md#r8391-제한된-예산을-다시-배정해-검산했다)에서 입력과 검증 범위를 확인한다.

## R8392 동결한 어댑터를 위한 독립 이력을 만들었다

[실험 기록](experience-trust-followup.md#r8392-동결한-어댑터를-위한-독립-이력을-만들었다)에서 입력과 검증 범위를 확인한다.

## R8393 새 이력에 동결한 Qwen 어댑터를 적용했다

[실험 기록](experience-trust-followup.md#r8393-새-이력에-동결한-qwen-어댑터를-적용했다)에서 입력과 검증 범위를 확인한다.

## R8394 Gemma의 같은 어댑터를 다시 불러와 예측했다

[실험 기록](experience-trust-followup.md#r8394-gemma의-같은-어댑터를-다시-불러와-예측했다)에서 입력과 검증 범위를 확인한다.

## R8395 첫 예측을 유지할 수 있는 조건을 모든 경로에 적용했다

[실험 기록](experience-trust-followup.md#r8395-첫-예측을-유지할-수-있는-조건을-모든-경로에-적용했다)에서 입력과 검증 범위를 확인한다.

## R8396 새 이력 4,096개에서 유효한 개별 경험의 보존을 재시험했다

[실험 기록](experience-trust-followup.md#r8396-새-이력-4096개에서-유효한-개별-경험의-보존을-재시험했다)에서 입력과 검증 범위를 확인한다.

## R8397 실제 실행과 개별 예외의 이득과 손실을 다시 계산했다

[실험 기록](experience-trust-followup.md#r8397-실제-실행과-개별-예외의-이득과-손실을-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8398 계정 설명과 행동 요청을 교차한 한영 시험을 고정했다

[실험 기록](experience-trust-followup.md#r8398-계정-설명과-행동-요청을-교차한-한영-시험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8399 Qwen에서 기록을 읽기 전의 요청을 인코딩했다

[실험 기록](experience-trust-followup.md#r8399-qwen에서-기록을-읽기-전의-요청을-인코딩했다)에서 입력과 검증 범위를 확인한다.

## R8400 Gemma에서 같은 1,656개 입력과 576개 독립 문장을 읽었다

[실험 기록](experience-trust-followup.md#r8400-gemma에서-같은-1656개-입력과-576개-독립-문장을-읽었다)에서 입력과 검증 범위를 확인한다.

## R8401 일곱 가지 방법의 조회 결정을 배송 기록을 열기 전에 고정했다

[실험 기록](experience-trust-followup.md#r8401-일곱-가지-방법의-조회-결정을-배송-기록을-열기-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8402 조회 지시와 계정 선택을 따로 채점했다

[실험 기록](experience-trust-followup.md#r8402-조회-지시와-계정-선택을-따로-채점했다)에서 입력과 검증 범위를 확인한다.

## R8403 한영 계정 배정과 판독 결정을 원문에서 다시 검증했다

[실험 기록](experience-trust-followup.md#r8403-한영-계정-배정과-판독-결정을-원문에서-다시-검증했다)에서 입력과 검증 범위를 확인한다.

## R8404 선택을 고정한 뒤 해당 계정의 두 배송일을 실제로 조회했다

[실험 기록](experience-trust-followup.md#r8404-선택을-고정한-뒤-해당-계정의-두-배송일을-실제로-조회했다)에서 입력과 검증 범위를 확인한다.

## R8405 Qwen에서 실제 요청을 읽은 마지막 층에 선택한 이력을 썼다

[실험 기록](experience-trust-followup.md#r8405-qwen에서-실제-요청을-읽은-마지막-층에-선택한-이력을-썼다)에서 입력과 검증 범위를 확인한다.

## R8406 Gemma에서 같은 어댑터의 긴 문맥과 짧은 문맥 출력을 수집했다

[실험 기록](experience-trust-followup.md#r8406-gemma에서-같은-어댑터의-긴-문맥과-짧은-문맥-출력을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8407 원래 문맥과 표준 질의, 직접 계산의 답을 고정했다

[실험 기록](experience-trust-followup.md#r8407-원래-문맥과-표준-질의-직접-계산의-답을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8408 정확한 계정의 배송일과 대응하는 무조회까지 한 번에 채점했다

[실험 기록](experience-trust-followup.md#r8408-정확한-계정의-배송일과-대응하는-무조회까지-한-번에-채점했다)에서 입력과 검증 범위를 확인한다.

## R8409 잘못된 대상과 추가 확인 기록을 계정별로 검산했다

[실험 기록](experience-trust-followup.md#r8409-잘못된-대상과-추가-확인-기록을-계정별로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8410 새 표현과 상품을 언급하는 무조회 요청을 추가했다

[실험 기록](experience-trust-followup.md#r8410-새-표현과-상품을-언급하는-무조회-요청을-추가했다)에서 입력과 검증 범위를 확인한다.

## R8411 Qwen에서 표현을 바꾼 요청과 새 부정 예시를 읽었다

[실험 기록](experience-trust-followup.md#r8411-qwen에서-표현을-바꾼-요청과-새-부정-예시를-읽었다)에서 입력과 검증 범위를 확인한다.

## R8412 Gemma에서 동일한 새 언어 패널을 수집했다

[실험 기록](experience-trust-followup.md#r8412-gemma에서-동일한-새-언어-패널을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8413 부정 예시를 학습하고 두 순서의 결정을 합쳤다

[실험 기록](experience-trust-followup.md#r8413-부정-예시를-학습하고-두-순서의-결정을-합쳤다)에서 입력과 검증 범위를 확인한다.

## R8414 설명 순서를 바꿔 대상을 고르고 주변 요청의 허용을 검사했다

[실험 기록](experience-trust-followup.md#r8414-설명-순서를-바꿔-대상을-고르고-주변-요청의-허용을-검사했다)에서 입력과 검증 범위를 확인한다.

## R8415 허용 문턱과 부정 요청, 정순·역순의 효과를 독립적으로 검산했다

[실험 기록](experience-trust-followup.md#r8415-허용-문턱과-부정-요청-정순역순의-효과를-독립적으로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8416 인용 안과 밖의 행동을 교차한 훈련과 시험을 만들었다

[실험 기록](experience-trust-followup.md#r8416-인용-안과-밖의-행동을-교차한-훈련과-시험을-만들었다)에서 입력과 검증 범위를 확인한다.

## R8417 Qwen에서 사건과 인용문을 따로 읽었다

[실험 기록](experience-trust-followup.md#r8417-qwen에서-사건과-인용문을-따로-읽었다)에서 입력과 검증 범위를 확인한다.

## R8418 Gemma에 같은 일곱 종류의 지시를 제시했다

[실험 기록](experience-trust-followup.md#r8418-gemma에-같은-일곱-종류의-지시를-제시했다)에서 입력과 검증 범위를 확인한다.

## R8419 계정과 일곱 방식의 조회 허용 결정을 채점 전에 고정했다

[실험 기록](experience-trust-followup.md#r8419-계정과-일곱-방식의-조회-허용-결정을-채점-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8420 행동과 내용을 분리하자 필요한 조회까지 차단했다

[실험 기록](experience-trust-followup.md#r8420-행동과-내용을-분리하자-필요한-조회까지-차단했다)에서 입력과 검증 범위를 확인한다.

## R8421 인용과 직접 지시 쌍을 검산하고 문장부호의 영향을 의심했다

[실험 기록](experience-trust-followup.md#r8421-인용과-직접-지시-쌍을-검산하고-문장부호의-영향을-의심했다)에서 입력과 검증 범위를 확인한다.

## R8422 내용 끝의 마침표만 바꾼 336쌍을 만들었다

[실험 기록](experience-trust-followup.md#r8422-내용-끝의-마침표만-바꾼-336쌍을-만들었다)에서 입력과 검증 범위를 확인한다.

## R8423 Qwen에서 새 행동과 원래 비용 측정 문장을 따로 읽었다

[실험 기록](experience-trust-followup.md#r8423-qwen에서-새-행동과-원래-비용-측정-문장을-따로-읽었다)에서 입력과 검증 범위를 확인한다.

## R8424 Gemma에서도 같은 부호 쌍과 인코딩 대조를 수집했다

[실험 기록](experience-trust-followup.md#r8424-gemma에서도-같은-부호-쌍과-인코딩-대조를-수집했다)에서 입력과 검증 범위를 확인한다.

## R8425 두 형태로 학습한 분리 판독과 일곱 대조를 고정했다

[실험 기록](experience-trust-followup.md#r8425-두-형태로-학습한-분리-판독과-일곱-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8426 마침표 하나에 바뀌던 판단은 줄었지만 잘못된 허용은 남았다

[실험 기록](experience-trust-followup.md#r8426-마침표-하나에-바뀌던-판단은-줄었지만-잘못된-허용은-남았다)에서 입력과 검증 범위를 확인한다.

## R8427 336쌍의 유일한 변경 위치와 집단별 성공률을 별도로 검산했다

[실험 기록](experience-trust-followup.md#r8427-336쌍의-유일한-변경-위치와-집단별-성공률을-별도로-검산했다)에서 입력과 검증 범위를 확인한다.

## R8428 세 계정 선택을 고정하고 네 세트의 새 배송 이력을 열었다

[실험 기록](experience-trust-followup.md#r8428-세-계정-선택을-고정하고-네-세트의-새-배송-이력을-열었다)에서 입력과 검증 범위를 확인한다.

## R8429 Qwen에서 세 경로의 내부와 외부 쓰기를 모두 실행했다

[실험 기록](experience-trust-followup.md#r8429-qwen에서-세-경로의-내부와-외부-쓰기를-모두-실행했다)에서 입력과 검증 범위를 확인한다.

## R8430 Gemma에서 같은 세 경로와 두 가지 쓰기 위치를 실행했다

[실험 기록](experience-trust-followup.md#r8430-gemma에서-같은-세-경로와-두-가지-쓰기-위치를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8431 세 계정 선택과 일곱 예측 방식을 교차한 결정을 고정했다

[실험 기록](experience-trust-followup.md#r8431-세-계정-선택과-일곱-예측-방식을-교차한-결정을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8432 같은 이력에서 계정 판독과 내부 쓰기 효과를 분리했다

[실험 기록](experience-trust-followup.md#r8432-같은-이력에서-계정-판독과-내부-쓰기-효과를-분리했다)에서 입력과 검증 범위를 확인한다.

## R8433 선택부터 배송일까지 같은 경로의 실제 판독을 검산했다

[실험 기록](experience-trust-followup.md#r8433-선택부터-배송일까지-같은-경로의-실제-판독을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8434 미래를 열기 전에 목표 상품과 언어만 배정했다

[실험 기록](experience-trust-followup.md#r8434-미래를-열기-전에-목표-상품과-언어만-배정했다)에서 입력과 검증 범위를 확인한다.

## R8435 Qwen에서 실제 응답을 받기 전에 가능한 관측 경로를 전부 판독했다

[실험 기록](experience-trust-followup.md#r8435-qwen에서-실제-응답을-받기-전에-가능한-관측-경로를-전부-판독했다)에서 입력과 검증 범위를 확인한다.

## R8436 Gemma에서 같은 질문 후보와 관측 경로를 계산했다

[실험 기록](experience-trust-followup.md#r8436-gemma에서-같은-질문-후보와-관측-경로를-계산했다)에서 입력과 검증 범위를 확인한다.

## R8437 예상 적중 수를 기준으로 판독기별 두 단계 질문을 고정했다

[실험 기록](experience-trust-followup.md#r8437-예상-적중-수를-기준으로-판독기별-두-단계-질문을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8438 같은 두 질문 예산에서 판독기별 질문 선택의 효과를 측정했다

[실험 기록](experience-trust-followup.md#r8438-같은-두-질문-예산에서-판독기별-질문-선택의-효과를-측정했다)에서 입력과 검증 범위를 확인한다.

## R8439 32개 가설과 모든 계정의 질문 경로를 다시 계산했다

[실험 기록](experience-trust-followup.md#r8439-32개-가설과-모든-계정의-질문-경로를-다시-계산했다)에서 입력과 검증 범위를 확인한다.

## R8440 예외 유지율을 바꾸기 전 독립 이력과 질문 후보를 고정했다

[실험 기록](experience-trust-followup.md#r8440-예외-유지율을-바꾸기-전-독립-이력과-질문-후보를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8441 Qwen에서 새 계정의 가상 확인 경로를 수집했다

[실험 기록](experience-trust-followup.md#r8441-qwen에서-새-계정의-가상-확인-경로를-수집했다)에서 입력과 검증 범위를 확인한다.

## R8442 Gemma에서 같은 경로를 수집하고 내부 정정을 실행했다

[실험 기록](experience-trust-followup.md#r8442-gemma에서-같은-경로를-수집하고-내부-정정을-실행했다)에서 입력과 검증 범위를 확인한다.

## R8443 네 환경의 평균과 최대 손실에 따라 고른 질문을 각각 고정했다

[실험 기록](experience-trust-followup.md#r8443-네-환경의-평균과-최대-손실에-따라-고른-질문을-각각-고정했다)에서 입력과 검증 범위를 확인한다.

## R8444 불리한 환경의 정답률을 높였으나 외부 쓰기가 더 높았다

[실험 기록](experience-trust-followup.md#r8444-불리한-환경의-정답률을-높였으나-외부-쓰기가-더-높았다)에서 입력과 검증 범위를 확인한다.

## R8445 324개 질문표와 두 번의 실제 응답, 환경별 최솟값을 독립 검산했다

[실험 기록](experience-trust-followup.md#r8445-324개-질문표와-두-번의-실제-응답-환경별-최솟값을-독립-검산했다)에서 입력과 검증 범위를 확인한다.

## R8446 한 주문 늦게 결과가 돌아오는 독립 흐름을 만들었다

[실험 기록](experience-trust-followup.md#r8446-한-주문-늦게-결과가-돌아오는-독립-흐름을-만들었다)에서 입력과 검증 범위를 확인한다.

## R8447 Qwen의 세 판독기에 같은 순서의 주문을 학습시켰다

[실험 기록](experience-trust-followup.md#r8447-qwen의-세-판독기에-같은-순서의-주문을-학습시켰다)에서 입력과 검증 범위를 확인한다.

## R8448 Gemma에서 같은 정보와 학습 횟수로 세 판독기를 훈련했다

[실험 기록](experience-trust-followup.md#r8448-gemma에서-같은-정보와-학습-횟수로-세-판독기를-훈련했다)에서 입력과 검증 범위를 확인한다.

## R8449 세 판독기와 이전 기록 제거 및 베이즈 대조를 고정했다

[실험 기록](experience-trust-followup.md#r8449-세-판독기와-이전-기록-제거-및-베이즈-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8450 연속 주문의 기억은 유효, 지연된 정답의 기여는 미확정

[실험 기록](experience-trust-followup.md#r8450-연속-주문의-기억은-유효-지연된-정답의-기여는-미확정)에서 입력과 검증 범위를 확인한다.

## R8451 전환 직후 낡은 신뢰의 비용과 정정 검산

[실험 기록](experience-trust-followup.md#r8451-전환-직후-낡은-신뢰의-비용과-정정-검산)에서 입력과 검증 범위를 확인한다.

## R8452 고정된 네 가지 과거 기록 조건과 새 주문 흐름

[실험 기록](experience-trust-followup.md#r8452-고정된-네-가지-과거-기록-조건과-새-주문-흐름)에서 입력과 검증 범위를 확인한다.

## R8453 Qwen에서 조건별로 독립 훈련한 18개 판독기

[실험 기록](experience-trust-followup.md#r8453-qwen에서-조건별로-독립-훈련한-18개-판독기)에서 입력과 검증 범위를 확인한다.

## R8454 Gemma에서도 세 초기값과 같은 조건 6개를 사용했다

[실험 기록](experience-trust-followup.md#r8454-gemma에서도-세-초기값과-같은-조건-6개를-사용했다)에서 입력과 검증 범위를 확인한다.

## R8455 13개 예측과 비교 방법을 확정했다

[실험 기록](experience-trust-followup.md#r8455-13개-예측과-비교-방법을-확정했다)에서 입력과 검증 범위를 확인한다.

## R8456 과거 진단이 없을 때 실제 결과가 큰 도움을 줬다

[실험 기록](experience-trust-followup.md#r8456-과거-진단이-없을-때-실제-결과가-큰-도움을-줬다)에서 입력과 검증 범위를 확인한다.

## R8457 실제 전환 직후의 비용이 새 흐름에서도 나타났다

[실험 기록](experience-trust-followup.md#r8457-실제-전환-직후의-비용이-새-흐름에서도-나타났다)에서 입력과 검증 범위를 확인한다.

## R8458 새 관측으로만 계산한 변화 신호와 판독 조건을 고정했다

[실험 기록](experience-trust-followup.md#r8458-새-관측으로만-계산한-변화-신호와-판독-조건을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8459 Qwen의 세 학습 결과에 현재 관측과 과거 기억을 함께 적용했다

[실험 기록](experience-trust-followup.md#r8459-qwen의-세-학습-결과에-현재-관측과-과거-기억을-함께-적용했다)에서 입력과 검증 범위를 확인한다.

## R8460 Gemma에도 같은 전환 신호와 약화 조건을 적용했다

[실험 기록](experience-trust-followup.md#r8460-gemma에도-같은-전환-신호와-약화-조건을-적용했다)에서 입력과 검증 범위를 확인한다.

## R8461 두 모델의 예측과 4개 관계 계산 대조를 고정했다

[실험 기록](experience-trust-followup.md#r8461-두-모델의-예측과-4개-관계-계산-대조를-고정했다)에서 입력과 검증 범위를 확인한다.

## R8462 선택적 약화는 변화 직후 두 모델 모두 목표에 못 미쳤다

[실험 기록](experience-trust-followup.md#r8462-선택적-약화는-변화-직후-두-모델-모두-목표에-못-미쳤다)에서 입력과 검증 범위를 확인한다.

## R8463 변화 신호가 있어도 기존 답을 바꾸지 못한 오답을 확인했다

[실험 기록](experience-trust-followup.md#r8463-변화-신호가-있어도-기존-답을-바꾸지-못한-오답을-확인했다)에서 입력과 검증 범위를 확인한다.

## R8464 빈번한 전환을 겪는 훈련 흐름과 별개 시험 흐름을 고정했다

[실험 기록](experience-trust-followup.md#r8464-빈번한-전환을-겪는-훈련-흐름과-별개-시험-흐름을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8465 Qwen에서 세 판독 경로의 신뢰 비중을 따로 학습했다

[실험 기록](experience-trust-followup.md#r8465-qwen에서-세-판독-경로의-신뢰-비중을-따로-학습했다)에서 입력과 검증 범위를 확인한다.

## R8466 Gemma에서도 동일한 18개 학습과 20개 예측을 수집했다

[실험 기록](experience-trust-followup.md#r8466-gemma에서도-동일한-18개-학습과-20개-예측을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8467 세 시드별 24개 예측을 채점 전에 확정했다

[실험 기록](experience-trust-followup.md#r8467-세-시드별-24개-예측을-채점-전에-확정했다)에서 입력과 검증 범위를 확인한다.

## R8468 학습한 신뢰 조절은 전환 직후 개선됐지만 안정기에 손해를 냈다

[실험 기록](experience-trust-followup.md#r8468-학습한-신뢰-조절은-전환-직후-개선됐지만-안정기에-손해를-냈다)에서 입력과 검증 범위를 확인한다.

## R8469 안정기에도 약 3분의 1씩 기억을 약화했다

[실험 기록](experience-trust-followup.md#r8469-안정기에도-약-3분의-1씩-기억을-약화했다)에서 입력과 검증 범위를 확인한다.

## R8470 변화 근거가 약할 때 기존 경험을 보호하는 실험을 고정했다

[실험 기록](experience-trust-followup.md#r8470-변화-근거가-약할-때-기존-경험을-보호하는-실험을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8471 Qwen에서 근거가 약한 약화에 상한을 적용했다

[실험 기록](experience-trust-followup.md#r8471-qwen에서-근거가-약한-약화에-상한을-적용했다)에서 입력과 검증 범위를 확인한다.

## R8472 Gemma에서 같은 약화 상한과 고정 비중을 비교했다

[실험 기록](experience-trust-followup.md#r8472-gemma에서-같은-약화-상한과-고정-비중을-비교했다)에서 입력과 검증 범위를 확인한다.

## R8473 고정 비중과 학습 비중을 포함한 24개 예측을 보존했다

[실험 기록](experience-trust-followup.md#r8473-고정-비중과-학습-비중을-포함한-24개-예측을-보존했다)에서 입력과 검증 범위를 확인한다.

## R8474 약화에 상한을 두자 안정기 손실은 줄었지만 고정 비중을 넘지 못했다

[실험 기록](experience-trust-followup.md#r8474-약화에-상한을-두자-안정기-손실은-줄었지만-고정-비중을-넘지-못했다)에서 입력과 검증 범위를 확인한다.

## R8475 안정기 평균 약화율이 두 모델 모두 약 3%가 됐다

[실험 기록](experience-trust-followup.md#r8475-안정기-평균-약화율이-두-모델-모두-약-3가-됐다)에서 입력과 검증 범위를 확인한다.

## R8476 추가 조회 대상과 상품을 응답을 받기 전에 고정했다

[실험 기록](experience-trust-followup.md#r8476-추가-조회-대상과-상품을-응답을-받기-전에-고정했다)에서 입력과 검증 범위를 확인한다.

## R8477 배정된 주문만 실제 SQLite에서 한 번 더 확인했다

[실험 기록](experience-trust-followup.md#r8477-배정된-주문만-실제-sqlite에서-한-번-더-확인했다)에서 입력과 검증 범위를 확인한다.

## R8478 Qwen에서 세 번째 실제 응답을 관계 기억에 적용했다

[실험 기록](experience-trust-followup.md#r8478-qwen에서-세-번째-실제-응답을-관계-기억에-적용했다)에서 입력과 검증 범위를 확인한다.

## R8479 Gemma에서도 두 응답과 세 응답의 내부 갱신을 따로 저장했다

[실험 기록](experience-trust-followup.md#r8479-gemma에서도-두-응답과-세-응답의-내부-갱신을-따로-저장했다)에서 입력과 검증 범위를 확인한다.

## R8480 읽은 정보를 맞춘 23개 예측을 고정했다

[실험 기록](experience-trust-followup.md#r8480-읽은-정보를-맞춘-23개-예측을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8481 추가 확인의 효과는 통과, 불확실성 기준 대비 배정 우위는 미확정

[실험 기록](experience-trust-followup.md#r8481-추가-확인의-효과는-통과-불확실성-기준-대비-배정-우위는-미확정)에서 입력과 검증 범위를 확인한다.

## R8482 세 번째 응답과 누적 기억이 분리되는지 검산했다

[실험 기록](experience-trust-followup.md#r8482-세-번째-응답과-누적-기억이-분리되는지-검산했다)에서 입력과 검증 범위를 확인한다.

## R8483 동일 절차로 새 8,192건의 질문을 미리 고정했다

[실험 기록](experience-trust-followup.md#r8483-동일-절차로-새-8192건의-질문을-미리-고정했다)에서 입력과 검증 범위를 확인한다.

## R8484 새 계정에서 같은 예산으로 세 번째 응답을 수집했다

[실험 기록](experience-trust-followup.md#r8484-새-계정에서-같은-예산으로-세-번째-응답을-수집했다)에서 입력과 검증 범위를 확인한다.

## R8485 Qwen의 고정된 판독기로 새 주문을 처리했다

[실험 기록](experience-trust-followup.md#r8485-qwen의-고정된-판독기로-새-주문을-처리했다)에서 입력과 검증 범위를 확인한다.

## R8486 Gemma에서도 새 주문 흐름으로 같은 절차를 실행했다

[실험 기록](experience-trust-followup.md#r8486-gemma에서도-새-주문-흐름으로-같은-절차를-실행했다)에서 입력과 검증 범위를 확인한다.

## R8487 독립 재시험 예측을 확정했다

[실험 기록](experience-trust-followup.md#r8487-독립-재시험-예측을-확정했다)에서 입력과 검증 범위를 확인한다.

## R8488 선택적 추가 확인이 양쪽 모델의 독립 시험에서도 효과를 냈다

[실험 기록](experience-trust-followup.md#r8488-선택적-추가-확인이-양쪽-모델의-독립-시험에서도-효과를-냈다)에서 입력과 검증 범위를 확인한다.

## R8489 정정과 복구, 추가 확인으로 고친 오답과 잃은 정답을 검산했다

[실험 기록](experience-trust-followup.md#r8489-정정과-복구-추가-확인으로-고친-오답과-잃은-정답을-검산했다)에서 입력과 검증 범위를 확인한다.

## R8490 정답을 뒤집어도 되는지 배운 뒤 새 질문 고정

[실험 기록](experience-trust-followup.md#r8490-정답을-뒤집어도-되는지-배운-뒤-새-질문-고정)에서 입력과 검증 범위를 확인한다.

## R8491 추가 응답 2,048건 고정

[실험 기록](experience-trust-followup.md#r8491-추가-응답-2048건-고정)에서 입력과 검증 범위를 확인한다.

## R8492 Qwen 모델의 기억 선택과 재판독

[실험 기록](experience-trust-followup.md#r8492-qwen-모델의-기억-선택과-재판독)에서 입력과 검증 범위를 확인한다.

## R8493 Gemma 모델의 기억 선택과 재판독

[실험 기록](experience-trust-followup.md#r8493-gemma-모델의-기억-선택과-재판독)에서 입력과 검증 범위를 확인한다.

## R8494 총 28가지 배송일 예측 고정

[실험 기록](experience-trust-followup.md#r8494-총-28가지-배송일-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8495 기존 정답 보호와 추가 조회의 효과 구분

[실험 기록](experience-trust-followup.md#r8495-기존-정답-보호와-추가-조회의-효과-구분)에서 입력과 검증 범위를 확인한다.

## R8496 기억과 선택 규칙을 독립적으로 재계산

[실험 기록](experience-trust-followup.md#r8496-기억과-선택-규칙을-독립적으로-재계산)에서 입력과 검증 범위를 확인한다.

## R8497 이전 판정기를 고정한 채 새 주문과 질문 배정

[실험 기록](experience-trust-followup.md#r8497-이전-판정기를-고정한-채-새-주문과-질문-배정)에서 입력과 검증 범위를 확인한다.

## R8498 과거값을 반환할 수 있는 단일 SQL 실행

[실험 기록](experience-trust-followup.md#r8498-과거값을-반환할-수-있는-단일-sql-실행)에서 입력과 검증 범위를 확인한다.

## R8499 Qwen에서 관측한 값의 일치 여부로 기억 선택

[실험 기록](experience-trust-followup.md#r8499-qwen에서-관측한-값의-일치-여부로-기억-선택)에서 입력과 검증 범위를 확인한다.

## R8500 Gemma에서 동일한 2,048개 추가 응답 판독

[실험 기록](experience-trust-followup.md#r8500-gemma에서-동일한-2048개-추가-응답-판독)에서 입력과 검증 범위를 확인한다.

## R8501 출처를 모르는 28개 예측 확정

[실험 기록](experience-trust-followup.md#r8501-출처를-모르는-28개-예측-확정)에서 입력과 검증 범위를 확인한다.

## R8502 과거값이 돌아오는 도구에서 중복 응답 거부 효과

[실험 기록](experience-trust-followup.md#r8502-과거값이-돌아오는-도구에서-중복-응답-거부-효과)에서 입력과 검증 범위를 확인한다.

## R8503 출처·거부 규칙·정정 후 코드 선택을 독립 검산

[실험 기록](experience-trust-followup.md#r8503-출처거부-규칙정정-후-코드-선택을-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8504 조회 계획과 기존 판정기 고정

[실험 기록](experience-trust-followup.md#r8504-조회-계획과-기존-판정기-고정)에서 입력과 검증 범위를 확인한다.

## R8505 신뢰도 추정과 과거 기록 오류 대조 고정

[실험 기록](experience-trust-followup.md#r8505-신뢰도-추정과-과거-기록-오류-대조-고정)에서 입력과 검증 범위를 확인한다.

## R8506 Qwen에서 현재 관측의 코드와 점수 혼합 비교

[실험 기록](experience-trust-followup.md#r8506-qwen에서-현재-관측의-코드와-점수-혼합-비교)에서 입력과 검증 범위를 확인한다.

## R8507 Gemma의 내부·외부 경로와 상태 초기화 대조

[실험 기록](experience-trust-followup.md#r8507-gemma의-내부외부-경로와-상태-초기화-대조)에서 입력과 검증 범위를 확인한다.

## R8508 36가지 판독 예측과 신뢰도 비교 고정

[실험 기록](experience-trust-followup.md#r8508-36가지-판독-예측과-신뢰도-비교-고정)에서 입력과 검증 범위를 확인한다.

## R8509 최신 응답 추정 개선이 배송일 이득으로 이어지는지 판정

[실험 기록](experience-trust-followup.md#r8509-최신-응답-추정-개선이-배송일-이득으로-이어지는지-판정)에서 입력과 검증 범위를 확인한다.

## R8510 숨겨진 출처와 기억 혼합 검산

[실험 기록](experience-trust-followup.md#r8510-숨겨진-출처와-기억-혼합-검산)에서 입력과 검증 범위를 확인한다.

## R8511 세 도구 선택 정책에 같은 질문과 이력 배정

[실험 기록](experience-trust-followup.md#r8511-세-도구-선택-정책에-같은-질문과-이력-배정)에서 입력과 검증 범위를 확인한다.

## R8512 각자 받은 응답으로 다음 도구 선택

[실험 기록](experience-trust-followup.md#r8512-각자-받은-응답으로-다음-도구-선택)에서 입력과 검증 범위를 확인한다.

## R8513 Qwen 3개 분기의 원본 기록과 복원 검사

[실험 기록](experience-trust-followup.md#r8513-qwen-3개-분기의-원본-기록과-복원-검사)에서 입력과 검증 범위를 확인한다.

## R8514 Gemma에서 같은 도구 선택과 기억 쓰기 평가

[실험 기록](experience-trust-followup.md#r8514-gemma에서-같은-도구-선택과-기억-쓰기-평가)에서 입력과 검증 범위를 확인한다.

## R8515 세 분기 전체 예측 동결

[실험 기록](experience-trust-followup.md#r8515-세-분기-전체-예측-동결)에서 입력과 검증 범위를 확인한다.

## R8516 이력 추정으로 최신 회신은 늘었지만 최종 이득은 제한적

[실험 기록](experience-trust-followup.md#r8516-이력-추정으로-최신-회신은-늘었지만-최종-이득은-제한적)에서 입력과 검증 범위를 확인한다.

## R8517 세 경로 공통 이력·오류 복원과 역할 전환 직후 검산

[실험 기록](experience-trust-followup.md#r8517-세-경로-공통-이력오류-복원과-역할-전환-직후-검산)에서 입력과 검증 범위를 확인한다.

## R8518 기존 약정의 적용 대상만 바꾼 한영 문장

[실험 기록](experience-trust-followup.md#r8518-기존-약정의-적용-대상만-바꾼-한영-문장)에서 입력과 검증 범위를 확인한다.

## R8519 두 번의 조회와 경쟁하는 두 배송일

[실험 기록](experience-trust-followup.md#r8519-두-번의-조회와-경쟁하는-두-배송일)에서 입력과 검증 범위를 확인한다.

## R8520 Qwen의 적용 조건 학습과 쓰기 위치 비교

[실험 기록](experience-trust-followup.md#r8520-qwen의-적용-조건-학습과-쓰기-위치-비교)에서 입력과 검증 범위를 확인한다.

## R8521 Gemma에서 같은 조건과 두 가지 기억 후보 비교

[실험 기록](experience-trust-followup.md#r8521-gemma에서-같은-조건과-두-가지-기억-후보-비교)에서 입력과 검증 범위를 확인한다.

## R8522 문장 적용 조건 판독 13종의 예측 고정

[실험 기록](experience-trust-followup.md#r8522-문장-적용-조건-판독-13종의-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8523 두 후보를 알아도 적용 지역을 바꾸지 못한 경우

[실험 기록](experience-trust-followup.md#r8523-두-후보를-알아도-적용-지역을-바꾸지-못한-경우)에서 입력과 검증 범위를 확인한다.

## R8524 독립 검산과 오기록 정정

[실험 기록](experience-trust-followup.md#r8524-독립-검산과-오기록-정정)에서 입력과 검증 범위를 확인한다.

## R8525 새 지역과 문장에서 역할 교환 입력 고정

[실험 기록](experience-trust-followup.md#r8525-새-지역과-문장에서-역할-교환-입력-고정)에서 입력과 검증 범위를 확인한다.

## R8526 역할 표시 세 경로에 공통인 조회 기록

[실험 기록](experience-trust-followup.md#r8526-역할-표시-세-경로에-공통인-조회-기록)에서 입력과 검증 범위를 확인한다.

## R8527 원문과 역할을 표시한 문장 및 그 차이로 Qwen 학습

[실험 기록](experience-trust-followup.md#r8527-원문과-역할을-표시한-문장-및-그-차이로-qwen-학습)에서 입력과 검증 범위를 확인한다.

## R8528 Gemma의 세 가지 적용 조건 판독

[실험 기록](experience-trust-followup.md#r8528-gemma의-세-가지-적용-조건-판독)에서 입력과 검증 범위를 확인한다.

## R8529 세 입력과 13개 판독 방식의 예측 고정

[실험 기록](experience-trust-followup.md#r8529-세-입력과-13개-판독-방식의-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8530 역할을 바꿔 비교할 때의 적용 대상 판단

[실험 기록](experience-trust-followup.md#r8530-역할을-바꿔-비교할-때의-적용-대상-판단)에서 입력과 검증 범위를 확인한다.

## R8531 역할 교환의 방향 오류와 같은 게이트 대입의 상한

[실험 기록](experience-trust-followup.md#r8531-역할-교환의-방향-오류와-같은-게이트-대입의-상한)에서 입력과 검증 범위를 확인한다.

## R8532 두 기억을 따로 쓰는 실험의 새 문장 고정

[실험 기록](experience-trust-followup.md#r8532-두-기억을-따로-쓰는-실험의-새-문장-고정)에서 입력과 검증 범위를 확인한다.

## R8533 단일 게이트와 두 벡터에 같은 상품 응답 제공

[실험 기록](experience-trust-followup.md#r8533-단일-게이트와-두-벡터에-같은-상품-응답-제공)에서 입력과 검증 범위를 확인한다.

## R8534 Qwen의 두 기억 벡터와 같은 표본의 단일 게이트 학습

[실험 기록](experience-trust-followup.md#r8534-qwen의-두-기억-벡터와-같은-표본의-단일-게이트-학습)에서 입력과 검증 범위를 확인한다.

## R8535 Gemma의 벡터 쓰기와 동시 실행 검증

[실험 기록](experience-trust-followup.md#r8535-gemma의-벡터-쓰기와-동시-실행-검증)에서 입력과 검증 범위를 확인한다.

## R8536 두 벡터와 단일 게이트의 19개 예측 동결

[실험 기록](experience-trust-followup.md#r8536-두-벡터와-단일-게이트의-19개-예측-동결)에서 입력과 검증 범위를 확인한다.

## R8537 두 벡터의 동시 쓰기와 각각 쓴 점수의 합 비교

[실험 기록](experience-trust-followup.md#r8537-두-벡터의-동시-쓰기와-각각-쓴-점수의-합-비교)에서 입력과 검증 범위를 확인한다.

## R8538 벡터 적용의 수치 검산과 후보 선택 오류

[실험 기록](experience-trust-followup.md#r8538-벡터-적용의-수치-검산과-후보-선택-오류)에서 입력과 검증 범위를 확인한다.

## R8539 키와 값으로 읽기 위한 네 번째 시험 문장군

[실험 기록](experience-trust-followup.md#r8539-키와-값으로-읽기-위한-네-번째-시험-문장군)에서 입력과 검증 범위를 확인한다.

## R8540 어텐션과 직접 계산에 제공할 관측 고정

[실험 기록](experience-trust-followup.md#r8540-어텐션과-직접-계산에-제공할-관측-고정)에서 입력과 검증 범위를 확인한다.

## R8541 Qwen에서 원문에 기억 키와 값을 직접 추가

[실험 기록](experience-trust-followup.md#r8541-qwen에서-원문에-기억-키와-값을-직접-추가)에서 입력과 검증 범위를 확인한다.

## R8542 Gemma 공유 캐시를 유지한 두 기억 판독

[실험 기록](experience-trust-followup.md#r8542-gemma-공유-캐시를-유지한-두-기억-판독)에서 입력과 검증 범위를 확인한다.

## R8543 내부 어텐션과 직접 판독 23가지 예측 고정

[실험 기록](experience-trust-followup.md#r8543-내부-어텐션과-직접-판독-23가지-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8544 어텐션 키와 직접 계산의 비교

[실험 기록](experience-trust-followup.md#r8544-어텐션-키와-직접-계산의-비교)에서 입력과 검증 범위를 확인한다.

## R8545 두 기억의 최소 비중과 복원 검산

[실험 기록](experience-trust-followup.md#r8545-두-기억의-최소-비중과-복원-검산)에서 입력과 검증 범위를 확인한다.

## R8546 처리 시간 비교용 요청과 순서 고정

[실험 기록](experience-trust-followup.md#r8546-처리-시간-비교용-요청과-순서-고정)에서 입력과 검증 범위를 확인한다.

## R8547 측정 대상 가중치와 계산 경계 고정

[실험 기록](experience-trust-followup.md#r8547-측정-대상-가중치와-계산-경계-고정)에서 입력과 검증 범위를 확인한다.

## R8548 Qwen 요청당 지연과 할당량 원본

[실험 기록](experience-trust-followup.md#r8548-qwen-요청당-지연과-할당량-원본)에서 입력과 검증 범위를 확인한다.

## R8549 Gemma의 동일 조건 순차 실행

[실험 기록](experience-trust-followup.md#r8549-gemma의-동일-조건-순차-실행)에서 입력과 검증 범위를 확인한다.

## R8550 측정한 답과 이전 예측의 대조

[실험 기록](experience-trust-followup.md#r8550-측정한-답과-이전-예측의-대조)에서 입력과 검증 범위를 확인한다.

## R8551 처음부터 처리할 때와 기억을 다시 읽을 때의 차이

[실험 기록](experience-trust-followup.md#r8551-처음부터-처리할-때와-기억을-다시-읽을-때의-차이)에서 입력과 검증 범위를 확인한다.

## R8552 단건과 묶음의 정답 및 처리량 검산

[실험 기록](experience-trust-followup.md#r8552-단건과-묶음의-정답-및-처리량-검산)에서 입력과 검증 범위를 확인한다.

## R8553 새 한영 정책과 반복 요청 고정

[실험 기록](experience-trust-followup.md#r8553-새-한영-정책과-반복-요청-고정)에서 입력과 검증 범위를 확인한다.

## R8554 두 관측의 교체와 정정을 포함한 시험 원본

[실험 기록](experience-trust-followup.md#r8554-두-관측의-교체와-정정을-포함한-시험-원본)에서 입력과 검증 범위를 확인한다.

## R8555 Qwen의 한 정책 아래 열다섯 번의 조회

[실험 기록](experience-trust-followup.md#r8555-qwen의-한-정책-아래-열다섯-번의-조회)에서 입력과 검증 범위를 확인한다.

## R8556 Gemma의 직접 선택과 내부 표

[실험 기록](experience-trust-followup.md#r8556-gemma의-직접-선택과-내부-표)에서 입력과 검증 범위를 확인한다.

## R8557 재사용 결과와 실시간 결정의 일치 검사

[실험 기록](experience-trust-followup.md#r8557-재사용-결과와-실시간-결정의-일치-검사)에서 입력과 검증 범위를 확인한다.

## R8558 같은 정책으로 15회 처리할 때의 비용과 정답률

[실험 기록](experience-trust-followup.md#r8558-같은-정책으로-15회-처리할-때의-비용과-정답률)에서 입력과 검증 범위를 확인한다.

## R8559 날짜 조합 전체의 선택과 근거 복원 확인

[실험 기록](experience-trust-followup.md#r8559-날짜-조합-전체의-선택과-근거-복원-확인)에서 입력과 검증 범위를 확인한다.

## R8560 날짜 변화에 반응하는 문장만 수정하는 대조군

[실험 기록](experience-trust-followup.md#r8560-날짜-변화에-반응하는-문장만-수정하는-대조군)에서 입력과 검증 범위를 확인한다.

## R8561 고정된 출처 오판이 차지하는 비중

[실험 기록](experience-trust-followup.md#r8561-고정된-출처-오판이-차지하는-비중)에서 입력과 검증 범위를 확인한다.

## R8562 가능한 56개 서로 다른 날짜 쌍에서 상한 재검증

[실험 기록](experience-trust-followup.md#r8562-가능한-56개-서로-다른-날짜-쌍에서-상한-재검증)에서 입력과 검증 범위를 확인한다.

## R8563 후보 날짜 없이 출처를 묻는 두 입력 고정

[실험 기록](experience-trust-followup.md#r8563-후보-날짜-없이-출처를-묻는-두-입력-고정)에서 입력과 검증 범위를 확인한다.

## R8564 출처 학습과 별도 날짜 쓰기 고정

[실험 기록](experience-trust-followup.md#r8564-출처-학습과-별도-날짜-쓰기-고정)에서 입력과 검증 범위를 확인한다.

## R8565 Qwen의 내부 출처 판별과 기억 쓰기

[실험 기록](experience-trust-followup.md#r8565-qwen의-내부-출처-판별과-기억-쓰기)에서 입력과 검증 범위를 확인한다.

## R8566 Gemma의 동일 훈련과 실제 모델 대조

[실험 기록](experience-trust-followup.md#r8566-gemma의-동일-훈련과-실제-모델-대조)에서 입력과 검증 범위를 확인한다.

## R8567 18가지 경로의 예측 고정

[실험 기록](experience-trust-followup.md#r8567-18가지-경로의-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8568 출처를 먼저 고를 때의 정확도와 비용

[실험 기록](experience-trust-followup.md#r8568-출처를-먼저-고를-때의-정확도와-비용)에서 입력과 검증 범위를 확인한다.

## R8569 세 번의 실제 내부 개입과 반대 정책의 독립 검산

[실험 기록](experience-trust-followup.md#r8569-세-번의-실제-내부-개입과-반대-정책의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8570 문장별로 방향이 바뀌는 출처 판별 시험

[실험 기록](experience-trust-followup.md#r8570-문장별로-방향이-바뀌는-출처-판별-시험)에서 입력과 검증 범위를 확인한다.

## R8571 이전 가중치와 추가 진단 응답을 고정

[실험 기록](experience-trust-followup.md#r8571-이전-가중치와-추가-진단-응답을-고정)에서 입력과 검증 범위를 확인한다.

## R8572 Qwen에서 반대 부호를 갖는 내부 수정

[실험 기록](experience-trust-followup.md#r8572-qwen에서-반대-부호를-갖는-내부-수정)에서 입력과 검증 범위를 확인한다.

## R8573 Gemma의 같은 크기 직접 대조와 내부 개입

[실험 기록](experience-trust-followup.md#r8573-gemma의-같은-크기-직접-대조와-내부-개입)에서 입력과 검증 범위를 확인한다.

## R8574 네 가지 새 대조를 포함한 22개 경로 고정

[실험 기록](experience-trust-followup.md#r8574-네-가지-새-대조를-포함한-22개-경로-고정)에서 입력과 검증 범위를 확인한다.

## R8575 문장에 따라 바꾼 출처와 한 숫자의 부호 비교

[실험 기록](experience-trust-followup.md#r8575-문장에-따라-바꾼-출처와-한-숫자의-부호-비교)에서 입력과 검증 범위를 확인한다.

## R8576 출처 개입과 시간 측정의 재검산

[실험 기록](experience-trust-followup.md#r8576-출처-개입과-시간-측정의-재검산)에서 입력과 검증 범위를 확인한다.

## R8577 원문부터 CPU 반환까지 같은 요청 배정

[실험 기록](experience-trust-followup.md#r8577-원문부터-cpu-반환까지-같은-요청-배정)에서 입력과 검증 범위를 확인한다.

## R8578 시간 측정용 가중치 동결

[실험 기록](experience-trust-followup.md#r8578-시간-측정용-가중치-동결)에서 입력과 검증 범위를 확인한다.

## R8579 Qwen의 전체 요청과 캐시 시간 측정

[실험 기록](experience-trust-followup.md#r8579-qwen의-전체-요청과-캐시-시간-측정)에서 입력과 검증 범위를 확인한다.

## R8580 Gemma의 최종 출력 분류와 내부 쓰기 비용

[실험 기록](experience-trust-followup.md#r8580-gemma의-최종-출력-분류와-내부-쓰기-비용)에서 입력과 검증 범위를 확인한다.

## R8581 측정한 답과 기존 예측의 경로별 대응 확인

[실험 기록](experience-trust-followup.md#r8581-측정한-답과-기존-예측의-경로별-대응-확인)에서 입력과 검증 범위를 확인한다.

## R8582 출처 판단과 날짜 쓰기의 처리량 비교

[실험 기록](experience-trust-followup.md#r8582-출처-판단과-날짜-쓰기의-처리량-비교)에서 입력과 검증 범위를 확인한다.

## R8583 전체 요청과 캐시의 예측 및 자원 검산

[실험 기록](experience-trust-followup.md#r8583-전체-요청과-캐시의-예측-및-자원-검산)에서 입력과 검증 범위를 확인한다.

## R8584 새 약정 공지와 고정된 재독 순서

[실험 기록](experience-trust-followup.md#r8584-새-약정-공지와-고정된-재독-순서)에서 입력과 검증 범위를 확인한다.

## R8585 이전 두 입력 가중치와 새 공급사 기록

[실험 기록](experience-trust-followup.md#r8585-이전-두-입력-가중치와-새-공급사-기록)에서 입력과 검증 범위를 확인한다.

## R8586 Qwen의 첫 읽기 학습과 재독 예산 확인

[실험 기록](experience-trust-followup.md#r8586-qwen의-첫-읽기-학습과-재독-예산-확인)에서 입력과 검증 범위를 확인한다.

## R8587 Gemma에서 같은 조건으로 선택과 전수 재독 비교

[실험 기록](experience-trust-followup.md#r8587-gemma에서-같은-조건으로-선택과-전수-재독-비교)에서 입력과 검증 범위를 확인한다.

## R8588 추가 문장을 읽을 위치와 22개 경로 예측 고정

[실험 기록](experience-trust-followup.md#r8588-추가-문장을-읽을-위치와-22개-경로-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8589 확신이 낮은 순으로 고른 재독이 균등 선택보다 낮았다

[실험 기록](experience-trust-followup.md#r8589-확신이-낮은-순으로-고른-재독이-균등-선택보다-낮았다)에서 입력과 검증 범위를 확인한다.

## R8590 첫 판단과 두 입력의 점수 및 실제 모델 재검산

[실험 기록](experience-trust-followup.md#r8590-첫-판단과-두-입력의-점수-및-실제-모델-재검산)에서 입력과 검증 범위를 확인한다.

## R8591 각 묶음의 가능한 재독 부분집합 256개 전수 계산

[실험 기록](experience-trust-followup.md#r8591-각-묶음의-가능한-재독-부분집합-256개-전수-계산)에서 입력과 검증 범위를 확인한다.

## R8592 추가로 맞히는 수를 정렬해 상한 재검산

[실험 기록](experience-trust-followup.md#r8592-추가로-맞히는-수를-정렬해-상한-재검산)에서 입력과 검증 범위를 확인한다.

## R8593 두 역할 묶음 실험을 위한 원문 동결

[실험 기록](experience-trust-followup.md#r8593-두-역할-묶음-실험을-위한-원문-동결)에서 입력과 검증 범위를 확인한다.

## R8594 출력 선형과 내부 전수 재독 가중치 추출

[실험 기록](experience-trust-followup.md#r8594-출력-선형과-내부-전수-재독-가중치-추출)에서 입력과 검증 범위를 확인한다.

## R8595 Qwen의 모델 실행 묶음만 변경

[실험 기록](experience-trust-followup.md#r8595-qwen의-모델-실행-묶음만-변경)에서 입력과 검증 범위를 확인한다.

## R8596 Gemma의 동시 제출과 분할 제출

[실험 기록](experience-trust-followup.md#r8596-gemma의-동시-제출과-분할-제출)에서 입력과 검증 범위를 확인한다.

## R8597 기존 두 입력 예측과 실시간 응답 대조

[실험 기록](experience-trust-followup.md#r8597-기존-두-입력-예측과-실시간-응답-대조)에서 입력과 검증 범위를 확인한다.

## R8598 재독을 나누면 실행 횟수가 두 배가 된다

[실험 기록](experience-trust-followup.md#r8598-재독을-나누면-실행-횟수가-두-배가-된다)에서 입력과 검증 범위를 확인한다.

## R8599 토큰 길이와 직접 계산 9종 검산

[실험 기록](experience-trust-followup.md#r8599-토큰-길이와-직접-계산-9종-검산)에서 입력과 검증 범위를 확인한다.

## R8600 새 적용 조건과 질문 256개 분리

[실험 기록](experience-trust-followup.md#r8600-새-적용-조건과-질문-256개-분리)에서 입력과 검증 범위를 확인한다.

## R8601 128개 과거 판단에서 검증의 가치 학습

[실험 기록](experience-trust-followup.md#r8601-128개-과거-판단에서-검증의-가치-학습)에서 입력과 검증 범위를 확인한다.

## R8602 Qwen에서 재확인할 문장 선택과 시간 측정

[실험 기록](experience-trust-followup.md#r8602-qwen에서-재확인할-문장-선택과-시간-측정)에서 입력과 검증 범위를 확인한다.

## R8603 Gemma에서 같은 재독 정책과 직접 계산 실행

[실험 기록](experience-trust-followup.md#r8603-gemma에서-같은-재독-정책과-직접-계산-실행)에서 입력과 검증 범위를 확인한다.

## R8604 첫 판단에서 고른 위치와 26개 방법의 예측 동결

[실험 기록](experience-trust-followup.md#r8604-첫-판단에서-고른-위치와-26개-방법의-예측-동결)에서 입력과 검증 범위를 확인한다.

## R8605 재독의 순이득 학습과 실제 처리 시간

[실험 기록](experience-trust-followup.md#r8605-재독의-순이득-학습과-실제-처리-시간)에서 입력과 검증 범위를 확인한다.

## R8606 대기열과 이득 예측의 독립 검산

[실험 기록](experience-trust-followup.md#r8606-대기열과-이득-예측의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8607 같은 문장으로 GPU 에너지 비교 준비

[실험 기록](experience-trust-followup.md#r8607-같은-문장으로-gpu-에너지-비교-준비)에서 입력과 검증 범위를 확인한다.

## R8608 한 번 읽기와 선택 및 전수 방식의 첫 초기값 고정

[실험 기록](experience-trust-followup.md#r8608-한-번-읽기와-선택-및-전수-방식의-첫-초기값-고정)에서 입력과 검증 범위를 확인한다.

## R8609 Qwen의 GPU 에너지와 걸린 시간

[실험 기록](experience-trust-followup.md#r8609-qwen의-gpu-에너지와-걸린-시간)에서 입력과 검증 범위를 확인한다.

## R8610 Gemma의 선택 재독과 한 번 읽기 비용

[실험 기록](experience-trust-followup.md#r8610-gemma의-선택-재독과-한-번-읽기-비용)에서 입력과 검증 범위를 확인한다.

## R8611 계측할 때의 날짜와 재확인 위치 대조

[실험 기록](experience-trust-followup.md#r8611-계측할-때의-날짜와-재확인-위치-대조)에서 입력과 검증 범위를 확인한다.

## R8612 시간과 정답당 GPU 에너지 동시 비교

[실험 기록](experience-trust-followup.md#r8612-시간과-정답당-gpu-에너지-동시-비교)에서 입력과 검증 범위를 확인한다.

## R8613 측정 구간과 채택 판단 재구성

[실험 기록](experience-trust-followup.md#r8613-측정-구간과-채택-판단-재구성)에서 입력과 검증 범위를 확인한다.

## R8614 재확인을 생략할 새 통지와 질문

[실험 기록](experience-trust-followup.md#r8614-재확인을-생략할-새-통지와-질문)에서 입력과 검증 범위를 확인한다.

## R8615 새 주문 장부와 기존 이득 예측 가중치 고정

[실험 기록](experience-trust-followup.md#r8615-새-주문-장부와-기존-이득-예측-가중치-고정)에서 입력과 검증 범위를 확인한다.

## R8616 Qwen에서 0~2건 재확인과 고정 두 건 동시 측정

[실험 기록](experience-trust-followup.md#r8616-qwen에서-02건-재확인과-고정-두-건-동시-측정)에서 입력과 검증 범위를 확인한다.

## R8617 Gemma의 선택적 재확인과 정정 검증

[실험 기록](experience-trust-followup.md#r8617-gemma의-선택적-재확인과-정정-검증)에서 입력과 검증 범위를 확인한다.

## R8618 가변 예산의 선택과 26개 경로 응답 동결

[실험 기록](experience-trust-followup.md#r8618-가변-예산의-선택과-26개-경로-응답-동결)에서 입력과 검증 범위를 확인한다.

## R8619 재확인을 건너뛴 결과와 실측 비용

[실험 기록](experience-trust-followup.md#r8619-재확인을-건너뛴-결과와-실측-비용)에서 입력과 검증 범위를 확인한다.

## R8620 생략한 재확인의 반사실 결과와 복원 검증

[실험 기록](experience-trust-followup.md#r8620-생략한-재확인의-반사실-결과와-복원-검증)에서 입력과 검증 범위를 확인한다.

## R8621 두 시험과 두 백본에서 가능한 모든 공통 임계값

[실험 기록](experience-trust-followup.md#r8621-두-시험과-두-백본에서-가능한-모든-공통-임계값)에서 입력과 검증 범위를 확인한다.

## R8622 임계값 경계를 넘을 때 변경된 문장과 반전 짝만 갱신

[실험 기록](experience-trust-followup.md#r8622-임계값-경계를-넘을-때-변경된-문장과-반전-짝만-갱신)에서 입력과 검증 범위를 확인한다.

## R8623 한 번 읽은 판단을 시험할 새 정책 문장

[실험 기록](experience-trust-followup.md#r8623-한-번-읽은-판단을-시험할-새-정책-문장)에서 입력과 검증 범위를 확인한다.

## R8624 두 번 읽은 교사 점수를 포함한 릿지 계수 동결

[실험 기록](experience-trust-followup.md#r8624-두-번-읽은-교사-점수를-포함한-릿지-계수-동결)에서 입력과 검증 범위를 확인한다.

## R8625 Qwen의 단일 입력과 반대 방향 개입

[실험 기록](experience-trust-followup.md#r8625-qwen의-단일-입력과-반대-방향-개입)에서 입력과 검증 범위를 확인한다.

## R8626 Gemma의 같은 출처 학습과 정정 시험

[실험 기록](experience-trust-followup.md#r8626-gemma의-같은-출처-학습과-정정-시험)에서 입력과 검증 범위를 확인한다.

## R8627 새 정책의 출처와 날짜 예측 동결

[실험 기록](experience-trust-followup.md#r8627-새-정책의-출처와-날짜-예측-동결)에서 입력과 검증 범위를 확인한다.

## R8628 한 번 읽은 판단과 교사 신호의 기여 분리

[실험 기록](experience-trust-followup.md#r8628-한-번-읽은-판단과-교사-신호의-기여-분리)에서 입력과 검증 범위를 확인한다.

## R8629 실제 개입과 계수의 독립 검산

[실험 기록](experience-trust-followup.md#r8629-실제-개입과-계수의-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8630 같은 판단에서 재확인 순서만 바꾼 대조

[실험 기록](experience-trust-followup.md#r8630-같은-판단에서-재확인-순서만-바꾼-대조)에서 입력과 검증 범위를 확인한다.

## R8631 내부 점수로 다시 읽을 대상을 고른 결과

[실험 기록](experience-trust-followup.md#r8631-내부-점수로-다시-읽을-대상을-고른-결과)에서 입력과 검증 범위를 확인한다.

## R8632 재확인 순위와 바뀔 수 있는 정답 수 검산

[실험 기록](experience-trust-followup.md#r8632-재확인-순위와-바뀔-수-있는-정답-수-검산)에서 입력과 검증 범위를 확인한다.

## R8633 반대 방향까지 반복되는 새 배송 정책

[실험 기록](experience-trust-followup.md#r8633-반대-방향까지-반복되는-새-배송-정책)에서 입력과 검증 범위를 확인한다.

## R8634 이전 두 입력 판단과 주문별 날짜의 분리

[실험 기록](experience-trust-followup.md#r8634-이전-두-입력-판단과-주문별-날짜의-분리)에서 입력과 검증 범위를 확인한다.

## R8635 Qwen에서 역할별 재사용 비용 측정

[실험 기록](experience-trust-followup.md#r8635-qwen에서-역할별-재사용-비용-측정)에서 입력과 검증 범위를 확인한다.

## R8636 Gemma에서 같은 순서로 재사용 비용 측정

[실험 기록](experience-trust-followup.md#r8636-gemma에서-같은-순서로-재사용-비용-측정)에서 입력과 검증 범위를 확인한다.

## R8637 내부 방향 교환과 동일 예산 직접 계산의 비교

[실험 기록](experience-trust-followup.md#r8637-내부-방향-교환과-동일-예산-직접-계산의-비교)에서 입력과 검증 범위를 확인한다.

## R8638 역할 반전·개입·정정 검산

[실험 기록](experience-trust-followup.md#r8638-역할-반전개입정정-검산)에서 입력과 검증 범위를 확인한다.

## R8639 캐시 용량과 도착 순서에 따른 재계산

[실험 기록](experience-trust-followup.md#r8639-캐시-용량과-도착-순서에-따른-재계산)에서 입력과 검증 범위를 확인한다.

## R8640 키 재사용 거리와 작은 순열 전수 검산

[실험 기록](experience-trust-followup.md#r8640-키-재사용-거리와-작은-순열-전수-검산)에서 입력과 검증 범위를 확인한다.

## R8641 두 지역 규칙이 독립적인 공지

[실험 기록](experience-trust-followup.md#r8641-두-지역-규칙이-독립적인-공지)에서 입력과 검증 범위를 확인한다.

## R8642 조건 분해를 위한 방향과 별도 주문

[실험 기록](experience-trust-followup.md#r8642-조건-분해를-위한-방향과-별도-주문)에서 입력과 검증 범위를 확인한다.

## R8643 Qwen에서 독립 정책을 따른 내부 선택

[실험 기록](experience-trust-followup.md#r8643-qwen에서-독립-정책을-따른-내부-선택)에서 입력과 검증 범위를 확인한다.

## R8644 Gemma에서 동일한 독립 정책 대조

[실험 기록](experience-trust-followup.md#r8644-gemma에서-동일한-독립-정책-대조)에서 입력과 검증 범위를 확인한다.

## R8645 독립 정책의 예측 고정

[실험 기록](experience-trust-followup.md#r8645-독립-정책의-예측-고정)에서 입력과 검증 범위를 확인한다.

## R8648 진단 응답을 보기 전 선택 고정

[실험 기록](experience-trust-followup.md#r8648-진단-응답을-보기-전-선택-고정)에서 입력과 검증 범위를 확인한다.

## R8646 공통 규칙에서 회복하고 반대 조건에서 잃은 성능

[실험 기록](experience-trust-followup.md#r8646-공통-규칙에서-회복하고-반대-조건에서-잃은-성능)에서 입력과 검증 범위를 확인한다.

## R8647 공통·차이 성분과 실제 개입 수치 검산

[실험 기록](experience-trust-followup.md#r8647-공통차이-성분과-실제-개입-수치-검산)에서 입력과 검증 범위를 확인한다.

## R8649 두 건의 진단 주문에 따른 효과

[실험 기록](experience-trust-followup.md#r8649-두-건의-진단-주문에-따른-효과)에서 입력과 검증 범위를 확인한다.

## R8650 구매한 관측과 가능한 검사 조합 전수 검산

[실험 기록](experience-trust-followup.md#r8650-구매한-관측과-가능한-검사-조합-전수-검산)에서 입력과 검증 범위를 확인한다.

## R8651 문구와 내부 판단의 합의 여부로 교체 결정 고정

[실험 기록](experience-trust-followup.md#r8651-문구와-내부-판단의-합의-여부로-교체-결정-고정)에서 입력과 검증 범위를 확인한다.

## R8652 잘못된 진단 응답이 미치는 영향

[실험 기록](experience-trust-followup.md#r8652-잘못된-진단-응답이-미치는-영향)에서 입력과 검증 범위를 확인한다.

## R8653 손익분기와 두 지역 공동 성공률 검산

[실험 기록](experience-trust-followup.md#r8653-손익분기와-두-지역-공동-성공률-검산)에서 입력과 검증 범위를 확인한다.

## R8654 GB10 CPU에서 같은 SQL 조회와 문구 분류 계측

[실험 기록](experience-trust-followup.md#r8654-gb10-cpu에서-같은-sql-조회와-문구-분류-계측)에서 입력과 검증 범위를 확인한다.

## R8655 동일한 256건의 정답과 시간 비교

[실험 기록](experience-trust-followup.md#r8655-동일한-256건의-정답과-시간-비교)에서 입력과 검증 범위를 확인한다.

## R8656 검사 순서와 두 구현의 동일성 독립 검산

[실험 기록](experience-trust-followup.md#r8656-검사-순서와-두-구현의-동일성-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8657 운송사와 출고 창고에 따른 약정 유지 조건

[실험 기록](experience-trust-followup.md#r8657-운송사와-출고-창고에-따른-약정-유지-조건)에서 입력과 검증 범위를 확인한다.

## R8658 과거와 현재의 진단 관계 및 실제 개입

[실험 기록](experience-trust-followup.md#r8658-과거와-현재의-진단-관계-및-실제-개입)에서 입력과 검증 범위를 확인한다.

## R8659 Qwen 내부 두 방향과 동일 크기 직접 읽기

[실험 기록](experience-trust-followup.md#r8659-qwen-내부-두-방향과-동일-크기-직접-읽기)에서 입력과 검증 범위를 확인한다.

## R8660 Gemma 내부 두 방향과 동일 크기 직접 읽기

[실험 기록](experience-trust-followup.md#r8660-gemma-내부-두-방향과-동일-크기-직접-읽기)에서 입력과 검증 범위를 확인한다.

## R8661 채점 전 상태별 판정과 복원 고정

[실험 기록](experience-trust-followup.md#r8661-채점-전-상태별-판정과-복원-고정)에서 입력과 검증 범위를 확인한다.

## R8662 현재 관계를 알려 주어도 불충분한 날짜 판정

[실험 기록](experience-trust-followup.md#r8662-현재-관계를-알려-주어도-불충분한-날짜-판정)에서 입력과 검증 범위를 확인한다.

## R8663 두 부호의 홀함수와 복원 및 실측 검산

[실험 기록](experience-trust-followup.md#r8663-두-부호의-홀함수와-복원-및-실측-검산)에서 입력과 검증 범위를 확인한다.

## R8664 변경 이력과 두 관측을 이용한 검사 위치 고정

[실험 기록](experience-trust-followup.md#r8664-변경-이력과-두-관측을-이용한-검사-위치-고정)에서 입력과 검증 범위를 확인한다.

## R8665 환경이 바뀔 때 검사 비용과 효과

[실험 기록](experience-trust-followup.md#r8665-환경이-바뀔-때-검사-비용과-효과)에서 입력과 검증 범위를 확인한다.

## R8666 검사 위치와 잘못된 응답 및 정답 변화 검산

[실험 기록](experience-trust-followup.md#r8666-검사-위치와-잘못된-응답-및-정답-변화-검산)에서 입력과 검증 범위를 확인한다.

## R8667 독립 출고 지시문에서 과거 주문 근거를 평가

[실험 기록](experience-trust-followup.md#r8667-독립-출고-지시문에서-과거-주문-근거를-평가)에서 입력과 검증 범위를 확인한다.

## R8668 새로운 현재 진단과 이전 주문 실적 한 건씩 고정

[실험 기록](experience-trust-followup.md#r8668-새로운-현재-진단과-이전-주문-실적-한-건씩-고정)에서 입력과 검증 범위를 확인한다.

## R8669 Qwen의 과거 기록 반영과 원래 선택기 재실행

[실험 기록](experience-trust-followup.md#r8669-qwen의-과거-기록-반영과-원래-선택기-재실행)에서 입력과 검증 범위를 확인한다.

## R8670 Gemma의 과거 기록 반영과 원래 선택기 재실행

[실험 기록](experience-trust-followup.md#r8670-gemma의-과거-기록-반영과-원래-선택기-재실행)에서 입력과 검증 범위를 확인한다.

## R8671 조건별 날짜와 사전식 판독 고정

[실험 기록](experience-trust-followup.md#r8671-조건별-날짜와-사전식-판독-고정)에서 입력과 검증 범위를 확인한다.

## R8672 한 건의 개별 경험을 이용한 선택과 대조

[실험 기록](experience-trust-followup.md#r8672-한-건의-개별-경험을-이용한-선택과-대조)에서 입력과 검증 범위를 확인한다.

## R8673 기록 손상과 정정 복원 및 사전식 정답 검산

[실험 기록](experience-trust-followup.md#r8673-기록-손상과-정정-복원-및-사전식-정답-검산)에서 입력과 검증 범위를 확인한다.

## R8674 재확인이 필요한 과거 주문 위치 고정

[실험 기록](experience-trust-followup.md#r8674-재확인이-필요한-과거-주문-위치-고정)에서 입력과 검증 범위를 확인한다.

## R8675 공지 없는 75% 대조와 새 주문의 선택적 재확인

[실험 기록](experience-trust-followup.md#r8675-공지-없는-75-대조와-새-주문의-선택적-재확인)에서 입력과 검증 범위를 확인한다.

## R8676 과거 주문과 재확인 결과 및 조건별 판정 독립 검산

[실험 기록](experience-trust-followup.md#r8676-과거-주문과-재확인-결과-및-조건별-판정-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8677 두 시점 늦게 도착한 확인으로 검사 위치 고정

[실험 기록](experience-trust-followup.md#r8677-두-시점-늦게-도착한-확인으로-검사-위치-고정)에서 입력과 검증 범위를 확인한다.

## R8678 조회 응답과 13개 방식의 다음 날짜 선택 동결

[실험 기록](experience-trust-followup.md#r8678-조회-응답과-13개-방식의-다음-날짜-선택-동결)에서 입력과 검증 범위를 확인한다.

## R8679 반전 도중의 개선과 복귀 기간 손실

[실험 기록](experience-trust-followup.md#r8679-반전-도중의-개선과-복귀-기간-손실)에서 입력과 검증 범위를 확인한다.

## R8681 두 명사 공존 및 교환 짝 동결

[실험 기록](experience-trust-followup.md#r8681-두-명사-공존-및-교환-짝-동결)에서 입력과 검증 범위를 확인한다.

## R8682 계정별 개입 결과와 과거 한 건 동결

[실험 기록](experience-trust-followup.md#r8682-계정별-개입-결과와-과거-한-건-동결)에서 입력과 검증 범위를 확인한다.

## R8680 계산 순서, 공개 범위 및 선택 검산 통과

[실험 기록](experience-trust-followup.md#r8680-계산-순서-공개-범위-및-선택-검산-통과)에서 입력과 검증 범위를 확인한다.

## R8683 Qwen의 대상 교환과 시간 원본

[실험 기록](experience-trust-followup.md#r8683-qwen의-대상-교환과-시간-원본)에서 입력과 검증 범위를 확인한다.

## R8684 Gemma의 대상 교환과 시간 원본

[실험 기록](experience-trust-followup.md#r8684-gemma의-대상-교환과-시간-원본)에서 입력과 검증 범위를 확인한다.

## R8685 시험 채점 전 17가지 선택 동결

[실험 기록](experience-trust-followup.md#r8685-시험-채점-전-17가지-선택-동결)에서 입력과 검증 범위를 확인한다.

## R8686 원문에서 두 대상의 역할을 교환한 결과

[실험 기록](experience-trust-followup.md#r8686-원문에서-두-대상의-역할을-교환한-결과)에서 입력과 검증 범위를 확인한다.

## R8687 두 백본의 기록, 정정과 네 경로 시간 대조 통과

[실험 기록](experience-trust-followup.md#r8687-두-백본의-기록-정정과-네-경로-시간-대조-통과)에서 입력과 검증 범위를 확인한다.

## R8688 원문과 처리 순서 고정

[실험 기록](experience-trust-followup.md#r8688-원문과-처리-순서-고정)에서 입력과 검증 범위를 확인한다.

## R8689 첫 초기값과 훈련 자료만으로 직접 대조 준비

[실험 기록](experience-trust-followup.md#r8689-첫-초기값과-훈련-자료만으로-직접-대조-준비)에서 입력과 검증 범위를 확인한다.

## R8690 Qwen 전체 처리 측정

[실험 기록](experience-trust-followup.md#r8690-qwen-전체-처리-측정)에서 입력과 검증 범위를 확인한다.

## R8691 Gemma 전체 처리 측정

[실험 기록](experience-trust-followup.md#r8691-gemma-전체-처리-측정)에서 입력과 검증 범위를 확인한다.

## R8692 기존 선택과의 일치 확인

[실험 기록](experience-trust-followup.md#r8692-기존-선택과의-일치-확인)에서 입력과 검증 범위를 확인한다.

## R8693 원문부터 날짜 반환까지의 시간과 초당 정답

[실험 기록](experience-trust-followup.md#r8693-원문부터-날짜-반환까지의-시간과-초당-정답)에서 입력과 검증 범위를 확인한다.

## R8694 전 경로 SQL과 총 시간 비율 대조 통과

[실험 기록](experience-trust-followup.md#r8694-전-경로-sql과-총-시간-비율-대조-통과)에서 입력과 검증 범위를 확인한다.

## R8695 정책 128개를 여덟 번 다시 읽는 순서 확정

[실험 기록](experience-trust-followup.md#r8695-정책-128개를-여덟-번-다시-읽는-순서-확정)에서 입력과 검증 범위를 확인한다.

## R8696 영수증 정정과 재사용 비용 측정 코드 고정

[실험 기록](experience-trust-followup.md#r8696-영수증-정정과-재사용-비용-측정-코드-고정)에서 입력과 검증 범위를 확인한다.

## R8697 Qwen에서 재사용 경로 측정

[실험 기록](experience-trust-followup.md#r8697-qwen에서-재사용-경로-측정)에서 입력과 검증 범위를 확인한다.

## R8698 Gemma에서 재사용 경로 측정

[실험 기록](experience-trust-followup.md#r8698-gemma에서-재사용-경로-측정)에서 입력과 검증 범위를 확인한다.

## R8699 조회 예산과 고정된 판독 비교 동결

[실험 기록](experience-trust-followup.md#r8699-조회-예산과-고정된-판독-비교-동결)에서 입력과 검증 범위를 확인한다.

## R8700 같은 수의 슬롯을 보존했을 때의 비용

[실험 기록](experience-trust-followup.md#r8700-같은-수의-슬롯을-보존했을-때의-비용)에서 입력과 검증 범위를 확인한다.

## R8701 모든 응답과 복원 및 문구 폐기 조건 검산 통과

[실험 기록](experience-trust-followup.md#r8701-모든-응답과-복원-및-문구-폐기-조건-검산-통과)에서 입력과 검증 범위를 확인한다.

## R8702 서로 다른 두 업무의 조건을 포함한 새 시험 문구 확정

[실험 기록](experience-trust-followup.md#r8702-서로-다른-두-업무의-조건을-포함한-새-시험-문구-확정)에서 입력과 검증 범위를 확인한다.

## R8703 동일한 학습량으로 대조한 훈련과 고정된 이전 판독기

[실험 기록](experience-trust-followup.md#r8703-동일한-학습량으로-대조한-훈련과-고정된-이전-판독기)에서 입력과 검증 범위를 확인한다.

## R8704 Qwen의 충돌 학습 원본

[실험 기록](experience-trust-followup.md#r8704-qwen의-충돌-학습-원본)에서 입력과 검증 범위를 확인한다.

## R8705 Gemma의 충돌 학습 원본

[실험 기록](experience-trust-followup.md#r8705-gemma의-충돌-학습-원본)에서 입력과 검증 범위를 확인한다.

## R8706 기존 판독기를 포함한 18개 선택 동결

[실험 기록](experience-trust-followup.md#r8706-기존-판독기를-포함한-18개-선택-동결)에서 입력과 검증 범위를 확인한다.

## R8707 Gemma의 개선과 Qwen의 불확실한 변화

[실험 기록](experience-trust-followup.md#r8707-gemma의-개선과-qwen의-불확실한-변화)에서 입력과 검증 범위를 확인한다.

## R8708 재표집과 이전 가중치 및 실제 개입 대조

[실험 기록](experience-trust-followup.md#r8708-재표집과-이전-가중치-및-실제-개입-대조)에서 입력과 검증 범위를 확인한다.

## R8709 관계의 불일치 수로 재조회 위치 고정

[실험 기록](experience-trust-followup.md#r8709-관계의-불일치-수로-재조회-위치-고정)에서 입력과 검증 범위를 확인한다.

## R8710 계정별 조회 응답과 11개 선택 동결

[실험 기록](experience-trust-followup.md#r8710-계정별-조회-응답과-11개-선택-동결)에서 입력과 검증 범위를 확인한다.

## R8711 오류가 독립일 때만 드러난 모순

[실험 기록](experience-trust-followup.md#r8711-오류가-독립일-때만-드러난-모순)에서 입력과 검증 범위를 확인한다.

## R8712 기록 오류와 조회 우선순위 검산 통과

[실험 기록](experience-trust-followup.md#r8712-기록-오류와-조회-우선순위-검산-통과)에서 입력과 검증 범위를 확인한다.

## R8713 다른 계정의 모순 수에 따른 공동 정정 여부 동결

[실험 기록](experience-trust-followup.md#r8713-다른-계정의-모순-수에-따른-공동-정정-여부-동결)에서 입력과 검증 범위를 확인한다.

## R8714 원본은 유지하고 쌍의 방향만 임시 수정

[실험 기록](experience-trust-followup.md#r8714-원본은-유지하고-쌍의-방향만-임시-수정)에서 입력과 검증 범위를 확인한다.

## R8715 공동 정정의 효과와 조건

[실험 기록](experience-trust-followup.md#r8715-공동-정정의-효과와-조건)에서 입력과 검증 범위를 확인한다.

## R8716 다른 계정의 기록만 사용했는지 검산

[실험 기록](experience-trust-followup.md#r8716-다른-계정의-기록만-사용했는지-검산)에서 입력과 검증 범위를 확인한다.

## R8717 기존 시험에서 여섯 판독기의 정정 전후 재구성

[실험 기록](experience-trust-followup.md#r8717-기존-시험에서-여섯-판독기의-정정-전후-재구성)에서 입력과 검증 범위를 확인한다.

## R8718 공동 정정 이득이 동일한 이유 검산

[실험 기록](experience-trust-followup.md#r8718-공동-정정-이득이-동일한-이유-검산)에서 입력과 검증 범위를 확인한다.

## R8719 두 현재 상태와 동일한 후속 입력 동결

[실험 기록](experience-trust-followup.md#r8719-두-현재-상태와-동일한-후속-입력-동결)에서 입력과 검증 범위를 확인한다.

## R8720 기존 두 기록과 수집된 재조회 결과 및 판독기 고정

[실험 기록](experience-trust-followup.md#r8720-기존-두-기록과-수집된-재조회-결과-및-판독기-고정)에서 입력과 검증 범위를 확인한다.

## R8721 Qwen의 합의 생략과 기억 유지 대조

[실험 기록](experience-trust-followup.md#r8721-qwen의-합의-생략과-기억-유지-대조)에서 입력과 검증 범위를 확인한다.

## R8722 Gemma의 합의 생략과 기억 유지 대조

[실험 기록](experience-trust-followup.md#r8722-gemma의-합의-생략과-기억-유지-대조)에서 입력과 검증 범위를 확인한다.

## R8723 현재 정답을 합치기 전 네 경로와 두 가지 쓰기 고정

[실험 기록](experience-trust-followup.md#r8723-현재-정답을-합치기-전-네-경로와-두-가지-쓰기-고정)에서 입력과 검증 범위를 확인한다.

## R8724 두 백본 모두 생략으로 기존 RTM 총 시간 절반, 은닉 직접보다 느림

[실험 기록](experience-trust-followup.md#r8724-두-백본-모두-생략으로-기존-rtm-총-시간-절반-은닉-직접보다-느림)에서 입력과 검증 범위를 확인한다.

## R8725 원래 개입과 원시 기록에서 독립 검산

[실험 기록](experience-trust-followup.md#r8725-원래-개입과-원시-기록에서-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8726 같은 1,024건과 두 저장 한도 고정

[실험 기록](experience-trust-followup.md#r8726-같은-1024건과-두-저장-한도-고정)에서 입력과 검증 범위를 확인한다.

## R8727 실제 SQLite 변경과 정정에 사용할 원본 고정

[실험 기록](experience-trust-followup.md#r8727-실제-sqlite-변경과-정정에-사용할-원본-고정)에서 입력과 검증 범위를 확인한다.

## R8728 Qwen의 보존 용량별 단독 실행

[실험 기록](experience-trust-followup.md#r8728-qwen의-보존-용량별-단독-실행)에서 입력과 검증 범위를 확인한다.

## R8729 Gemma의 보존 용량별 단독 실행

[실험 기록](experience-trust-followup.md#r8729-gemma의-보존-용량별-단독-실행)에서 입력과 검증 범위를 확인한다.

## R8730 저장소 퇴출과 원장 변경 검산 후 답 고정

[실험 기록](experience-trust-followup.md#r8730-저장소-퇴출과-원장-변경-검산-후-답-고정)에서 입력과 검증 범위를 확인한다.

## R8731 작은 한도에서 4비트로 총 시간과 정답당 GPU 에너지 약 55% 감소

[실험 기록](experience-trust-followup.md#r8731-작은-한도에서-4비트로-총-시간과-정답당-gpu-에너지-약-55-감소)에서 입력과 검증 범위를 확인한다.

## R8732 압축은 반복 검증 후보로 유지, 직접 계산 우위는 미달

[실험 기록](experience-trust-followup.md#r8732-압축은-반복-검증-후보로-유지-직접-계산-우위는-미달)에서 입력과 검증 범위를 확인한다.

## R8733 두 체크포인트의 원문·교환문 토큰 수 기록

[실험 기록](experience-trust-followup.md#r8733-두-체크포인트의-원문교환문-토큰-수-기록)에서 입력과 검증 범위를 확인한다.

## R8734 최소 보존 용량과 입력 토큰 검산

[실험 기록](experience-trust-followup.md#r8734-최소-보존-용량과-입력-토큰-검산)에서 입력과 검증 범위를 확인한다.

## R8735 경계 바로 아래에서 두 모델 모두 재계산 발생

[실험 기록](experience-trust-followup.md#r8735-경계-바로-아래에서-두-모델-모두-재계산-발생)에서 입력과 검증 범위를 확인한다.

## R8736 세 가지 재방문 간격을 동결

[실험 기록](experience-trust-followup.md#r8736-세-가지-재방문-간격을-동결)에서 입력과 검증 범위를 확인한다.

## R8737 동일한 두 영수증과 가중치 고정

[실험 기록](experience-trust-followup.md#r8737-동일한-두-영수증과-가중치-고정)에서 입력과 검증 범위를 확인한다.

## R8743 SQLite에서 64개 새 출처 정책과 개입 결과를 수집

[실험 기록](experience-trust-followup.md#r8743-sqlite에서-64개-새-출처-정책과-개입-결과를-수집)에서 입력과 검증 범위를 확인한다.

## R8744 기록과 개입 결과로 선택한 출처 한 개를 동결

[실험 기록](experience-trust-followup.md#r8744-기록과-개입-결과로-선택한-출처-한-개를-동결)에서 입력과 검증 범위를 확인한다.

## R8738 Qwen 요청 순서별 비용 원본

[실험 기록](experience-trust-followup.md#r8738-qwen-요청-순서별-비용-원본)에서 입력과 검증 범위를 확인한다.

## R8739 Gemma 요청 순서별 비용 원본

[실험 기록](experience-trust-followup.md#r8739-gemma-요청-순서별-비용-원본)에서 입력과 검증 범위를 확인한다.

## R8740 상태 순서와 캐시 비용 검산 후 출력 동결

[실험 기록](experience-trust-followup.md#r8740-상태-순서와-캐시-비용-검산-후-출력-동결)에서 입력과 검증 범위를 확인한다.

## R8741 재방문이 늦을 때만 큰 시간·에너지 이득

[실험 기록](experience-trust-followup.md#r8741-재방문이-늦을-때만-큰-시간에너지-이득)에서 입력과 검증 범위를 확인한다.

## R8742 순서별 정정과 자원 비용을 검산

[실험 기록](experience-trust-followup.md#r8742-순서별-정정과-자원-비용을-검산)에서 입력과 검증 범위를 확인한다.

## R8745 Qwen 앞쪽 출처 쓰기와 다섯 독립 후속 분기

[실험 기록](experience-trust-followup.md#r8745-qwen-앞쪽-출처-쓰기와-다섯-독립-후속-분기)에서 입력과 검증 범위를 확인한다.

## R8746 Gemma 앞쪽 출처 쓰기와 다섯 독립 후속 분기

[실험 기록](experience-trust-followup.md#r8746-gemma-앞쪽-출처-쓰기와-다섯-독립-후속-분기)에서 입력과 검증 범위를 확인한다.

## R8747 실제 배송 결과 조회 전 출처 반전과 후속 답을 동결

[실험 기록](experience-trust-followup.md#r8747-실제-배송-결과-조회-전-출처-반전과-후속-답을-동결)에서 입력과 검증 범위를 확인한다.

## R8748 출처를 한 번 쓰면 후속 행동이 달라지지만 결합 정답은 낮음

[실험 기록](experience-trust-followup.md#r8748-출처를-한-번-쓰면-후속-행동이-달라지지만-결합-정답은-낮음)에서 입력과 검증 범위를 확인한다.

## R8749 실제 개입·오염·원복과 보조 질문 검산

[실험 기록](experience-trust-followup.md#r8749-실제-개입오염원복과-보조-질문-검산)에서 입력과 검증 범위를 확인한다.

## R8750 여덟 날짜와 후보 두 날짜에서 출처 차이를 이용한 결정을 동결

[실험 기록](experience-trust-followup.md#r8750-여덟-날짜와-후보-두-날짜에서-출처-차이를-이용한-결정을-동결)에서 입력과 검증 범위를 확인한다.

## R8751 후보를 두 개로 한정할 때만 양쪽 출처의 차이 읽기 개선

[실험 기록](experience-trust-followup.md#r8751-후보를-두-개로-한정할-때만-양쪽-출처의-차이-읽기-개선)에서 입력과 검증 범위를 확인한다.

## R8752 문형 재표집과 부호·동점 규칙 독립 확인

[실험 기록](experience-trust-followup.md#r8752-문형-재표집과-부호동점-규칙-독립-확인)에서 입력과 검증 범위를 확인한다.

## R8753 버전 변경이 있는 보관함 예약의 세 가지 확인 정책

[실험 기록](experience-trust-followup.md#r8753-버전-변경이-있는-보관함-예약의-세-가지-확인-정책)에서 입력과 검증 범위를 확인한다.

## R8754 새 주문의 정답을 보기 전 버전과 이력으로 출처 선택

[실험 기록](experience-trust-followup.md#r8754-새-주문의-정답을-보기-전-버전과-이력으로-출처-선택)에서 입력과 검증 범위를 확인한다.

## R8755 Qwen 새 보관함 정책과 두 출처 쌍 계측

[실험 기록](experience-trust-followup.md#r8755-qwen-새-보관함-정책과-두-출처-쌍-계측)에서 입력과 검증 범위를 확인한다.

## R8756 Gemma 새 보관함 정책과 두 출처 쌍 계측

[실험 기록](experience-trust-followup.md#r8756-gemma-새-보관함-정책과-두-출처-쌍-계측)에서 입력과 검증 범위를 확인한다.

## R8757 재확인 정책별 선택과 후속 응답 동결

[실험 기록](experience-trust-followup.md#r8757-재확인-정책별-선택과-후속-응답-동결)에서 입력과 검증 범위를 확인한다.

## R8758 새 도구에서 점수 차이는 개선됐으나 두 모델 모두 통과하지는 못함

[실험 기록](experience-trust-followup.md#r8758-새-도구에서-점수-차이는-개선됐으나-두-모델-모두-통과하지는-못함)에서 입력과 검증 범위를 확인한다.

## R8759 새 정책의 개입과 변경, 캐시 복제와 판독 검산

[실험 기록](experience-trust-followup.md#r8759-새-정책의-개입과-변경-캐시-복제와-판독-검산)에서 입력과 검증 범위를 확인한다.

## R8760 확인 순위별 동점 포함 확률을 유리수로 고정

[실험 기록](experience-trust-followup.md#r8760-확인-순위별-동점-포함-확률을-유리수로-고정)에서 입력과 검증 범위를 확인한다.

## R8761 버전 표시와 불일치만으로 조회 가치를 비교

[실험 기록](experience-trust-followup.md#r8761-버전-표시와-불일치만으로-조회-가치를-비교)에서 입력과 검증 범위를 확인한다.

## R8762 256개 불일치 조합을 독립 열거해 분수 계산 검산

[실험 기록](experience-trust-followup.md#r8762-256개-불일치-조합을-독립-열거해-분수-계산-검산)에서 입력과 검증 범위를 확인한다.

## R8763 새 보관함 요청과 관측 고정

[실험 기록](experience-trust-followup.md#r8763-새-보관함-요청과-관측-고정)에서 입력과 검증 범위를 확인한다.

## R8764 출처 선택과 방식별 실행 순서 고정

[실험 기록](experience-trust-followup.md#r8764-출처-선택과-방식별-실행-순서-고정)에서 입력과 검증 범위를 확인한다.

## R8765 Qwen 단건과 네 건 동시 처리 계측

[실험 기록](experience-trust-followup.md#r8765-qwen-단건과-네-건-동시-처리-계측)에서 입력과 검증 범위를 확인한다.

## R8766 Gemma 단건과 네 건 동시 처리 계측

[실험 기록](experience-trust-followup.md#r8766-gemma-단건과-네-건-동시-처리-계측)에서 입력과 검증 범위를 확인한다.

## R8767 예약별 응답과 자원 계측 고정

[실험 기록](experience-trust-followup.md#r8767-예약별-응답과-자원-계측-고정)에서 입력과 검증 범위를 확인한다.

## R8768 묶음 읽기는 빨라졌고 최대 추가 할당은 증가

[실험 기록](experience-trust-followup.md#r8768-묶음-읽기는-빨라졌고-최대-추가-할당은-증가)에서 입력과 검증 범위를 확인한다.

## R8769 단건과 묶음의 동등성 및 비용 기준 재검산

[실험 기록](experience-trust-followup.md#r8769-단건과-묶음의-동등성-및-비용-기준-재검산)에서 입력과 검증 범위를 확인한다.

## R8770 오류율을 가린 48개 흐름

[실험 기록](experience-trust-followup.md#r8770-오류율을-가린-48개-흐름)에서 입력과 검증 범위를 확인한다.

## R8771 네 묶음 뒤 정답을 받는 일곱 방식의 판단 고정

[실험 기록](experience-trust-followup.md#r8771-네-묶음-뒤-정답을-받는-일곱-방식의-판단-고정)에서 입력과 검증 범위를 확인한다.

## R8772 늦게 도착한 확정 출처와 비공개 조회 결과 대조

[실험 기록](experience-trust-followup.md#r8772-늦게-도착한-확정-출처와-비공개-조회-결과-대조)에서 입력과 검증 범위를 확인한다.

## R8773 탐색용 재확인의 비용과 적응 효과

[실험 기록](experience-trust-followup.md#r8773-탐색용-재확인의-비용과-적응-효과)에서 입력과 검증 범위를 확인한다.

## R8774 결정 344064건과 개입 83482회의 시점 검산

[실험 기록](experience-trust-followup.md#r8774-결정-344064건과-개입-83482회의-시점-검산)에서 입력과 검증 범위를 확인한다.

## R8775 네 건의 응답이 같았던 방식별 실행 시간 고정

[실험 기록](experience-trust-followup.md#r8775-네-건의-응답이-같았던-방식별-실행-시간-고정)에서 입력과 검증 범위를 확인한다.

## R8776 네 건을 모으는 지연과 평균 역전 구간

[실험 기록](experience-trust-followup.md#r8776-네-건을-모으는-지연과-평균-역전-구간)에서 입력과 검증 범위를 확인한다.

## R8777 도착별 대기 시간과 임계점 검산

[실험 기록](experience-trust-followup.md#r8777-도착별-대기-시간과-임계점-검산)에서 입력과 검증 범위를 확인한다.

## R8778 단일 상태 학습용 배송일과 시험용 보관함 분리

[실험 기록](experience-trust-followup.md#r8778-단일-상태-학습용-배송일과-시험용-보관함-분리)에서 입력과 검증 범위를 확인한다.

## R8779 24번 재확인한 선택과 복구 대조 고정

[실험 기록](experience-trust-followup.md#r8779-24번-재확인한-선택과-복구-대조-고정)에서 입력과 검증 범위를 확인한다.

## R8780 Qwen 훈련용 상태와 독립 시험의 마지막 토큰

[실험 기록](experience-trust-followup.md#r8780-qwen-훈련용-상태와-독립-시험의-마지막-토큰)에서 입력과 검증 범위를 확인한다.

## R8781 Gemma 네 주문별 출처와 복구 대조

[실험 기록](experience-trust-followup.md#r8781-gemma-네-주문별-출처와-복구-대조)에서 입력과 검증 범위를 확인한다.

## R8782 한 상태만 읽는 세 회귀 헤드 고정

[실험 기록](experience-trust-followup.md#r8782-한-상태만-읽는-세-회귀-헤드-고정)에서 입력과 검증 범위를 확인한다.

## R8783 한 상태만 읽는 회귀는 원래 출력보다 악화

[실험 기록](experience-trust-followup.md#r8783-한-상태만-읽는-회귀는-원래-출력보다-악화)에서 입력과 검증 범위를 확인한다.

## R8784 정규방정식과 잘못된 근거 및 복구 검산

[실험 기록](experience-trust-followup.md#r8784-정규방정식과-잘못된-근거-및-복구-검산)에서 입력과 검증 범위를 확인한다.

## R8785 감시 조회를 위한 새 96개 흐름

[실험 기록](experience-trust-followup.md#r8785-감시-조회를-위한-새-96개-흐름)에서 입력과 검증 범위를 확인한다.

## R8786 감시 신호를 한 묶음 늦춰 사용한 선택 고정

[실험 기록](experience-trust-followup.md#r8786-감시-신호를-한-묶음-늦춰-사용한-선택-고정)에서 입력과 검증 범위를 확인한다.

## R8787 감시된 예약의 결과와 정답 복원

[실험 기록](experience-trust-followup.md#r8787-감시된-예약의-결과와-정답-복원)에서 입력과 검증 범위를 확인한다.

## R8788 같은 감시 결과를 쓰면 전환 직후에는 이득

[실험 기록](experience-trust-followup.md#r8788-같은-감시-결과를-쓰면-전환-직후에는-이득)에서 입력과 검증 범위를 확인한다.

## R8789 감시 비용을 포함한 절약형은 두 조건에서 탈락

[실험 기록](experience-trust-followup.md#r8789-감시-비용을-포함한-절약형은-두-조건에서-탈락)에서 입력과 검증 범위를 확인한다.

## R8790 여유 조회 실험용 두 패널의 독립 관측

[실험 기록](experience-trust-followup.md#r8790-여유-조회-실험용-두-패널의-독립-관측)에서 입력과 검증 범위를 확인한다.

## R8791 일반 재확인 대상이 없을 때의 탐색 기록

[실험 기록](experience-trust-followup.md#r8791-일반-재확인-대상이-없을-때의-탐색-기록)에서 입력과 검증 범위를 확인한다.

## R8792 여유 감시만 허용한 비공개 응답 복원

[실험 기록](experience-trust-followup.md#r8792-여유-감시만-허용한-비공개-응답-복원)에서 입력과 검증 범위를 확인한다.

## R8793 여유 조회 감시가 심한 오류에서 회복할 때의 이득

[실험 기록](experience-trust-followup.md#r8793-여유-조회-감시가-심한-오류에서-회복할-때의-이득)에서 입력과 검증 범위를 확인한다.

## R8794 실제 사용과 탐색의 검산

[실험 기록](experience-trust-followup.md#r8794-실제-사용과-탐색의-검산)에서 입력과 검증 범위를 확인한다.

## R8795 판독기에 외부 출처를 주지 않는 중립 대조

[실험 기록](experience-trust-followup.md#r8795-판독기에-외부-출처를-주지-않는-중립-대조)에서 입력과 검증 범위를 확인한다.

## R8796 중립 캐시 차이는 보관함에서만 개선

[실험 기록](experience-trust-followup.md#r8796-중립-캐시-차이는-보관함에서만-개선)에서 입력과 검증 범위를 확인한다.

## R8797 두 과제의 입력별 숫자 차이 독립 검산

[실험 기록](experience-trust-followup.md#r8797-두-과제의-입력별-숫자-차이-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8798 엄격한 미확정 상한을 검사할 두 표본

[실험 기록](experience-trust-followup.md#r8798-엄격한-미확정-상한을-검사할-두-표본)에서 입력과 검증 범위를 확인한다.

## R8799 직전 신호가 확정되기 전의 재사용 차단

[실험 기록](experience-trust-followup.md#r8799-직전-신호가-확정되기-전의-재사용-차단)에서 입력과 검증 범위를 확인한다.

## R8800 엄격한 규칙의 응답과 새 자료 공개

[실험 기록](experience-trust-followup.md#r8800-엄격한-규칙의-응답과-새-자료-공개)에서 입력과 검증 범위를 확인한다.

## R8801 미확정 상한을 지킨 회복 신호의 독립 검증

[실험 기록](experience-trust-followup.md#r8801-미확정-상한을-지킨-회복-신호의-독립-검증)에서 입력과 검증 범위를 확인한다.

## R8802 미확정 한 건 규칙과 두 탐색 기간 검산

[실험 기록](experience-trust-followup.md#r8802-미확정-한-건-규칙과-두-탐색-기간-검산)에서 입력과 검증 범위를 확인한다.

## R8803 훈련과 겹치지 않는 표시 순서별 질문 고정

[실험 기록](experience-trust-followup.md#r8803-훈련과-겹치지-않는-표시-순서별-질문-고정)에서 입력과 검증 범위를 확인한다.

## R8804 네 조건에서 공통으로 쓰는 24번의 확인

[실험 기록](experience-trust-followup.md#r8804-네-조건에서-공통으로-쓰는-24번의-확인)에서 입력과 검증 범위를 확인한다.

## R8805 Qwen 문구와 기호 네 조건 계측

[실험 기록](experience-trust-followup.md#r8805-qwen-문구와-기호-네-조건-계측)에서 입력과 검증 범위를 확인한다.

## R8806 Gemma 문구와 기호 네 조건 계측

[실험 기록](experience-trust-followup.md#r8806-gemma-문구와-기호-네-조건-계측)에서 입력과 검증 범위를 확인한다.

## R8807 단일 캐시 세 판독과 두 캐시 대조 고정

[실험 기록](experience-trust-followup.md#r8807-단일-캐시-세-판독과-두-캐시-대조-고정)에서 입력과 검증 범위를 확인한다.

## R8808 문구 변경이 더 큰 손실을 내지만 기호에도 취약

[실험 기록](experience-trust-followup.md#r8808-문구-변경이-더-큰-손실을-내지만-기호에도-취약)에서 입력과 검증 범위를 확인한다.

## R8809 새 번호와 조건별 효과 검산

[실험 기록](experience-trust-followup.md#r8809-새-번호와-조건별-효과-검산)에서 입력과 검증 범위를 확인한다.

## R8810 숫자별 고정 보정과 한 캐시 결정 봉인

[실험 기록](experience-trust-followup.md#r8810-숫자별-고정-보정과-한-캐시-결정-봉인)에서 입력과 검증 범위를 확인한다.

## R8811 숫자 보정의 전이 실패

[실험 기록](experience-trust-followup.md#r8811-숫자-보정의-전이-실패)에서 입력과 검증 범위를 확인한다.

## R8812 숫자 보정식과 예측 독립 재계산

[실험 기록](experience-trust-followup.md#r8812-숫자-보정식과-예측-독립-재계산)에서 입력과 검증 범위를 확인한다.

## R8813 새 회의실 배정과 두 기록

[실험 기록](experience-trust-followup.md#r8813-새-회의실-배정과-두-기록)에서 입력과 검증 범위를 확인한다.

## R8814 근거와 처리 순서 고정

[실험 기록](experience-trust-followup.md#r8814-근거와-처리-순서-고정)에서 입력과 검증 범위를 확인한다.

## R8815 Qwen 회의실 배정과 비용 계측

[실험 기록](experience-trust-followup.md#r8815-qwen-회의실-배정과-비용-계측)에서 입력과 검증 범위를 확인한다.

## R8816 Gemma 회의실 배정과 비용 계측

[실험 기록](experience-trust-followup.md#r8816-gemma-회의실-배정과-비용-계측)에서 입력과 검증 범위를 확인한다.

## R8817 회의실의 단일 판독과 두 출처 차이 결정 봉인

[실험 기록](experience-trust-followup.md#r8817-회의실의-단일-판독과-두-출처-차이-결정-봉인)에서 입력과 검증 범위를 확인한다.

## R8818 짧은 한 캐시 응답과 정확도 손실

[실험 기록](experience-trust-followup.md#r8818-짧은-한-캐시-응답과-정확도-손실)에서 입력과 검증 범위를 확인한다.

## R8819 격리 측정과 판독 일치 확인

[실험 기록](experience-trust-followup.md#r8819-격리-측정과-판독-일치-확인)에서 입력과 검증 범위를 확인한다.

## R8820 두 과제의 동시 도착 계측치 고정

[실험 기록](experience-trust-followup.md#r8820-두-과제의-동시-도착-계측치-고정)에서 입력과 검증 범위를 확인한다.

## R8821 공통 지연과 두 출처 처리량의 교차

[실험 기록](experience-trust-followup.md#r8821-공통-지연과-두-출처-처리량의-교차)에서 입력과 검증 범위를 확인한다.

## R8822 부등식과 문형 재표집 검산

[실험 기록](experience-trust-followup.md#r8822-부등식과-문형-재표집-검산)에서 입력과 검증 범위를 확인한다.

## R8823 재확인 여부로 정한 두 캐시 배정 확률

[실험 기록](experience-trust-followup.md#r8823-재확인-여부로-정한-두-캐시-배정-확률)에서 입력과 검증 범위를 확인한다.

## R8824 재확인한 근거를 더 충실히 전달할 때의 이득

[실험 기록](experience-trust-followup.md#r8824-재확인한-근거를-더-충실히-전달할-때의-이득)에서 입력과 검증 범위를 확인한다.

## R8825 두 번째 캐시 배정의 모든 조합 검산

[실험 기록](experience-trust-followup.md#r8825-두-번째-캐시-배정의-모든-조합-검산)에서 입력과 검증 범위를 확인한다.

## R8826 새 승강장 안내와 응답 오류 개입

[실험 기록](experience-trust-followup.md#r8826-새-승강장-안내와-응답-오류-개입)에서 입력과 검증 범위를 확인한다.

## R8827 출처 결정과 두 캐시를 쓸 정책 고정

[실험 기록](experience-trust-followup.md#r8827-출처-결정과-두-캐시를-쓸-정책-고정)에서 입력과 검증 범위를 확인한다.

## R8828 Qwen 승강장 안내와 세 배정의 단독 측정

[실험 기록](experience-trust-followup.md#r8828-qwen-승강장-안내와-세-배정의-단독-측정)에서 입력과 검증 범위를 확인한다.

## R8829 Gemma 승강장 안내와 세 배정의 단독 측정

[실험 기록](experience-trust-followup.md#r8829-gemma-승강장-안내와-세-배정의-단독-측정)에서 입력과 검증 범위를 확인한다.

## R8830 출처 선택과 캐시 순서별 승강장 답 고정

[실험 기록](experience-trust-followup.md#r8830-출처-선택과-캐시-순서별-승강장-답-고정)에서 입력과 검증 범위를 확인한다.

## R8831 새 조회의 오류와 추가 연산 가치

[실험 기록](experience-trust-followup.md#r8831-새-조회의-오류와-추가-연산-가치)에서 입력과 검증 범위를 확인한다.

## R8832 변경한 응답과 여덟 방법의 비용 검산

[실험 기록](experience-trust-followup.md#r8832-변경한-응답과-여덟-방법의-비용-검산)에서 입력과 검증 범위를 확인한다.

## R8833 64개 흐름과 두 종류의 순위 고정

[실험 기록](experience-trust-followup.md#r8833-64개-흐름과-두-종류의-순위-고정)에서 입력과 검증 범위를 확인한다.

## R8834 공통 조회와 지연 피드백에 따른 여섯 결정 봉인

[실험 기록](experience-trust-followup.md#r8834-공통-조회와-지연-피드백에-따른-여섯-결정-봉인)에서 입력과 검증 범위를 확인한다.

## R8835 지연된 최종 출처와 응답 공개

[실험 기록](experience-trust-followup.md#r8835-지연된-최종-출처와-응답-공개)에서 입력과 검증 범위를 확인한다.

## R8836 반대 증거 해석으로 누적 이득과 회복 손실 발생

[실험 기록](experience-trust-followup.md#r8836-반대-증거-해석으로-누적-이득과-회복-손실-발생)에서 입력과 검증 범위를 확인한다.

## R8837 시간 순서와 배정 효과 독립 재현

[실험 기록](experience-trust-followup.md#r8837-시간-순서와-배정-효과-독립-재현)에서 입력과 검증 범위를 확인한다.

## R8838 복구 감시용 새 표본과 약한 장애 대조

[실험 기록](experience-trust-followup.md#r8838-복구-감시용-새-표본과-약한-장애-대조)에서 입력과 검증 범위를 확인한다.

## R8839 세 번의 조회 안에서 회복 신호와 결정 고정

[실험 기록](experience-trust-followup.md#r8839-세-번의-조회-안에서-회복-신호와-결정-고정)에서 입력과 검증 범위를 확인한다.

## R8840 확정된 64개 흐름과 오류율 조건 공개

[실험 기록](experience-trust-followup.md#r8840-확정된-64개-흐름과-오류율-조건-공개)에서 입력과 검증 범위를 확인한다.

## R8841 회복 초반에 318건 복구했지만 고장 구간에서 손실

[실험 기록](experience-trust-followup.md#r8841-회복-초반에-318건-복구했지만-고장-구간에서-손실)에서 입력과 검증 범위를 확인한다.

## R8842 감시 배정과 시간 순서 독립 대조

[실험 기록](experience-trust-followup.md#r8842-감시-배정과-시간-순서-독립-대조)에서 입력과 검증 범위를 확인한다.

## R8843 간헐 확인 주기 비교용 새 입력

[실험 기록](experience-trust-followup.md#r8843-간헐-확인-주기-비교용-새-입력)에서 입력과 검증 범위를 확인한다.

## R8844 불일치 뒤 두 묶음 대기와 연속 확인 대조 봉인

[실험 기록](experience-trust-followup.md#r8844-불일치-뒤-두-묶음-대기와-연속-확인-대조-봉인)에서 입력과 검증 범위를 확인한다.

## R8845 간헐 및 기존 확인 방법의 정답 공개

[실험 기록](experience-trust-followup.md#r8845-간헐-및-기존-확인-방법의-정답-공개)에서 입력과 검증 범위를 확인한다.

## R8846 두 묶음 대기 후 첫 표본 기준 충족

[실험 기록](experience-trust-followup.md#r8846-두-묶음-대기-후-첫-표본-기준-충족)에서 입력과 검증 범위를 확인한다.

## R8847 감시 대기와 판정 독립 검산

[실험 기록](experience-trust-followup.md#r8847-감시-대기와-판정-독립-검산)에서 입력과 검증 범위를 확인한다.

## R8848 검증용 64개 흐름으로 입력 교체

[실험 기록](experience-trust-followup.md#r8848-검증용-64개-흐름으로-입력-교체)에서 입력과 검증 범위를 확인한다.

## R8849 기존 간헐 확인 코드와 상시 대조 재실행

[실험 기록](experience-trust-followup.md#r8849-기존-간헐-확인-코드와-상시-대조-재실행)에서 입력과 검증 범위를 확인한다.

## R8850 새 표본에서 같은 관측과 누락 위치 대조

[실험 기록](experience-trust-followup.md#r8850-새-표본에서-같은-관측과-누락-위치-대조)에서 입력과 검증 범위를 확인한다.

## R8851 동결 재시험의 회복과 두 업무 전이 통과

[실험 기록](experience-trust-followup.md#r8851-동결-재시험의-회복과-두-업무-전이-통과)에서 입력과 검증 범위를 확인한다.

## R8852 두 표본 분리 판정과 판독 대조 검산

[실험 기록](experience-trust-followup.md#r8852-두-표본-분리-판정과-판독-대조-검산)에서 입력과 검증 범위를 확인한다.

## R8853 두 보고와 질문 원본

[실험 기록](experience-trust-followup.md#r8853-두-보고와-질문-원본)에서 입력과 검증 범위를 확인한다.

## R8854 조회로 정한 출처와 계측 순서 확정

[실험 기록](experience-trust-followup.md#r8854-조회로-정한-출처와-계측-순서-확정)에서 입력과 검증 범위를 확인한다.

## R8855 Qwen의 보고 판독과 여섯 비용 경로

[실험 기록](experience-trust-followup.md#r8855-qwen의-보고-판독과-여섯-비용-경로)에서 입력과 검증 범위를 확인한다.

## R8856 Gemma의 보고 판독과 여섯 비용 경로

[실험 기록](experience-trust-followup.md#r8856-gemma의-보고-판독과-여섯-비용-경로)에서 입력과 검증 범위를 확인한다.

## R8857 두 출처별 이진 예측 확정

[실험 기록](experience-trust-followup.md#r8857-두-출처별-이진-예측-확정)에서 입력과 검증 범위를 확인한다.

## R8858 숫자 배정을 바꿔도 의미 판독이 불안정했다

[실험 기록](experience-trust-followup.md#r8858-숫자-배정을-바꿔도-의미-판독이-불안정했다)에서 입력과 검증 범위를 확인한다.

## R8859 두 출처의 문장과 출력 및 자원 검산

[실험 기록](experience-trust-followup.md#r8859-두-출처의-문장과-출력-및-자원-검산)에서 입력과 검증 범위를 확인한다.

## R8860 동일한 보고서로 비용 개입 준비

[실험 기록](experience-trust-followup.md#r8860-동일한-보고서로-비용-개입-준비)에서 입력과 검증 범위를 확인한다.

## R8861 정책별 요청 순서와 묶음별 실행 순서 고정

[실험 기록](experience-trust-followup.md#r8861-정책별-요청-순서와-묶음별-실행-순서-고정)에서 입력과 검증 범위를 확인한다.

## R8862 Qwen 연속 요청 256건 실측

[실험 기록](experience-trust-followup.md#r8862-qwen-연속-요청-256건-실측)에서 입력과 검증 범위를 확인한다.

## R8863 Gemma 연속 요청 256건 실측

[실험 기록](experience-trust-followup.md#r8863-gemma-연속-요청-256건-실측)에서 입력과 검증 범위를 확인한다.

## R8864 요청 순서별 이진 판정 고정

[실험 기록](experience-trust-followup.md#r8864-요청-순서별-이진-판정-고정)에서 입력과 검증 범위를 확인한다.

## R8865 재사용과 한 번 실행 모두 시간을 줄였다

[실험 기록](experience-trust-followup.md#r8865-재사용과-한-번-실행-모두-시간을-줄였다)에서 입력과 검증 범위를 확인한다.

## R8866 실행 순서와 요청별 소요량 및 보존 캐시 검산

[실험 기록](experience-trust-followup.md#r8866-실행-순서와-요청별-소요량-및-보존-캐시-검산)에서 입력과 검증 범위를 확인한다.

## R8867 이력과 버전만으로 두 보고의 처리 경로 고정

[실험 기록](experience-trust-followup.md#r8867-이력과-버전만으로-두-보고의-처리-경로-고정)에서 입력과 검증 범위를 확인한다.

## R8868 불확실한 경우에 두 보고를 함께 읽어도 개선이 작았다

[실험 기록](experience-trust-followup.md#r8868-불확실한-경우에-두-보고를-함께-읽어도-개선이-작았다)에서 입력과 검증 범위를 확인한다.

## R8869 균등 배정의 주변 확률과 시간 기댓값 검산

[실험 기록](experience-trust-followup.md#r8869-균등-배정의-주변-확률과-시간-기댓값-검산)에서 입력과 검증 범위를 확인한다.

## R8870 반대 업무의 점수로 보정값 고정

[실험 기록](experience-trust-followup.md#r8870-반대-업무의-점수로-보정값-고정)에서 입력과 검증 범위를 확인한다.

## R8871 보정으로 Qwen만 개선됐고 명시 방식과 한 건 차이였다

[실험 기록](experience-trust-followup.md#r8871-보정으로-qwen만-개선됐고-명시-방식과-한-건-차이였다)에서 입력과 검증 범위를 확인한다.

## R8872 업무 분리와 동점 순위 검산

[실험 기록](experience-trust-followup.md#r8872-업무-분리와-동점-순위-검산)에서 입력과 검증 범위를 확인한다.

## R8873 제조 물류와 문화 출판의 새 한영 질문

[실험 기록](experience-trust-followup.md#r8873-제조-물류와-문화-출판의-새-한영-질문)에서 입력과 검증 범위를 확인한다.

## R8874 새 보고를 보기 전 출처와 기존 경계를 확정했다

[실험 기록](experience-trust-followup.md#r8874-새-보고를-보기-전-출처와-기존-경계를-확정했다)에서 입력과 검증 범위를 확인한다.

## R8880 이전의 보고 점수와 경험의 적중률만 학습했다

[실험 기록](experience-trust-followup.md#r8880-이전의-보고-점수와-경험의-적중률만-학습했다)에서 입력과 검증 범위를 확인한다.

## R8884 가장 신뢰가 낮은 여덟 출처를 다시 확인했다

[실험 기록](experience-trust-followup.md#r8884-가장-신뢰가-낮은-여덟-출처를-다시-확인했다)에서 입력과 검증 범위를 확인한다.

## R8875 Qwen 새 보고 진단과 연속 요청 처리

[실험 기록](experience-trust-followup.md#r8875-qwen-새-보고-진단과-연속-요청-처리)에서 입력과 검증 범위를 확인한다.

## R8876 Gemma 새 보고 진단과 연속 요청 처리

[실험 기록](experience-trust-followup.md#r8876-gemma-새-보고-진단과-연속-요청-처리)에서 입력과 검증 범위를 확인한다.

## R8877 원래 경계와 이전 업무에서 정한 경계의 판정 고정

[실험 기록](experience-trust-followup.md#r8877-원래-경계와-이전-업무에서-정한-경계의-판정-고정)에서 입력과 검증 범위를 확인한다.

## R8881 이전 학습값으로 새 보고 네 경로의 출력을 고정했다

[실험 기록](experience-trust-followup.md#r8881-이전-학습값으로-새-보고-네-경로의-출력을-고정했다)에서 입력과 검증 범위를 확인한다.

## R8887 두 번째 보정에 쓸 질문과 표시 순서 분리

[실험 기록](experience-trust-followup.md#r8887-두-번째-보정에-쓸-질문과-표시-순서-분리)에서 입력과 검증 범위를 확인한다.

## R8888 빈 보고 계측 순서 고정

[실험 기록](experience-trust-followup.md#r8888-빈-보고-계측-순서-고정)에서 입력과 검증 범위를 확인한다.

## 저장한 자료로 재현

저장소 루트에서 연구용 Python 환경을 사용한다. 아래 명령은 예측 생성 파일을 덮어쓰지 않고, 저장된 원본과 채점 결과를 대조한다. GB10 학습은 필요하지 않다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python research/evaluations/rtm_carry_factors.py --folder "$work"
for m in olmo-1b qwen-2b gemma-e2b
do
  cp "research/results/rtm-autoresearch-1105-$m.json.gz" "$work/r1105-$m.json.gz"
done
check_result() {
  script=$1
  result=$2
  shift 2
  python "research/evaluations/rtm_carry_$script.py" "$@" > "$work/$result.json"
  cmp "$work/$result.json" "research/results/rtm-autoresearch-$result.json"
}
check_result window_score 1571-window --folder "$work" --proofs "$work"
check_result limits 1572-limits --folder "$work"
check_result corners_score 1574-corners --folder "$work"
check_result reuse_score 1576-reuse --folder "$work"
check_result calibration 1577-calibration
check_result duration_score 1579-duration
check_result review_score 1581-review --folder "$work"
check_result onset_score 1583-onset --folder "$work"
check_result attribution 1584-attribution
check_result preserve_score 1586-preserve --folder "$work"
check_result range_score 1588-range
check_result oracle_score 1590-cause
check_result threshold 1591-threshold
check_result conditional_score 1593-condition
check_result activity_score 1595-activity --folder "$work"
check_result detection 1596-detection
python research/evaluations/rtm_carry_blocks.py --folder "$work"
python research/evaluations/rtm_carry_utility.py --folder "$work"
check_result utility_score 1599-utility --folder "$work"
for m in olmo-1b qwen-2b gemma-e2b
do
  cp "research/results/rtm-autoresearch-1600-$m.json.gz" "$work/r1600-$m.json.gz"
done
check_result utility_internal 1600-utility --folder "$work" --score 986d43dd232e36bc4be19d6498a1b1c3b59ed98709118ec6a489f5ccf02f3583
python research/evaluations/rtm_carry_permutation.py --folder "$work"
check_result permutation_score 1602-permutation
python research/evaluations/rtm_carry_order.py --folder "$work"
check_result order_score 1604-order
python research/evaluations/rtm_carry_guard.py --folder "$work"
check_result guard_score 1606-guard
python research/evaluations/rtm_carry_decay.py --folder "$work"
check_result decay_score 1608-decay --folder "$work"
python research/evaluations/rtm_carry_select.py --folder "$work"
check_result select_score 1610-select --folder "$work"
python research/evaluations/rtm_carry_split.py --folder "$work"
check_result split_score 1612-split
python research/evaluations/rtm_carry_entry.py --folder "$work"
check_result entry_score 1614-entry
python research/evaluations/rtm_carry_envelope.py --folder "$work"
check_result envelope_score 1616-envelope
check_result timed_cause 1617-timed-cause
python research/evaluations/rtm_carry_dual.py --folder "$work"
check_result dual_score 1619-dual
python research/evaluations/rtm_carry_transition.py
check_result transition_score 1621-transition
python research/evaluations/rtm_carry_fault.py
check_result fault_score 1623-fault
check_result attenuation 1624-attenuation
python research/evaluations/rtm_carry_rule.py --folder "$work"
check_result rule_score 1626-rule
python research/evaluations/rtm_carry_confirmation.py --folder "$work"
check_result confirmation_score 1628-confirmation
python research/evaluations/rtm_carry_identify.py --folder "$work"
check_result identify_score 1630-identify
python research/evaluations/rtm_carry_alternative.py
check_result alternative_score 1631-alternative
python research/evaluations/rtm_carry_probe_receipts.py
python research/evaluations/rtm_carry_probe_policy.py
check_result probe_policy_score 1634-probe
python research/evaluations/rtm_carry_probe_excursion.py
check_result probe_excursion_score 1860-excursion
python research/evaluations/rtm_carry_probe_allowance.py
check_result probe_allowance_score 1862-allowance
python research/evaluations/rtm_carry_rollout.py
check_result rollout_score 1636-rollout
python research/evaluations/rtm_carry_probe_later.py
check_result probe_later_score 1864-later be2402bf280fb5d21aa3bf742134ee3400c2e49c104e5713da2ca89ac0d00579
python research/evaluations/rtm_carry_probe_fork.py
check_result probe_fork_score 1866-fork d016add4d468fac8745551148393aff20a5356f210ecba7a22c925b71f550d0e
python research/evaluations/rtm_carry_probe_return.py
check_result probe_return_score 1868-return aff8359f5cb44417ca1a802d933f34592b348634c48a35ecbeaec599d7c107da
check_result probe_return_bound 1869-return-bound
python research/evaluations/rtm_carry_rollout_seal.py
check_result rollout_transfer_score 1639-transfer 60bcc59b3d569ee55579aa0aa8d453d5caf90d724f4ac53f60cc2033bd8e41c6
python research/evaluations/rtm_carry_probe_projection.py 60bcc59b3d569ee55579aa0aa8d453d5caf90d724f4ac53f60cc2033bd8e41c6
check_result probe_projection_score 1871-projection 974b6ba61069b195413f8bf43c4cc290c2c29d9c9d3b33f50edf1ad3719b5359
check_result probe_recovery_origin 1969-recovery-origin
python research/evaluations/rtm_carry_probe_recovery.py
check_result probe_recovery_score 1971-recovery ca4c8db954b2740b614404b501c573fb03bb6dafbb24f809193088ecca8d1222
check_result probe_interval_bound 1872-interval-bound
python research/evaluations/rtm_carry_probe_reopen.py
check_result probe_reopen_score 1874-reopen c43d3b70b26a90c21c4b1fcf5c11fd2966ae77aa91939d5c6963b2d68eb1c37b
python research/evaluations/rtm_carry_probe_shelter.py
check_result probe_shelter_score 1876-shelter ac6ccb278f71090cebf700be231275f671364764eab2e2d89d9e339de23696d5
check_result probe_shelter_parts 1877-shelter-parts
python research/evaluations/rtm_carry_probe_relative.py
check_result probe_relative_score 1879-relative 1e1d4769fac778e6eac3fa9c80d979cd0b898a6294ca4c532c37fec1fd38c60e
check_result probe_relative_bound 1880-relative-bound
python research/evaluations/rtm_carry_probe_temporal_data.py
check_result probe_temporal_score 1883-temporal 4edaad708d7b865539561b32be86f8e08181c352dcd0c778b3603091c4319c62
check_result probe_temporal_cross_score 1885-temporal-cross fdb557fa1bb92a20678271704a4467566d42fb4c4530fd540c966c7bc3b44c19
python research/evaluations/rtm_carry_probe_aligned_receipts.py
python research/evaluations/rtm_carry_probe_aligned_data.py
check_result probe_aligned_score 1889-aligned-fit fe9cf3b957bb3aea106ac6a9ed05145f744721e54b24d1f52b2dbb3e0aabe5be
check_result probe_temporal_bound 1890-temporal-bound
check_result probe_invariant_score 1892-invariant e601498eaa44c3e10d50805485ea3aad407d88f29dc42a3704161875fc56c119
check_result probe_impact_score 1894-impact 94708ca2069b3f8fbac3e1ae23ea9d3563ed94c0b973dbed469426990fca4c9d
check_result probe_context_score 1896-context d929d09fcd8bbbf9ec596f6ba3442f9eda0b9b71077fa4e0c7e79536f47a0372
check_result probe_context_bound 1897-context-bound d929d09fcd8bbbf9ec596f6ba3442f9eda0b9b71077fa4e0c7e79536f47a0372
check_result probe_prefix_score 1899-prefix becd9f70dfe545a36ab0c1d467d9fb4767eedcf5c4cbc1362d342864c62291df score
check_result probe_prefix_score 1900-prefix-bound becd9f70dfe545a36ab0c1d467d9fb4767eedcf5c4cbc1362d342864c62291df bound
check_result probe_paraphrase_score 1902-paraphrase b7665f9b1ad513fdb1b7fc160522c4976f0a1ba0ccf373b10e579a4ce13e1d76
python research/evaluations/rtm_carry_delivery_tree.py
python research/evaluations/rtm_carry_delivery_mixture.py
check_result delivery_mixture_score 1905-delivery 8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302
check_result delivery_oracle 1906-delivery-oracle
python research/evaluations/rtm_carry_delivery_review.py
check_result delivery_review_score 1908-review bbe9a16306cf87f3cec133db27d439017d3475421fad7cc69fd63466462fd942
check_result delivery_review_bound 1909-review-bound
python research/evaluations/rtm_carry_delivery_training_receipts.py
python research/evaluations/rtm_carry_delivery_review_data.py
check_result delivery_policy_score 1913-policy 34b9b7665cf1c792607b1e5231ad9fbab3f8ad822f3521eedd95032c051cb0dd
check_result delivery_policy_bound 1914-policy-bound
check_result delivery_expected_score 1916-expected cb22e7212e45fdc4aa23960827bfee333a51964ac0ebaf161c61310b9e227d67
python research/evaluations/rtm_carry_delivery_panel.py
python research/evaluations/rtm_carry_delivery_fresh.py cecab66ceca2e9318facb181207d2d01f01dee9e31cd6129ca3932a8caf27387
python research/evaluations/rtm_carry_delivery_commitment.py
check_result delivery_transfer 1929-transfer
python research/evaluations/rtm_carry_delivery_stopping.py
check_result delivery_stopping_score 1931-stopping 3081d905ac8cfb0a05d6d2d08cda81b20b7a8433ac7657d4d49b71850d9a8b4d
check_result delivery_stopping_bound 1932-stopping-bound
python research/evaluations/rtm_carry_delivery_stopping_data.py
check_result delivery_stopping_policy_score 1935-stopping-policy cda06b2a45109a4b33fd8c887cdf2faf2bbc4ec1d4004df28e5303edc7d02b35
python research/evaluations/rtm_carry_delivery_threshold.py
check_result delivery_threshold_score 1937-threshold cda06b2a45109a4b33fd8c887cdf2faf2bbc4ec1d4004df28e5303edc7d02b35 bc709cfbc64258596c05cd9d2abae4f700c496bcf2319aca1fb78f40ecfe21d0
check_result delivery_stopping_range 1938-stopping-range
python research/evaluations/rtm_carry_delivery_advantage.py
check_result delivery_advantage_score 1941-advantage b3ac0a396f63894c209519e23f4c2a8e771417d9734cbb04708c8b3a9a5867e0
python research/evaluations/rtm_carry_delivery_timing_panel.py
python research/evaluations/rtm_carry_delivery_timing_features.py 79f44b0d3d763d00c27cd9368d6233daea32133e0e75899e99e7faf175ebec37
python research/evaluations/rtm_carry_delivery_timing_commitment.py
check_result delivery_timing_trial 1953-timing-transfer
check_result delivery_advantage_range 1954-advantage-range
check_result delivery_advantage_direction 1955-advantage-direction
python research/evaluations/rtm_carry_delivery_center.py
check_result delivery_center_score 1958-centered 274da8dca7f81ae07c02e78aabf169735d722ad6dec4cf0476e17a8c784529db
check_result delivery_attribution 1959-attribution
python research/evaluations/rtm_carry_delivery_paired.py
check_result delivery_paired_score 1961-paired
check_result delivery_paired_bound 1962-paired-bound
check_result delivery_contrast_score 1964-contrast e449d561f08f92f1e8183dda695f78d51f3c9e6a17bb9d93eb2bc60e450d51ca
python research/evaluations/rtm_carry_delivery_duration.py
check_result delivery_duration_score 1967-duration 468ddaa9372111139f6fecec047df549d13129b06dc02ef26cee486fa8b1cd31
check_result delivery_scale_sweep 1968-scale-sweep 2f788d7099e76ab67b63c74e989c0fc317b5b6c65ba4cac91caef25951223ffc
python research/evaluations/rtm_carry_retained_checks_trial.py
python research/evaluations/rtm_carry_delivery_propagation.py
check_result delivery_propagation_score 1986-propagation
python research/evaluations/rtm_carry_delivery_revision_frozen.py
check_result delivery_duration_trial 1983-duration-transfer
check_result delivery_duration_difference 1984-objective-difference 60fa7cf8ff153fe0270d1b1eea2c088f4949883b1c45030e3e319080f0e585c2
check_result delivery_revision_trial 1988-revision-transfer 60fa7cf8ff153fe0270d1b1eea2c088f4949883b1c45030e3e319080f0e585c2
python research/evaluations/rtm_carry_delivery_channel.py
check_result delivery_channel_score 1990-channel-effects
python research/evaluations/rtm_carry_delivery_persistence.py
check_result delivery_persistence_score 1992-persistence-gate a62826ab97e6c88284f24cf41a70182b195d44f468290548d02047e7dcab4b5c
check_result delivery_persistence_bound 1993-persistence-bound
python research/evaluations/rtm_carry_delivery_withdrawal.py
check_result delivery_withdrawal_score 1995-withdrawal-bound
python research/evaluations/rtm_carry_delivery_withdrawal_data.py
check_result delivery_withdrawal_trial 1998-withdrawal-trial 906fca10d7190f6f62e9b0a311f85207230faec6324d550265f72795e9c79230
check_result delivery_withdrawal_status 1999-withdrawal-status
check_result delivery_withdrawal_range 2000-withdrawal-range 7c2c33b9b0ca23923eca2b5fd2fcf3d9f62cac1c21c6c9d92dbdcc6c83e88d02
check_result delivery_repair 2001-repair
python research/evaluations/rtm_carry_delivery_replay_data.py
python research/evaluations/rtm_carry_delivery_replay_ridge.py
python research/evaluations/rtm_carry_delivery_endpoint.py
check_result delivery_replay_trial 2004-replay-trial --verify fc0020f2a24f146854684d054226807470e4e15a30fc051962e8145a8e5bd7e5
check_result delivery_replay_difference 2005-replay-difference eb7782ad094c0115cdae6b4a4ee653863f656c577a8ae1eb61b01b1986dfcfd1
check_result delivery_replay_ridge_score 2007-replay-ridge-comparison eb7782ad094c0115cdae6b4a4ee653863f656c577a8ae1eb61b01b1986dfcfd1
check_result delivery_endpoint_score 2009-endpoint-score
python research/evaluations/rtm_carry_delivery_conditioning.py
check_result delivery_conditioning_score 2011-conditioning-effects
python research/evaluations/rtm_carry_delivery_reliability.py
check_result delivery_reliability_bound 2013-reliability-bound ef31c02c39e4a99276ef1a7f93d0f385f595ea233b010d76177ea187fde9979f
check_result delivery_reliability_trial 2015-reliability-trial fe4eb1e89d4481241c6e8ce97d7a8ed1ec0bb33c413022bb2d0e9cced71f63c3
check_result delivery_reliability_range 2016-reliability-range 78079bd7ebdfa632a9f65f3cf962a1223c773fe271aa757538cf4dd843d38e97
check_result delivery_reliability_teacher_trial 2018-reliability-teacher-trial 136ac3c9458f80751d188bf9f8e2ae0a7f2d316fae28562158edad7da5795f91
check_result delivery_reliability_consistency 2019-reliability-consistency ef31c02c39e4a99276ef1a7f93d0f385f595ea233b010d76177ea187fde9979f
check_result delivery_reliability_retention_trial 2022-reliability-retention d849067d6ba7a25c2bca4f42d7e031c584f74fd650447f48dce260168fd8f5e7 76191c00d876314c0466369c6852b1475f8755b9e385cfff2b04dac7b1e81526
check_result delivery_reliability_reuse 2023-reliability-reuse 8cd6d54c7905ea9caf2552b8398871e9d3cc2363aef0fe8d86b88f12a5a3c663
check_result delivery_reliability_router 2024-reliability-router 8cd6d54c7905ea9caf2552b8398871e9d3cc2363aef0fe8d86b88f12a5a3c663
python research/evaluations/rtm_carry_delivery_reliability_regression.py
check_result delivery_reliability_residual_trial 2027-reliability-residual-trial 3ee8c64c8c36ea4eaaf19aace9744b0a1e1fe9d30ea513977770ca66ef21b7b2 8cd6d54c7905ea9caf2552b8398871e9d3cc2363aef0fe8d86b88f12a5a3c663
check_result delivery_reliability_coverage 2028-reliability-coverage 4b5ba9c6d763aa72e1d16e1b3d93d22b5186eceecaa61f651f13ba3a5599a10e
check_result delivery_reliability_symmetric 2029-reliability-symmetric a6ca77091017dc77ace8e1df2b13b25567beee2752af6f9fb186c50b6f7687e9
check_result delivery_reliability_collapse_trial 2031-reliability-collapse-trial 8e048b42a39f8f895b1ee8529ff23c6690587264611fc3b82eb248b0358d6112
python research/evaluations/rtm_carry_delivery_reliability_drift.py --ridge
check_result delivery_reliability_drift_trial 2034-reliability-drift-trial 699b8a2a709ecc3a1a5ac1e3dd255a4747a354177de4af06b72c15aaedba95d1
python research/evaluations/rtm_carry_delivery_surrogate_panel.py
python research/evaluations/rtm_carry_delivery_surrogate_features.py d0ff3f2ec68c6a1668f16cf3c813114f6b2462f1b14fd07709909ba0edbc8e99
test "$(python research/evaluations/rtm_carry_delivery_surrogate_commitment.py)" = "6d8e6d877fb0c1943f589ca02fe1be4594922c6bfef6bb00730e422a2ec971c4"
check_result delivery_surrogate_trial 2048-surrogate-transfer
size_read=b26b1f54f930cdacc6cd03da06fa35054f01e6ad13ade29e4997ab9d21016f3e
check_result transfer_size_trial 2051-size-transfer "$size_read"
check_result transfer_envelope 2052-size-bound "$size_read"
check_result transfer_clock 2053-size-bound "$size_read"
python research/evaluations/rtm_carry_transfer_basis.py "$size_read"
python research/evaluations/rtm_carry_transfer_calibration.py 2cf3d7c91258e60103b8cc911fe86f69fe4463cbaade81b6533741df965f34db
check_result transfer_calibration_trial 2056-size-crossfit e4887cf777c233a1a2c7cefa8289d6b1b5a2609e33ca33196dc502ef867990cc
python research/evaluations/rtm_carry_transfer_expire.py 304a9875bf7cd72806aa1fe99e57b7f47a9a9768085c89940899c3835515ac26
expiration=ca46adedc4dba289979f5c7ca77a78570ade552d8cb3365b84816bb19c3b21f5
check_result transfer_expire_trial 2059-expire-trial "$expiration"
python research/evaluations/rtm_carry_transfer_twins.py
check_result transfer_twins_trial 2061-twins-trial "$expiration"
check_result transfer_decompose 2062-twins-decomposition
python research/evaluations/rtm_carry_transfer_panel.py
python research/evaluations/rtm_carry_transfer_prospective.py acaec09e4ba97f252d169d51a9c08b5404c089d06a6e9327100799eba79fde22
python research/evaluations/rtm_carry_transfer_prospective_frozen.py d13728e89463ef6299d60d8bde0f54d0e2593c25506cacd609ed9aaf9515f567 90157fb51fc26a0d9421f42f912c4b82afb7262e6d6b6cd11b4f0328104441a9
test "$(python research/evaluations/rtm_carry_transfer_prospective_seal.py)" = "c9a71a90f3b6f0b964026f89d38b0f37193a525a85102ea41116fd0c6d03be3b"
check_result transfer_prospective_trial 2077-transfer-trial
python research/evaluations/rtm_carry_online_audit.py
check_result online_compact_trial 2081-compact
check_result online_original 2082-original-readouts
python research/evaluations/rtm_carry_online_partition.py
python research/evaluations/rtm_carry_online_recovery.py
check_result online_recovery_score 2086-recovery ea3fad226f23a4e2296309bfec9407d6431d3c9a1919ab39116188b895475fb8
python research/evaluations/rtm_carry_online_timeline.py
check_result online_adapter_score 2091-adapter 734f9d869a305fc647449e32820080986e7c9ce4285bc0169682d30940cb7d03
python research/evaluations/rtm_carry_online_scale.py 15f5748d93b464d08a5a40b8ae2722412428079d0b8d8ecfec1ec308d4d793eb
check_result online_scale_score 2094-scale ff5631e58ccd12431ff6bcfff2b0fb3d3092e8f6d9bee9c76961b3472ef41e8a
check_result online_bias_score 2097-bias 1d666e7a1d9d6f029101570289f4d2e50717d5bda9828b3d799cdd2713364fae
python research/evaluations/rtm_carry_online_panel.py
python research/evaluations/rtm_carry_online_inputs.py 91ef806e64e7992ebca20a275754f440e15b4dbf48f246b429e4242fc76f5501
python research/evaluations/rtm_carry_online_frozen.py 5d8434d216f9c42d96b33e1eae431a6915b92d7662f7cb3c3cdd1c978af4d3a1 5b7d7c0206d191b96d700c0306604b11db870e6be35db7183525f7370f0a702d
test "$(python research/evaluations/rtm_carry_online_seal.py)" = "293489a26a631234d1bdc8b1e47e6f58d0d89a9afcaffd620e77e46d1490bf22"
check_result online_trial 2115-online-trial
python research/evaluations/rtm_carry_online_envelope.py
check_result online_envelope_score 2118-envelope 4675b1da958407afdca040c5cc7bf830640ebb7a828f2723d05ac5364e37ad74
python research/evaluations/rtm_carry_online_delay.py
python research/evaluations/rtm_carry_online_timing.py c51404599615e8b2091922e5c451280b176cd4b7b122b045713f11f723454057
check_result online_timing_score 2121-timing ec7fce3328e17fe44eb7f823717deae2ec025d263367a63d1b1a8c9001ad6261
python research/evaluations/rtm_carry_online_broadcast.py
check_result online_broadcast_score 2124-broadcast 8bc1652d261938dbc06ee1720d375b15a9cfb0e694753db3ba844172b95831df
python research/evaluations/rtm_carry_online_current_train.py
python research/evaluations/rtm_carry_online_current_inputs.py 73e42be0cfade2c7e2241304c454ecdba9825c09ea9e9921b62a9d2e46e27f23
check_result online_current_score 2128-current b0d08b6e10f1bc0e7015b2e31795204710bc5414bb308570a8209576069717a1
check_result online_current_prefix 2129-prefix b0d08b6e10f1bc0e7015b2e31795204710bc5414bb308570a8209576069717a1
python research/evaluations/rtm_carry_online_current_sparse.py b0d08b6e10f1bc0e7015b2e31795204710bc5414bb308570a8209576069717a1
check_result online_current_sparse_score 2131-sparse fb9a089e5a212cdef6fb2958ac16dab8de40d582f87089c60b7eff183085c613
python research/evaluations/rtm_carry_online_current_states.py
python research/evaluations/rtm_carry_online_current_valid.py 5b9a67a81a1c820de733841a6b1833849687359d31e49b0c36c1fb1550bccd2c b0d08b6e10f1bc0e7015b2e31795204710bc5414bb308570a8209576069717a1
check_result online_current_valid_score 2135-valid 6f9ef3702f9e26c59d00fe42cb3c49491e64497dfe449818a612e502a7a554ce
python research/evaluations/rtm_carry_online_current_constant.py
check_result online_current_constant_score 2138-constant 215106c54b68b5243b96090530441144a9da9f82f3fd64583f4a36a4e25d9d14
python research/evaluations/rtm_carry_online_current_twins.py
check_result online_current_pair_score 2142-pair 01e18051af27c7c9fd00ccfea10ea8290aa7810cb4ffc6d88c6963048781046e
python research/evaluations/rtm_carry_online_current_repair_inputs.py
check_result online_current_repair_score 2145-repair 6042991e8d6b406e4086328eebee3db3ade598c0f693d36ce247993bd7ae78b7
check_result online_current_preserved 2146-preserved 9dfbfac8127b6828074b68ec0ef492a5519f9c5617c17d1d7ab8ab52311973ba
python research/evaluations/rtm_carry_online_current_review_inputs.py
python research/evaluations/rtm_carry_online_current_review_selection.py 12e333a3b9e6ff42be04b6836ce0b610c74d4d6daeed6457a65088b20d12600b
python research/evaluations/rtm_carry_online_current_review_delayed.py d1b26fd48d8c4b5d584f5aae475945cba28c87c91e14a6209c976975dcd9ebdd
check_result online_current_review_score 2149-review 745cd2dee44d09d438d0685e62b5585ff65f5ffbc1558a8921b98a909f7e695f
python research/evaluations/rtm_carry_online_current_utility.py
python research/evaluations/rtm_carry_online_current_utility_delayed.py 9deeb3ced80be630b3dd01928846356dd12b3db118b2c80ba6d01b060fb84ceb
python research/evaluations/rtm_carry_online_current_utility_audit.py 3ad249ac31f0e2b20441cb1c6ebfb5984f87f53bffe0184040a69975c6c59a7b
check_result online_current_utility_score 2154-utility 986436020cf18e66e4e693522b5f47de0b641cc83980665a475f8289843f88df
python research/evaluations/rtm_carry_online_current_verified.py
check_result online_current_verified_score 2157-verified 513532d7169e4c53bee989356b930836872532a2317de89e66f4e25dedface46
python research/evaluations/rtm_carry_online_current_conditional.py
python research/evaluations/rtm_carry_online_current_conditional_delayed.py 61324d74e74b30ee412deeb6637418c52bea603f8ce46ee56c1be16b26ed7922
check_result online_current_conditional_score 2160-conditional 86c1d5432c4f637b4b7d39ba19df3d77f746cff8c88b5aa8b076e4dace9e6621
check_result online_current_anchor_gap 2161-gap 86c1d5432c4f637b4b7d39ba19df3d77f746cff8c88b5aa8b076e4dace9e6621
python research/evaluations/rtm_carry_online_current_anchor_delayed.py f70cbdb18a0fb35da3777d87616ef9c79403e82a82003641954d4017e04464ff
check_result online_current_anchor_score 2163-anchor 191e13f8a9c872f3a6859cf48cc88ce925152c2db6ab7a36458a2ee0ed7a19de
check_result online_current_threshold 2179-threshold 2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21
python research/evaluations/rtm_carry_online_current_threshold_delayed.py ee9cc65b026863595b1792b034ab853cce7f143752a7b6628d6ea241e37dd2c5
check_result online_current_threshold_score 2181-matched ecbab070cbac92005986de5ec8b70e8a0b2381bda62031b541147e835d3c1247
python research/evaluations/rtm_carry_online_current_panel.py
python research/evaluations/rtm_carry_online_current_prefixes.py
python research/evaluations/rtm_carry_online_current_prospective_frozen.py 1a228821f40d110306c1be26ededdb6aa2185af9854aba1a545be4fc19ae1947
python research/evaluations/rtm_carry_online_current_prospective_seal.py
check_result online_current_prospective_trial 2178-trust
python research/evaluations/rtm_carry_online_current_distill_delayed.py 0209ed9a6be2d83e7a3fd58c9909c2035c10f1fca9abccb91e50e6fdd1e64172
check_result online_current_distill_score 2185-tables 97fd86f6272c7ea9975130e14e8b96c47ece25b2c881bbfca367ea89a46fb7a5
python research/evaluations/rtm_carry_online_current_decay.py
check_result online_current_decay_score 2188-decay c79b802324c20eaeea9d34f6ab7cdce8c685776f097b0ad6333958bb66ef24bc
python research/evaluations/rtm_carry_online_current_evidence.py
check_result online_current_evidence_score 2191-evidence 58c0f0c63feef98071ce3da41706cfda21a4965a020d0ed8dd3e8ff7bc6821c5
python research/evaluations/rtm_carry_online_current_postcheck.py
check_result online_current_postcheck_score 2195-postcheck 10b190dabaefcc40bff03d4e3ac15529456e7c0be9cc3abd2ee65b5cf0ea0804
check_result online_current_postcheck_large_score 2197-transfer 3aad58251aebd0179b83ec8252e0919ffc55637f35d598b26f0cd5e03031d081
python research/evaluations/rtm_carry_online_current_scalar.py
check_result online_current_scalar_score 2201-scalar 3f2f8c47c3feef10948a72163c59d1d0c16f2e36e1105fa46c92dfb19e3a442d
python research/evaluations/rtm_carry_online_current_recovery_gate.py
check_result online_current_recovery_gate_score 2205-gate e83c2620b2fa674376a40d8ef9adf40a9c91824a6d1694af98e1ac727e4322c4
check_result online_current_arrival_score 2209-arrival 99eb45bb94c821ed3a75adff19680e327ad448fdc47a7154ea089119b4a20b17
check_result online_current_elapsed_score 2212-elapsed a0eb6871c686a05f510f815923f4166537904ffc4ce70a9d89b00b763366ec89
check_result online_current_matched_age_score 2216-age abc1e3508c43b14e5f042fe49a2a9a7d415f92097e7b0bdc75f72c170cd7fbe1
python research/evaluations/rtm_carry_online_current_direction.py abc1e3508c43b14e5f042fe49a2a9a7d415f92097e7b0bdc75f72c170cd7fbe1
check_result online_current_direction_score 2219-direction e1965f24ba9973c8f75812ec46c0353ebe6fc91301343fa24663c531e55230f5
python research/evaluations/rtm_carry_online_current_asymmetric_freeze.py b0845fab814e05182dcb65a3297c5f1a144e29726723f14185b09036f8bf9037
check_result online_current_asymmetric_score 2223-asymmetric 754cd2c984187ff614e7f04acb729fe56ae84fe36660f6ad60cf07941ef682e8
python research/evaluations/rtm_carry_online_current_weakening.py b0845fab814e05182dcb65a3297c5f1a144e29726723f14185b09036f8bf9037
check_result online_current_weakening_score 2226-weakening 498517697191a8b6ab3915626655f9e595ee1d17f650eeadba9d1a34bbf2767a
check_result online_current_explore_score 2231-explore 87782006cdbc277f37beaae22907b971c8e2bcb14121cb5bb7f44b485e9f21e9
check_result online_current_age_transfer_score 2235-age-transfer 0f3feb95f3a3da11677e2fbe15fdb5398c2d3bab077daf6dcbee152f5dd8404d
python research/evaluations/rtm_carry_online_current_explore_panel.py
python research/evaluations/rtm_carry_online_current_explore_inputs.py
python research/evaluations/rtm_carry_online_current_explore_frozen.py 186f9fc4bd84256527a8399ccbc820af11a1f87ed1dccaff5baa0ec00ab44c4b
python research/evaluations/rtm_carry_online_current_explore_seal.py
check_result online_current_explore_trial 2250-exposure
check_result online_current_explore_parts 2252-parts
check_result online_current_explore_influence 2255-influence
check_result online_current_opportunity 2259-opportunity
check_result online_current_deadline 2262-deadline
check_result online_current_alarms 2265-alarms
python research/evaluations/rtm_carry_online_current_alarm_panel.py
python research/evaluations/rtm_carry_online_current_alarm_inputs.py
python research/evaluations/rtm_carry_online_current_alarm_frozen.py 12fdac53f68e99884acf8a77196c65e1b61b959759c38fe1da0bf51e4285a653
python research/evaluations/rtm_carry_online_current_alarm_seal.py
check_result online_current_alarm_trial 2280-alarms
check_result online_current_alarm_parts 2283-parts
python research/evaluations/rtm_carry_online_current_alarm_crosscheck.py
check_result online_current_matched_alarm 2287-matched-alarms
check_result online_current_deadline_fit_score 2291-deadline 01897a7d372a7203c82e4d000874869bb1d6523c6a8db55b2ea41dcd9b51e046
check_result online_current_random_stop 2294-random-stop
python research/evaluations/rtm_carry_online_current_deadline_inputs.py
check_result online_current_alarm_size_score 2299-alarm-size 6a215776ffad3ef10ed36cde8ffef836d5d0ee8ad6f48c56ecb29d89f107ba5a 83b1418ed79e15ae85d3677c80aa8a4a5ad5459387ecb6eb30974eb48bcb2b3f
check_result online_current_alarm_family_score 2305-alarm-family 84585cd5a5e48b3032524358ecc260e2c9093bffa7da1cc441ebaaad14dfeeb6 338997cd74782b5a3568c6698d4e11f4f2af6d97b9c22b862cce7f034614b1e6
check_result online_current_alarm_fallback 2308-fallback
check_result online_current_alarm_bound 2311-bound
python research/evaluations/rtm_carry_online_current_alarm_change.py
check_result online_current_alarm_change_score 2318-change b3b6ac19819122b409fe606686700e7cc531c1b5f1fcc4d8af2f5fb8450662df 16781635453a9b6b8176efb5b74dcf8961cbff97257589b5c56d468d3e9ea93d 7262f5c058da52c572b6d228367d4aabf075527b2a43ab041021874f1edbf90b 760a99e3237d4a83c168ddbfac389b8c8bccfac0065d6e164a385f72da082cc3
check_result online_current_alarm_override 2320-override b3b6ac19819122b409fe606686700e7cc531c1b5f1fcc4d8af2f5fb8450662df 16781635453a9b6b8176efb5b74dcf8961cbff97257589b5c56d468d3e9ea93d 7262f5c058da52c572b6d228367d4aabf075527b2a43ab041021874f1edbf90b 760a99e3237d4a83c168ddbfac389b8c8bccfac0065d6e164a385f72da082cc3
python research/evaluations/rtm_carry_online_current_alarm_wait.py
check_result online_current_alarm_wait_score 2324-wait
check_result online_current_alarm_sharp_score 2328-sharp 8141ba20ff583183bf6844fdc4faf75732ef46b56999fb62295a7b6069eceaef
check_result online_current_alarm_cross_score 2332-cross 1efffd905629c681ba2bc4910974770caa8aa6caa13ea8ef2f5653717d77029b
check_result online_current_alarm_causes_score 2338-causes fda587f6d7ed25ffc555f674f4a4e7890dfee3f5322b9eb57f3c497f47bf2b4d
check_result online_current_alarm_assignment 2341-assignment
python research/evaluations/rtm_carry_online_current_alarm_resolution.py
check_result online_current_alarm_value_score 2347-value 4694c3355baf3eebbac025328eec0bd8d1a790f52d7fef488003a6d2b3c90c66 6fcadc87701d6f703abd93ac78b6d9d8f4644743b72404b24ba2d0340817c4d3
check_result online_current_alarm_tree_score 2351-tree
python research/evaluations/rtm_carry_online_current_alarm_calibration.py
check_result online_current_alarm_calibration_score 2356-calibration 646655e9ce39fee77eb09b289cec8c57d4b2227074667a3b9ce1a4025693640a
check_result online_current_alarm_simplex_score 2360-simplex
check_result online_current_alarm_cover 2362-cover
python research/evaluations/rtm_carry_online_current_alarm_direction.py
check_result online_current_alarm_signed_score 2368-signed e32b9e0797393a07574f2bb8aea561cb3a6c7cc9a113bbbc4584d09dbc01fb8a
python research/evaluations/rtm_carry_online_current_alarm_rule.py
check_result online_current_alarm_rule_score 2375-rule 70489ee69a085543a1b9f14728fb1ec8796f19fb63e2fd7f43cbd57067473f3d 493a37d2033e2074dc6e7f9c00f332575d3ecedd8a0338c110dd1af51bee43b3
python research/evaluations/rtm_carry_online_current_recall.py
check_result online_current_recall_score 2381-recall
check_result online_current_recall_trial 2397-recall
python research/evaluations/rtm_carry_online_current_recall_audit.py
python research/evaluations/rtm_carry_online_current_rank_checks.py
check_result online_current_rank_score 2408-rank 003cf0cd69404d3bc6ece1d2c614b0d899d4c7fa9f929ba8d8a6e1da2401a39b
python research/evaluations/rtm_carry_online_current_rank_sweep_checks.py
check_result online_current_rank_sweep 2411-sweep
python research/evaluations/rtm_carry_online_current_trust_checks.py
check_result online_current_trust_score 2418-trust 5d43451a5057dcb6f8a720e02ff8d71f7bf83142f9f99b37c948eef98f375687
python research/evaluations/rtm_carry_online_current_trust_port_checks.py
check_result online_current_trust_port_score 2425-transfer f0dff9736c5e642f350bc9f1364e72ddfc5a6df1db53e5ac374ebef050e904f1 a3a3cc92c8d699040bcadecbbc93849b5a04c3c78acf286bf50fcaed92ffadb8 9e562b7fed552a5e8dd41c76c4a58a2583d09c6db59aa07ebf52047c36ade25c
python research/evaluations/rtm_carry_online_current_trust_isotonic_checks.py
check_result online_current_trust_isotonic_score 2432-isotonic 692091a2cc1317ddd2620117a44a38125c0d9ceba085cbe577e1920a129700c6
python research/evaluations/rtm_carry_online_current_trust_allocation_checks.py
check_result online_current_trust_allocation 2436-allocation
python research/evaluations/rtm_carry_online_current_trust_centered_checks.py
check_result online_current_trust_centered_score 2444-centered 6484767f6710b43e48cff41d897606c235bc1d07a0d5b425a0530d2595d2c8d7
python research/evaluations/rtm_carry_online_current_trust_trial_checks.py
check_result online_current_trust_trial 2465-trust
python research/evaluations/rtm_carry_online_current_trust_audit.py
python research/evaluations/rtm_carry_online_current_trust_bounds_checks.py
check_result online_current_trust_bounds 2470-bounds
python research/evaluations/rtm_carry_online_current_trust_revise_checks.py
check_result online_current_trust_revise 2474-revise
check_result online_current_trust_revise_score 2477-revise
python research/evaluations/rtm_carry_online_current_trust_sensitivity_checks.py
check_result online_current_trust_sensitivity 2480-sensitivity
python research/evaluations/rtm_carry_online_current_trust_traces_checks.py
check_result online_current_trust_traces 2484-traces
check_result online_current_trust_traces_score 2486-traces
python research/evaluations/rtm_carry_online_current_trust_joint_checks.py
check_result online_current_trust_joint_score 2494-joint 18c4c457f62a3d2399905ae01346847a66227c431365652f950c67ddd199d05b
python research/evaluations/rtm_carry_online_current_trust_folded_checks.py
check_result online_current_trust_folded_score 2500-folded 4880d71da0f71f46e57f3744334bdec4c5bcb0db0076bc44b808a8335da9a65d ce15fefc307f7fdd08f79cbbf85d9cd83548f6d5d1c52f45dba850efc9b86cb2
python research/evaluations/rtm_carry_online_current_trust_crossfit_checks.py
check_result online_current_trust_crossfit 2505-crossfit
python research/evaluations/rtm_carry_online_current_trust_recovery_gate_checks.py
check_result online_current_trust_recovery_gate 2512-gate d95a31286e87425bb370367daea9e6de79e2c3eac8add25e45b06d8278942960
python research/evaluations/rtm_carry_online_current_trust_monotone_checks.py
check_result online_current_trust_monotone 2518-monotone
python research/evaluations/rtm_carry_online_current_trust_range_checks.py
check_result online_current_trust_range 2524-range
python research/evaluations/rtm_carry_online_current_trust_pooling_checks.py
check_result online_current_trust_pooling 2528-pooling
check_result online_current_trust_pooling_score 2531-pooling 9f0018254b13663c2e415442c90cab2f70c6f167be7f090a5fe71a191b59d730
python research/evaluations/rtm_carry_online_current_pool_trial_checks.py
check_result online_current_pool_trial 2550-pool
python research/evaluations/rtm_carry_online_current_pool_audit.py
python research/evaluations/rtm_carry_online_current_pool_shrink_checks.py
check_result online_current_pool_shrink 2554-shrink
python research/evaluations/rtm_carry_online_current_pool_stability_checks.py
check_result online_current_pool_stability 2557-stability
check_result online_current_pool_stability_score 2560-stability 946486b03712e34bf98ef4909c938ee82c1516782fd3c3ccd12bdead7921084f
python research/evaluations/rtm_carry_online_current_pool_refresh_checks.py
check_result online_current_pool_refresh_score 2568-refresh 73a27ddd2f7d2d00edc2ab6f084914379a015cbcd6b2fd1586771c878cdcb477
python research/evaluations/rtm_carry_online_current_pool_switch_checks.py
check_result online_current_pool_switch 2572-switch 73a27ddd2f7d2d00edc2ab6f084914379a015cbcd6b2fd1586771c878cdcb477
python research/evaluations/rtm_carry_online_current_pool_ceiling_checks.py
check_result online_current_pool_ceiling 2576-ceiling
python research/evaluations/rtm_carry_online_current_pool_residual_checks.py
check_result online_current_pool_residual 2580-residual
check_result online_current_pool_residual_score 2583-residual 5dfe834222339b80cef52eacf2bdfe5b51e658977b8cac83aec8751784719aee
python research/evaluations/rtm_carry_online_current_pool_direction_checks.py
check_result online_current_pool_direction 2587-direction
python research/evaluations/rtm_carry_online_current_pool_uniform_checks.py
check_result online_current_pool_uniform 2590-uniform
check_result online_current_pool_uniform_score 2592-uniform 5a1283a8882c87facc644eb067c7487471f71dfa7953bdf74df32a38fcb9da07
python research/evaluations/rtm_carry_online_current_pool_reply_checks.py
check_result online_current_pool_reply_fit 2598-replies c5cbb80ea55f49998e4cab8ef654d547f3938c11608b56183e65eecaec5f4c79
check_result online_current_pool_reply_score 2600-replies 89cc4ee38658b275342a1163f2cd38479df33ec6855a7eacdc1e42dbb38f3c66
python research/evaluations/rtm_carry_online_current_pool_separate_checks.py
check_result online_current_pool_separate_fit 2604-separate c5cbb80ea55f49998e4cab8ef654d547f3938c11608b56183e65eecaec5f4c79
check_result online_current_pool_separate_score 2607-separate fa3bd8126d3fe2e801b66d5f467b0bc534e1090ab82576b60c8fdbcce4cd8852
python research/evaluations/rtm_carry_online_current_pool_hull_checks.py
check_result online_current_pool_hull 2611-hull 0a2277003db8622fb4f9d6cb6828bd657cfb279263d0891bd1e9899102fa788c
python research/evaluations/rtm_carry_online_current_pool_hull_ablation_checks.py
check_result online_current_pool_hull_ablation 2615-hull_ablation 1eb1eed28022803c246ff24064a22da56db0df3a3b9c38c815a7d74380193ac8
python research/evaluations/rtm_carry_online_current_pool_posterior_checks.py
check_result online_current_pool_posterior_fit 2621-posterior 10780dd49346b9f78df3db8c00f75a53024a9b6e50969a78699ae7df522bcdf2
check_result online_current_pool_posterior_score 2623-posterior a2104a096e9c8af3e0433c03c5d879f559d7dec2fd4c3ec9144231a11f3d021c
python research/evaluations/rtm_carry_online_current_pool_crossed_checks.py
check_result online_current_pool_crossed 2627-crossed 272e5101679f93edfac66021102a3f952303ed62c777c76ddee6c13272a23775
python research/evaluations/rtm_carry_online_current_pool_propagate_checks.py
check_result online_current_pool_propagate_fit 2633-propagate e51f1bdf8ab293cc3bd8db5a6e81fbfc0c61cab49052c8fd271ab302ccb5e8b7
check_result online_current_pool_propagate_score 2635-propagate 6479823628abda626636b73ae6a67a8111d2164eb62a8d30719641f4791125ba
python research/evaluations/rtm_carry_online_current_spread_trial_checks.py
check_result online_current_spread_trial 2654-spread
python research/evaluations/rtm_carry_online_current_spread_audit.py
python research/evaluations/rtm_carry_online_current_spread_project_checks.py
check_result online_current_spread_project 2659-project 5d3e01054e606e1e45c32657989ed46ea739d8d46ce97d73d139eb64fe3301a2
python research/evaluations/rtm_carry_online_current_pool_calibrate_checks.py
check_result online_current_pool_calibrate_fit 2663-calibrate 6479823628abda626636b73ae6a67a8111d2164eb62a8d30719641f4791125ba
check_result online_current_pool_calibrate_score 2666-calibrate c4f8e86365d5d68afe0e86cd3dd81105d169c4103c65e3740bf721bfae7b490d
python research/evaluations/rtm_carry_online_current_pool_interval_checks.py
check_result online_current_pool_interval 2670-interval 2869f316144f3f1d318d04a6167469791571521a06990957a62e53a3f6e65ccf
python research/evaluations/rtm_carry_online_current_spread_fault_checks.py
check_result online_current_spread_fault 2674-fault 5d3e01054e606e1e45c32657989ed46ea739d8d46ce97d73d139eb64fe3301a2
python research/evaluations/rtm_carry_online_current_pool_conflict_checks.py
check_result online_current_pool_conflict 2680-conflict 2dea84aa911a7ff7305ccffb2829ce95bd2a02e2a39c81656815cc15c6c16349
python research/evaluations/rtm_carry_online_current_pool_isotonic_checks.py
check_result online_current_pool_isotonic_fit 2685-isotonic 6479823628abda626636b73ae6a67a8111d2164eb62a8d30719641f4791125ba
check_result online_current_pool_isotonic_score 2688-isotonic a945f1e37fd2a22fa58f4310332d230d6eabc3a2991473abcbf820149f0af878
python research/evaluations/rtm_carry_online_current_spread_strength_checks.py
check_result online_current_spread_strength 2693-strength a945f1e37fd2a22fa58f4310332d230d6eabc3a2991473abcbf820149f0af878
python research/evaluations/rtm_carry_online_current_pool_regimes_checks.py
python research/evaluations/rtm_carry_online_current_pool_regimes.py
python research/evaluations/rtm_carry_online_current_pool_regimes_score_checks.py
check_result online_current_pool_regimes_score 2703-regimes a468de899a2bace1a78fe3b2244f058afab377db2c2e49e9f67fb54e170a4ccb
python research/evaluations/rtm_carry_online_current_pool_conditional_checks.py
check_result online_current_pool_conditional_score 2712-conditional d1d3ea9fe10546c7cfaf81c5b83072e55bc7abd0f791c8cf6b4bc9562f87e2f0
python research/evaluations/rtm_carry_online_current_pool_intercepts_checks.py
check_result online_current_pool_intercepts_score 2720-intercepts 7dc10c9578cd1808baefb64e2ca52a37b432367e4d65ac1ff05f42e74f0af176
python research/evaluations/rtm_carry_online_current_boundary_trial_checks.py
check_result online_current_boundary_trial 2739-boundary
python research/evaluations/rtm_carry_online_current_boundary_audit.py
check_result online_current_boundary_limits 2743-limits
python research/evaluations/rtm_carry_online_current_boundary_limits_checks.py
python research/evaluations/rtm_carry_online_current_boundary_limits_checks.py --compare
python research/evaluations/rtm_carry_online_current_pool_training_average_checks.py
check_result online_current_pool_training_average 2750-average b1b29c6b40f64eeeb76ae5ecac4dac711d94bb2f6bcfa9fb17699fae609d9489
check_result online_current_boundary_average 2755-average
python research/evaluations/rtm_carry_online_current_pool_reference_checks.py
check_result online_current_pool_reference_score 2764-reference af51e394d2396ff14f7a8abf6abe0e399775e69590d6d4f8c30d2d35751df400
check_result online_current_verification_cohorts 2769-verification
python research/evaluations/rtm_carry_online_current_verification_checks.py
check_result online_current_verification_score 2779-verification 88a2fa5189b3a637026a145ca38736a4a47e76c4dcd7bf8ecd95804d62894b66
python research/evaluations/rtm_carry_online_current_pool_regime_paths_checks.py
check_result online_current_pool_regime_paths_score 2788-direction da54b239211a1936fa4db6f50875ee251051b70902a8b45cdfc9a44c0864ad9d de04814bf15ee7d2dbbeaa78fdc7972dcc180bf4d7fccc46d961c2f1f12416b1
python research/evaluations/rtm_carry_online_current_pool_reversion_checks.py
check_result online_current_pool_reversion_score 2796-reversion 3016a7b0b918d596582bfe95725038586dbee6ae702df0adeba48ecb914b646f
python research/evaluations/rtm_carry_online_current_pool_reversion_limit_checks.py
check_result online_current_pool_reversion_limit 2800-limit 63ea82f5d7014c5bdf7be18b4c33d829d2458e968be1bc1a59ad026918598de4
python research/evaluations/rtm_carry_online_current_pool_withhold_checks.py
check_result online_current_pool_withhold_score 2808-withhold b61a4d61d02efefc9349e97e6d511e42adb9a4313026f88949a47490b4cabe38
python research/evaluations/rtm_carry_online_current_pool_withhold_resume_checks.py
check_result online_current_pool_withhold_resume 2812-resume 3d7e20004fc3c5388bad8356dc9ba09fe2742aefb74931342eb00401026298a3
python research/evaluations/rtm_carry_online_current_pool_withhold_release_checks.py
check_result online_current_pool_withhold_release 2816-release 048b69c1423ee8a18d25dd9cd4b656226e915a7de84e8ed6a4502b7b9de69ec7
python research/evaluations/rtm_carry_online_current_pool_withhold_evidence_checks.py
python research/evaluations/rtm_carry_online_current_pool_withhold_evidence_score_checks.py
check_result online_current_pool_withhold_evidence_score 2824-evidence 53e2f39672b7f7ec5ebf0259d26b32f008fec691d68f11847bed1f8bdede3049
python research/evaluations/rtm_carry_online_current_pool_response_write_checks.py
check_result online_current_pool_response_write_score 2834-response-write 0ddd55ed541f040e59e74e68116e893a9f8eea02da88f1e689b3b6a2b89d1ece
python research/evaluations/rtm_carry_online_current_pool_response_write_slopes_checks.py
check_result online_current_pool_response_write_slopes_score 2840-slopes b58a18f0dc58ab65bc81ecf15e9ddc4a113f6bc8967ca5e87f879bd67d674a0f
python research/evaluations/rtm_carry_online_current_pool_response_panel_checks.py
check_result online_current_pool_response_panel_score 2853-response-panel 204fe67ee3e342e207e5478e9f67d6e3964136c38ad358a9e108cab98237e7f9
python research/evaluations/rtm_carry_online_current_pool_response_panel_influence_checks.py
check_result online_current_pool_response_panel_influence 2858-influence 8d19275dfe7d9b17791005f61a82f91b4bad371d18656884c379e219b91979bc
python research/evaluations/rtm_carry_online_current_pool_response_panel_confirmed_checks.py
check_result online_current_pool_response_panel_confirmed 2862-confirmed 8fb80effe25545abcbec89f8e52259546f1d6a4e29a7df0bf04086ee05e50001
python research/evaluations/rtm_carry_online_current_pool_response_panel_skip_checks.py
check_result online_current_pool_response_panel_skip_score 2868-skip dfd06fa6783412c1ceee9e05aeed691a37f1c493f7e83e8c1ff62e2843d34f90 63769047695dae55ffd131661d55c1a958500f0d24a37e8f1d7cb6b71b2b8cb1
python research/evaluations/rtm_carry_online_current_pool_response_transfer_checks.py
check_result online_current_pool_response_transfer_score 2878-transfer a969aacd4dab690970809235c12bd3b524926c487510e04b46e568e520bb9db1 0876bac54666a849e9b179aab0edfabe4b0b39c05206ebe7f26015758a7ca051 be3d86187f6f9a0dbaa2cbc7c45fe8f910b9acb660cbbd03b90de972d9e55143
python research/evaluations/rtm_carry_online_current_pool_response_limits_checks.py
check_result online_current_pool_response_limits 2902-limits cd7314204c1868698f96b2541fbd4dfd3e458a0ce2278e1e76b26a33b52e93a7
python research/evaluations/rtm_carry_online_current_pool_response_shrink_checks.py
check_result online_current_pool_response_shrink 2907-shrink ff5496bf01ce4fa214b543f1846657fd55a1a3776e5af45f8572cfa32129ff7e
python research/evaluations/rtm_carry_online_current_confirmed_trial_checks.py
python research/evaluations/rtm_carry_online_current_confirmed_attenuation_checks.py
check_result online_current_confirmed_trial 2898-confirmed
check_result online_current_confirmed_attenuation_score 2912-attenuation
python research/evaluations/rtm_carry_online_current_confirmed_audit.py
python research/evaluations/rtm_carry_online_current_pool_response_causes_checks.py
check_result online_current_pool_response_causes 2919-causes aa8039b9617300ed4507606dc37b376c38921d506d18500e69243011c7f09699
python research/evaluations/rtm_carry_online_current_confirmed_limits_checks.py
check_result online_current_confirmed_limits 2924-limits e91faf4ffeb42eff6d2cc17b240b2d16f35251e287d5e336f44f1485832d12ef 4ac88bf10e41ba5858058adb15d8ddfc75ae17f0e8c6c0b5198a32495544fecc
python research/evaluations/rtm_carry_online_current_confirmed_agreement_checks.py
check_result online_current_confirmed_agreement 2930-agreement ff5496bf01ce4fa214b543f1846657fd55a1a3776e5af45f8572cfa32129ff7e 4ea7b4bc8ceab7684145c374d92ce5f7df78560c50b24ec80d870f48fb4176cc
python research/evaluations/rtm_carry_online_current_pool_response_agreement_fit_checks.py
check_result online_current_pool_response_agreement_fit 2938-agreement-fit 7391c09c4ef72a20b892323363c2ae4a776ccc997812bb5f248ee78010482283
python research/evaluations/rtm_carry_online_current_pool_response_agreement_capacity_checks.py
check_result online_current_pool_response_agreement_capacity 2944-capacity 78b0ebc621086cf5f974202a51af2f9255d6809a795a407a37d0a2562353a349
python research/evaluations/rtm_carry_online_current_pool_response_reconsider_checks.py
check_result online_current_pool_response_reconsider 2950-reconsider 78b0ebc621086cf5f974202a51af2f9255d6809a795a407a37d0a2562353a349
python research/evaluations/rtm_carry_online_current_pool_response_reconsider_parts_checks.py
check_result online_current_pool_response_reconsider_parts 2955-parts 2d4138dda42ea88afd1ede0f4ae03c32ceb5254398442bc0d5d7ebbf1a5cbeb0
python research/evaluations/rtm_carry_online_current_pool_response_signed_checks.py
check_result online_current_pool_response_signed 2962-signed 2d4138dda42ea88afd1ede0f4ae03c32ceb5254398442bc0d5d7ebbf1a5cbeb0
python research/evaluations/rtm_carry_online_current_pool_response_dispersion_checks.py
check_result online_current_pool_response_dispersion 2968-dispersion 281ab778637d2fc6f5d982f84ececa5e045d6c9e4fc3cecf72feea2f5fb9ab21
python research/evaluations/rtm_carry_online_current_pool_response_paired_cost_checks.py
check_result online_current_pool_response_paired_cost 2975-paired-cost ed5c960d0a366f2144db970bf260a033214666e8bcb691509085fe634d94dd20
python research/evaluations/rtm_carry_online_current_pool_response_routing_bound_checks.py
check_result online_current_pool_response_routing_bound 2980-routing-bound da31df4753ca14d19c1d3e2f6e411291beaf808adcfabe172d117c083f3904cd
python research/evaluations/rtm_carry_online_current_pool_response_deferral_checks.py
check_result online_current_pool_response_deferral 2986-deferral 64775d20d5b4e031d1f2fe10ff30aa1fb4752048a4b27daf4493e74affeec5b9
python research/evaluations/rtm_carry_online_current_pool_response_partial_checks.py
check_result online_current_pool_response_partial 2992-partial de3c26e8d576471c463de257daab0001877a142aa8d56568c61e9d1d21b57415
python research/evaluations/rtm_carry_online_current_pool_response_neutral_checks.py
check_result online_current_pool_response_neutral 3000-neutral 0585785efe1b2d311849728d8815c131cd9e804b713020c00d019947a939977d
python research/evaluations/rtm_carry_online_current_pool_response_neutral_cells_checks.py
check_result online_current_pool_response_neutral_cells 3007-neutral-cells e2fe86d89cd911ae4b9d608d76c959a310c79796915905276823cb961bb775e3
python research/evaluations/rtm_carry_online_current_pool_response_centered_checks.py
check_result online_current_pool_response_centered 3015-centered 0dca124cfec160fdf264cb2ebd02ff23b2d31c00e1d9ed1350af625490188817
python research/evaluations/rtm_carry_online_current_pool_response_extra_checks.py
check_result online_current_pool_response_extra 3022-extra 51f209f6c3661562f05ab75cb49851acd1d8ee0ef19df464ad100c310591de35
python research/evaluations/rtm_carry_online_current_pool_response_nested_checks.py
check_result online_current_pool_response_nested 3030-nested 3b199f36b2a33911a21b9622c9e95f306f49f5729e8e3e0e6ec946bd56f6e56d
python research/evaluations/rtm_carry_online_current_pool_response_projection_checks.py
check_result online_current_pool_response_projection 3037-projection e03a6419b94fab2b8259b78ed0c7d19d76d328abc6b7f655eacc69445b399d33
python research/evaluations/rtm_carry_online_current_pool_response_return_weight_checks.py
check_result online_current_pool_response_return_weight 3043-return-weight 65361c1816b2c72eabfa51e7b970b35091feec398b50fe07c962f8f7766611fe
python research/evaluations/rtm_carry_online_current_pool_response_opportunity_checks.py
check_result online_current_pool_response_opportunity 3050-opportunity 9e521492ebfe54ddef3f8ad1360917687350f8014b28061c85c8fc0990c8b7be
python research/evaluations/rtm_carry_online_current_pool_response_early_score_checks.py
check_result online_current_pool_response_early_score 3058-early-score 59bef405c6cf6fbd04f3cdd0a8258539dabd4243f6881bbf8864f92f0895d244 4d60210bf3d008e14b9c501feac90ba272fbdfda30278f2f556b3e6a9592c6fc 67e86780a3fd462db9778945446fffefecd74be3ad3a6b41f8bb89bdc2ef85c5 0b4b3c44535165df51ab073c1ca0e5572a93758d0b09f6329d052daff73825f8
python research/evaluations/rtm_carry_online_current_pool_response_early_refit_checks.py
check_result online_current_pool_response_early_refit 3066-early-refit 896f4365e0ac7b4e57b02c7bad7dc2c1f32a7c72d96416ad66d3151fd2e2f75e
python research/evaluations/rtm_carry_online_current_increment_trial_checks.py
check_result online_current_increment_trial 3086-increment
python research/evaluations/rtm_carry_online_current_increment_audit.py
python research/evaluations/rtm_carry_online_current_increment_variance_checks.py
check_result online_current_increment_variance 3092-variance 721b4463dbe4eff8863b5b677336ea6b7d7d35f6bc71a9d30f9846c1ead320fe
python research/evaluations/rtm_carry_online_current_increment_timing_checks.py
check_result online_current_increment_timing 3098-timing 721b4463dbe4eff8863b5b677336ea6b7d7d35f6bc71a9d30f9846c1ead320fe
python research/evaluations/rtm_carry_online_current_increment_delay_checks.py
check_result online_current_increment_delay 3104-delay 9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579
check_result online_current_increment_bounds 3110-bounds afaaac904efac73eb34228e10b4a3906c6ec59683e15cf8d0f5489292339509b
python research/evaluations/rtm_carry_online_current_increment_bounds_checks.py
check_result online_current_increment_strength 3116-strength c6d521cd8676050194db69f44b2c79de054e9341880d614ec7f0e80c5d8803d7
python research/evaluations/rtm_carry_online_current_increment_strength_checks.py
python research/evaluations/rtm_carry_online_current_increment_table_checks.py
check_result online_current_increment_table 3121-table 59e519e9a9cf4efabca41eeaacef8f37807fc494ffa1e8ce3eece06c78cba94d
check_result online_current_increment_table_score 3124-table-score 4ce6c57de9c64165707198f2cf8a8131ce820e47fe6d0a0d90a7c8435d696a87 9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579
check_result online_current_increment_robust 3129-robust 4ce6c57de9c64165707198f2cf8a8131ce820e47fe6d0a0d90a7c8435d696a87
check_result online_current_increment_robust_score 3132-robust-score 8d62bc5544aab6a57f8832d4af1673de6cbb3746542f6be105d815ab428f8aee c141b3fb89bce5d665c63a2c2c926f6f8fdc892c415558d8975e9910e9cda4c0 509d2bc230d4d035603eb9f1ab3403bf75fe342c2ceef56ed1b005a377180421
python research/evaluations/rtm_carry_online_current_increment_robust_checks.py
python research/evaluations/rtm_carry_online_current_increment_retain_checks.py
check_result online_current_increment_retain 3137-retain 4ce6c57de9c64165707198f2cf8a8131ce820e47fe6d0a0d90a7c8435d696a87
check_result online_current_increment_retain_score 3140-retain-score 982597cab8b0a26ddade62369017df89a6de3f3af64d1c3995085133b18e8aea 9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579
check_result online_current_increment_retain_folds 3146-retain-folds 342e1f478cfba96be92c554a065528c1c677bdee135779c5867a8998f1ee9262
python research/evaluations/rtm_carry_online_current_increment_retain_folds_checks.py
python research/evaluations/rtm_carry_online_current_increment_signed_checks.py
check_result online_current_increment_signed 3151-signed 6f7d71624f4f67d1bdd83d1fbf8ef70a5845a7e298dec47f7f19f0123662c4fc
check_result online_current_increment_signed_score 3154-signed-score 0d423834e759b16873a9da7c3541e380231a3b3724e1d4295e2831deb1c7b011 9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579
python research/evaluations/rtm_carry_online_current_increment_agree_checks.py
check_result online_current_increment_agree 3162-agree f54c2bf97dadd8d8b71cbcb6274a850e7c21f0b503819776e062432974aa36cf
python research/evaluations/rtm_carry_online_current_second_panel.py
python research/evaluations/rtm_carry_online_current_second_checks.py
check_result online_current_second_score 3170-second-score d2d286bc14017777571b185f1b176b3c18fb60086f82c6963d479b81b6bb500d 9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579
python research/evaluations/rtm_carry_online_current_second_archive.py 2397 2465 2550 2654 2739
check_result online_current_second_replication 3178-second-replication 62d66075edd08cdd7eba6fed753690930aab79ddd60ca21abd7b8b53b7758e87 fcb24d626ad1dd2dc3a8b9c68c36e79c6afae736498e8bf7657bf3e75f685162 10940ec64b88adf6e7f3821bfd3b7c4851dff9d842cc0a8672a747c0ec17d5ab d8d45c67acde8b21b0f0e4b8dde8463d0feba393b98b60d7318e157109db3acc b0ed716ce423680536cdb50ce5a9f7f56efef7a2bbbfa266f5cd8a9d4beacc31 6164a910a2ba1c50d36fc500e70938742f6aa992ab9cac3797df4f07eb89846b
python research/evaluations/rtm_carry_online_current_second_replication_checks.py
python research/evaluations/rtm_carry_online_current_second_receipt.py 2397 2465 2550 2654 2739 3086
# Qwen 0.8B로 내부 점수까지 다시 만들 때만 다음 줄을 실행한다.
# python research/evaluations/rtm_carry_online_current_second_rank.py "$QWEN_08"
check_result online_current_second_transfer 3186-second-transfer 0007c352f3c08abd864dac87957343faf6df8e8cb5977b4a2a3aee86af2cbc70
python research/evaluations/rtm_carry_online_current_second_transfer_checks.py
python research/evaluations/rtm_carry_online_current_second_train.py
# Qwen 0.8B로 훈련과 판독을 다시 할 때만 다음 줄을 실행한다.
# python research/evaluations/rtm_carry_online_current_second_fit.py "$QWEN_08"
check_result online_current_second_refit 3194-second-refit 24695dc98fd5a152d6af66207054a82f8110198a038a2dc1afc044cc009020e7
python research/evaluations/rtm_carry_online_current_second_refit_checks.py
check_result online_current_second_allocation 3202-second-allocation 24695dc98fd5a152d6af66207054a82f8110198a038a2dc1afc044cc009020e7
python research/evaluations/rtm_carry_online_current_second_allocation_checks.py
# Qwen 0.8B로 배정 학습과 판독을 다시 할 때만 다음 줄을 실행한다.
# python research/evaluations/rtm_carry_online_current_second_compete.py "$QWEN_08"
check_result online_current_second_competition 3210-second-competition 09b2e9e6623d525538f6524c630ed98ab07b7f1e8b8bba09062f6862fb329211
python research/evaluations/rtm_carry_online_current_second_competition_checks.py
python research/evaluations/rtm_carry_online_current_second_loss.py
check_result online_current_second_exhaustive 3218-second-exhaustive 26f1b3da040a524f5513425be39a5117ec81700e3841dd8da0d2dcad7010150d
python research/evaluations/rtm_carry_online_current_second_exhaustive_checks.py
# Qwen 0.8B의 조건부 실행 시간을 다시 재려면 다음 줄을 실행한다.
# python research/evaluations/rtm_carry_online_current_second_skip.py "$QWEN_08"
check_result online_current_second_bounded 3226-second-bounded 26f1b3da040a524f5513425be39a5117ec81700e3841dd8da0d2dcad7010150d 2416a36aee0c9512b83afa1410165f8327dd22fa2abcad10eb3be6e6286b45ff
python research/evaluations/rtm_carry_online_current_second_bounded_checks.py
python research/evaluations/rtm_carry_online_current_second_trial_checks.py
# 이전 시험을 모델부터 다시 재현하는 선택 명령
# python research/evaluations/rtm_carry_online_current_second_prospective_replay.py "$QWEN_08"
python research/evaluations/rtm_carry_online_current_second_seal.py
python research/evaluations/rtm_carry_online_budget_transfer.py
python research/evaluations/rtm_carry_online_budget_backbones_checks.py
# 원본 가중치에서 세 백본을 다시 계산할 때만 아래 세 줄을 별도 출력 경로로 실행한다.
p=research/evaluations/rtm_carry_online_budget
lock=92ad1b7d26eb4ec4f216efcb93cb90557ed8030128b0482ce887e360705e2bfd
# python ${p}_transfer.py "$QWEN_2B" 2B "$work/3248.npz" "$lock"
# python ${p}_transfer.py "$OLMO_1B" olmo-1b "$work/3249.npz" "$lock"
# HF_DEACTIVATE_ASYNC_LOAD=1 python ${p}_mmap.py "$GEMMA_E2B" gemma-e2b "$work/3250.npz" "$lock"
check_result online_budget_precision 3252-budget-precision
check_result online_current_second_trial 3246-second-trial
python research/evaluations/rtm_carry_online_current_second_trial_checks.py
python research/evaluations/rtm_carry_online_budget_audit.py
check_result online_budget_backbones 3254-budget-comparison
python research/evaluations/rtm_carry_online_budget_backbones_checks.py
check_result online_budget_reliance 3262-reliance
check_result online_budget_history 3268-history
python research/evaluations/rtm_carry_online_budget_replies.py "$work/3270-replies.npz"
cmp "$work/3270-replies.npz" research/results/rtm-autoresearch-3270-replies.npz
check_result online_budget_direction 3276-direction
python research/evaluations/rtm_carry_online_budget_direction_checks.py
check_result online_budget_request 3284-request
# 저장된 가중치를 사용한다. Qwen 0.8B가 있을 때 훈련을 재현하려면 아래 두 줄도 실행한다.
# python research/evaluations/rtm_carry_online_budget_trust.py "$QWEN_08" "$work/3293-trust.npz"
# cmp "$work/3293-trust.npz" research/results/rtm-autoresearch-3293-trust.npz
check_result online_budget_trust_score 3296-trust-score
python research/evaluations/rtm_carry_online_budget_trust_checks.py
check_result online_budget_individual 3304-individual
# 새 시점의 판독을 직접 재현할 경우 아래 두 줄도 실행한다.
# python research/evaluations/rtm_carry_online_budget_update.py "$QWEN_08" "$work/3309-update.npz"
# cmp "$work/3309-update.npz" research/results/rtm-autoresearch-3309-update.npz
check_result online_budget_refresh 3312-refresh
python research/evaluations/rtm_carry_online_budget_refresh_checks.py
# 다섯 순서를 다시 학습하려면 새 디렉터리를 사용한다.
# repeats=$(mktemp -d)
# python research/evaluations/rtm_carry_online_budget_orders.py "$QWEN_08" "$repeats"
# for n in 3315 3316 3317 3318 3319
# do
#   cmp "$repeats/rtm-autoresearch-$n-order.npz" "research/results/rtm-autoresearch-$n-order.npz"
# done
check_result online_budget_order_score 3324-orders
python research/evaluations/rtm_carry_online_budget_order_checks.py
# 실제 사용 기간으로 학습한 가중치를 재현하려면 아래 두 줄도 실행한다.
# python research/evaluations/rtm_carry_online_budget_interval.py "$QWEN_08" "$work/3333-interval.npz"
# cmp "$work/3333-interval.npz" research/results/rtm-autoresearch-3333-interval.npz
check_result online_budget_interval_score 3336-interval-score
check_result online_budget_frontier 3344-frontier
check_result online_budget_certificate 3352-certificate
python research/evaluations/rtm_carry_online_budget_certificate_checks.py
check_result online_budget_return 3360-return
# 원인 추정치 검증의 다섯 학습을 재현할 경우 새 디렉터리를 쓴다.
# folder=$(mktemp -d)
# python research/evaluations/rtm_carry_online_budget_cause.py "$QWEN_08" "$folder"
# for f in "$folder"/*.npz
# do
#   cmp "$f" "research/results/$(basename "$f")"
# done
check_result online_budget_cause_score 3372-cause-score
python research/evaluations/rtm_carry_online_budget_cause_checks.py
check_result online_budget_ensemble 3380-ensemble
# 같은 평가 입력으로 다섯 순서의 훈련을 재현할 수 있다.
# folder=$(mktemp -d)
# python research/evaluations/rtm_carry_online_budget_downside.py "$QWEN_08" "$folder"
# for f in "$folder"/*.npz
# do
#   cmp "$f" "research/results/$(basename "$f")"
# done
check_result online_budget_downside_score 3392-downside-score
python research/evaluations/rtm_carry_online_budget_downside_checks.py
check_result online_budget_rate 3392-rates
check_result online_budget_joint 3400-joint
check_result online_budget_veto 3408-veto
# R3411~3415를 다시 훈련할 때는 새 폴더를 지정한다.
# folder=$(mktemp -d)
# python research/evaluations/rtm_carry_online_budget_netloss.py "$QWEN_08" "$folder"
# for f in "$folder"/*.npz
# do
#   cmp "$f" "research/results/$(basename "$f")"
# done
check_result online_budget_netloss_score 3420-netloss-score
python research/evaluations/rtm_carry_online_budget_netloss_checks.py
check_result online_budget_increment 3428-increment
python research/evaluations/rtm_carry_online_budget_increment_checks.py
check_result online_budget_exchange 3436-exchange
python research/evaluations/rtm_carry_online_budget_exchange_checks.py
python research/evaluations/rtm_carry_online_budget_replay.py
python research/evaluations/rtm_carry_online_budget_seal.py
check_result online_budget_trial 3456-trust-trial
python research/evaluations/rtm_carry_online_budget_trial_checks.py
check_result online_budget_matched 3464-matched
# 같은 시점과 입력 수로 원인 확률 세 항목만 바꾸는 실험
# python research/evaluations/rtm_carry_online_budget_centroid.py "$QWEN_08"
check_result online_budget_centroid_score 3472-centroid-score
check_result online_budget_split 3480-reliance-split
check_result online_budget_deletion 3488-deletion
check_result online_budget_impact 3496-impact
check_result online_budget_attenuation 3504-attenuation
check_result online_budget_alignment 3512-alignment
python research/evaluations/rtm_carry_online_budget_rewrite_checks.py
check_result online_budget_rewrite_score 3524-rewrite-score
python research/evaluations/rtm_carry_online_budget_factor_checks.py
check_result online_budget_factor_score 3552-factor-score
check_result online_budget_selective 3560-selective
check_result online_budget_conflict 3568-conflict
python research/evaluations/rtm_carry_online_budget_conflict_checks.py
check_result online_budget_partition 3576-partition
check_result online_budget_calibration 3582-calibration
check_result online_budget_calibration_score 3588-calibration-score
check_result online_budget_component_score 3608-component-score
python research/evaluations/rtm_carry_online_budget_replication_predict.py
python research/evaluations/rtm_carry_online_budget_deviation_score.py --check
check_result online_budget_deviation_score 3700-deviation-score
python research/evaluations/rtm_carry_online_budget_deviation_scale.py --check
check_result online_budget_deviation_scale 3712-deviation-scale
python research/evaluations/rtm_carry_online_budget_port_score.py --check
check_result online_budget_port_score 3540-port-score
python research/evaluations/rtm_carry_online_budget_accumulated_score.py --check
check_result online_budget_accumulated_score 3732-accumulated-score
python research/evaluations/rtm_carry_online_budget_reachability.py --check
check_result online_budget_reachability 3744-reachability
check_result online_budget_persistence 3756-persistence
python research/evaluations/rtm_carry_online_budget_replication_seal.py
check_result online_budget_replication_trial 3664-replication
python research/evaluations/rtm_carry_online_budget_replication_checks.py --actual
check_result online_budget_replication_hold 3672-replication-hold
check_result online_budget_replication_attribution 3680-replication-attribution
check_result online_budget_attribution_null 3680-attribution-null
python research/evaluations/rtm_carry_online_budget_two_rates_score.py --check
check_result online_budget_two_rates_score 3776-two-rates-score
check_result online_budget_recovery_bound 3788-recovery-bound
python research/evaluations/rtm_carry_online_budget_fallback_score.py --check
check_result online_budget_fallback_score 3808-fallback-score
python research/evaluations/rtm_carry_online_budget_shared_fallback.py --check
check_result online_budget_shared_fallback 3820-shared-fallback
check_result online_budget_fallback_orders 3828-fallback-orders
check_result online_budget_direction_fit 3836-direction-fit
check_result online_budget_protected_fit 3868-protected-fit
python research/evaluations/rtm_carry_online_budget_direction_reader_score.py --check
check_result online_budget_direction_reader_score 3856-direction-reader-score
check_result online_budget_trial_minimum 3880-trial-minimum
check_result online_budget_cross_fit 3881-cross-fit
python research/evaluations/rtm_carry_online_budget_correction_score.py --check
check_result online_budget_correction_score 3904-correction-score
python research/evaluations/rtm_carry_online_budget_common_blend.py --check
check_result online_budget_common_blend 3912-common-blend
check_result online_budget_history_swap 3924-history-swap
python research/evaluations/rtm_carry_online_budget_centered_correction_score.py --check
check_result online_budget_centered_correction_score 3944-centered-score
python research/evaluations/rtm_carry_online_budget_centered_export.py "$work/3945-centered-input.npz"
cmp "$work/3945-centered-input.npz" research/results/rtm-autoresearch-3945-centered-input.npz
python research/evaluations/rtm_carry_online_budget_crossed_writes.py --check
python research/evaluations/rtm_carry_online_budget_crossed_writes_score.py --check
check_result online_budget_crossed_writes_score 3972-crossed-writes
check_result online_budget_nonlinear_swap 3984-nonlinear-swap
python research/evaluations/rtm_carry_online_budget_both_writes.py --check
python research/evaluations/rtm_carry_online_budget_both_writes_score.py --check
check_result online_budget_both_writes_score 4004-both-writes
python research/evaluations/rtm_carry_online_budget_confirm_sign.py --check
check_result online_budget_confirm_sign 4020-confirm-sign
check_result online_budget_sign_bound 4032-sign-bound
python research/evaluations/rtm_carry_online_budget_centered_port_score.py --check
check_result online_budget_centered_port_score 3960-centered-port
python research/evaluations/rtm_carry_online_budget_contrast_audit.py 3960
python research/evaluations/rtm_carry_online_budget_learn_sign.py --check
python research/evaluations/rtm_carry_online_budget_learn_sign_score.py --check
check_result online_budget_learn_sign_score 4052-learn-sign
python research/evaluations/rtm_carry_online_budget_contrast_audit.py 4052
check_result online_budget_opportunity 4064-opportunity
check_result online_budget_frozen_budget_audit 4119-budget-audit
check_result online_budget_deferred_read 4144-deferred-read
python research/evaluations/rtm_carry_online_budget_exposure.py --check
python research/evaluations/rtm_carry_online_budget_exposure_score.py --check
check_result online_budget_exposure_score 4164-exposure-score
python -c 'import rtm_carry_online_budget_contrast_audit as audit; assert max(audit.audit("4164-exposure-score",72)) < 2e-15'
check_result online_budget_reward_factor_score 4184-factor-10 10
check_result online_budget_reward_factor_score 4192-factor-01 01
check_result online_budget_reward_factor_joint 4200-reward-factor
python research/evaluations/rtm_carry_online_budget_untied.py --check
check_result online_budget_untied_score 4224-untied
check_result online_budget_frozen_trial 4124-frozen-trial
check_result online_budget_clock_score 4136-clock-score
python research/evaluations/rtm_carry_online_budget_pulse.py --check
python research/evaluations/rtm_carry_online_budget_pulse_score.py --check
check_result online_budget_pulse_score 4244-pulse
python research/evaluations/rtm_carry_online_budget_retreat.py --check
check_result online_budget_retreat_score 4264-retreat
python research/evaluations/rtm_carry_online_budget_reversal_trace.py --check
check_result online_budget_reversal_trace 4276-reversal-trace
check_result online_budget_trace_control 4308-trace-control
python research/evaluations/rtm_carry_online_budget_trace_mixture.py --check
python research/evaluations/rtm_carry_online_budget_trace_mixture_score.py --check
check_result online_budget_trace_mixture_score 4296-trace-mixture
python research/evaluations/rtm_carry_online_budget_trace_release.py --check
python research/evaluations/rtm_carry_online_budget_trace_release_score.py --check
check_result online_budget_trace_release_score 4328-trace-release
python research/evaluations/rtm_carry_online_budget_posterior_certificate.py --check
check_result online_budget_posterior_certificate 4364-posterior-certificate
python research/evaluations/rtm_carry_online_budget_posterior_pair.py --check
python research/evaluations/rtm_carry_online_budget_posterior_pair_score.py --check
check_result online_budget_posterior_pair_score 4352-posterior-pair
python research/evaluations/rtm_carry_online_budget_posterior_selective.py --check
python research/evaluations/rtm_carry_online_budget_posterior_selective_score.py --check
check_result online_budget_posterior_selective_score 4388-posterior-selective
python research/evaluations/rtm_carry_online_budget_posterior_exchange.py --check
check_result online_budget_posterior_exchange 4400-posterior-exchange
python research/evaluations/rtm_carry_online_budget_posterior_projected.py --check
python research/evaluations/rtm_carry_online_budget_posterior_projected_score.py --check
check_result online_budget_posterior_projected_score 4424-posterior-projected
python research/evaluations/rtm_carry_online_budget_posterior_permutation.py --check
check_result online_budget_posterior_permutation 4436-posterior-permutation
python research/evaluations/rtm_carry_online_budget_posterior_route.py --check
check_result online_budget_posterior_route 4452-posterior-route
python research/evaluations/rtm_carry_online_budget_posterior_routed.py --check
python research/evaluations/rtm_carry_online_budget_posterior_routed_score.py --check
check_result online_budget_posterior_routed_score 4476-posterior-routed
check_result online_budget_short_falsify 4531-short-falsify
check_result online_budget_short_ceiling 4565-ceiling-fixture --check
python research/evaluations/rtm_carry_online_budget_posterior_innovation.py --check
python research/evaluations/rtm_carry_online_budget_posterior_innovation_score.py --check
check_result online_budget_posterior_innovation_score 4564-posterior-innovation
check_result online_budget_initial_limits 4577-initial-limits
check_result online_budget_initial_limit_score 4592-initial-limit-score
python research/evaluations/rtm_carry_online_budget_initial_release.py --check
python research/evaluations/rtm_carry_online_budget_initial_release_score.py --check
check_result online_budget_initial_release_score 4616-initial-release
python research/evaluations/rtm_carry_online_budget_short_joint.py --check
check_result online_budget_short_joint 4629-short-joint
python research/evaluations/rtm_carry_online_budget_short_score.py
check_result online_budget_short_trial 4540-short-trial
check_result online_budget_short_ceiling 4576-short-ceiling
python research/evaluations/rtm_carry_online_budget_short_limits.py check
check_result online_budget_short_limits 4628-short-limits report
python research/evaluations/rtm_carry_online_budget_short_rematch.py --check
check_result online_budget_short_rematch 4684-short-rematch
python research/evaluations/rtm_carry_online_budget_verified_write.py check
python research/evaluations/rtm_carry_online_budget_verified_score.py --check
check_result online_budget_verified_score 4664-verified-score
python research/evaluations/rtm_carry_online_budget_verified_blend.py --check
check_result online_budget_verified_blend 4676-verified-blend
check_result online_budget_short_cases 4685-short-cases
python research/evaluations/rtm_carry_online_budget_verified_return.py --check
check_result online_budget_verified_return 4700-verified-return
python research/evaluations/rtm_carry_online_budget_arrival_hold.py --check
check_result online_budget_arrival_hold 4720-arrival-hold
check_result online_budget_recovery_gate_bound 4753-recovery-bound
check_result online_budget_override_range 4754-override-range
check_result online_budget_signed_withdrawal 4768-signed-withdrawal
python research/evaluations/rtm_carry_online_budget_recovery_fit.py check
python research/evaluations/rtm_carry_online_budget_recovery_score.py --check
check_result online_budget_recovery_score 4752-recovery-score
check_result online_budget_disagreement 4784-disagreement
check_result online_budget_monotone_bound 4785-monotone-bound
check_result online_budget_reply_value_score 4816-reply-value
check_result online_budget_reply_odds 4832-reply-odds
python research/evaluations/rtm_carry_online_budget_evidence_fit.py check
python research/evaluations/rtm_carry_online_budget_evidence_score.py --check
check_result online_budget_evidence_score 4812-evidence-score
python research/evaluations/rtm_carry_online_budget_short_value.py 0 1 2 3 --folder "$work"
for i in 4833 4834 4835 4836
do
  cmp "$work/rtm-autoresearch-$i-short-value.npz" "research/results/rtm-autoresearch-$i-short-value.npz"
done
check_result online_budget_short_odds 4852-short-odds
check_result online_budget_odds_replay 4908-clock-replay
check_result online_budget_corroboration 4936-corroboration
check_result online_budget_odds_clock_audit 4937-clock-audit
check_result online_budget_trust_envelope 4938-trust-envelope
check_result online_budget_rollback_window 4939-rollback-window
check_result online_budget_correction_archive 4940-archive-comparisons
check_result online_budget_correction_stack 4960-mixture-score
check_result online_budget_guard_directions 4961-guard-directions
check_result online_budget_fault_gate 4962-fault-gate
check_result online_budget_guard_repeats 4963-guard-repeats
check_result online_budget_duration_checks 4968-duration-checks
check_result online_budget_duration_score 4968-duration-score
check_result online_budget_duration_repeats 4968-duration-repeats
check_result online_budget_clock_head_score 4973-clock-score
check_result online_budget_odds_trial 4920-odds-trial
check_result online_budget_correction_only 4955-correction-trial
check_result online_budget_joint_results 4955-joint-check
check_result online_budget_absolute_brier 4955-absolute-brier
check_result online_budget_clock_split 4978-split-score
check_result online_budget_split_bound 4979-split-bound
check_result online_budget_split_game 4980-split-game
check_result online_budget_coordinate_game 4985-coordinate-game
check_result online_budget_coordinate_checks 4985-coordinate-checks
check_result online_budget_ordinary_checks 4853-ordinary-checks
check_result online_budget_later_game 4990-later-game
check_result online_budget_later_components 4991-later-components
check_result online_budget_transfer_duration 4995-transfer-duration-checks
check_result online_budget_transfer_game 5000-transfer-game
check_result online_budget_fixed_head 5001-fixed-head
check_result online_budget_anchor_read 5002-anchor-fit --fit
check_result online_budget_anchor_read 5002-anchor-score
check_result online_budget_constant_imitation 5003-imitation-fit --fit
check_result online_budget_constant_imitation 5003-imitation-score
check_result online_budget_joint_bound 5004-joint-bound
check_result online_budget_shared_conflict 5005-shared-conflict
check_result online_budget_agreement_game 5014-sign-bound
check_result online_budget_agreement_transfer 5015-agreement-transfer
check_result online_budget_paired_guards 5017-paired-guards
check_result online_budget_paired_replay 5018-paired-replay
check_result online_budget_fixed_ceiling 5019-fixed-ceiling
check_result online_budget_finite_step 5016-finite-step
check_result online_budget_causal_ceiling 5028-causal-ceiling
check_result online_budget_magnitude_ceiling 5037-magnitude-ceiling
check_result online_budget_branch_step 5038-branch-step
check_result online_budget_branch_replay 5039-branch-replay
check_result online_budget_gate_moments 5048-gate-audit
check_result online_budget_gate_fit 5049-gate-fit
check_result online_budget_gate_replay 5050-gate-replay
check_result online_budget_gate_worst 5052-gate-worst
check_result online_budget_gate_phase 5053-gate-phase
check_result online_budget_gate_switch 5054-gate-switch
check_result online_budget_gate_wait 5055-gate-wait
check_result online_budget_gate_conditional 5056-gate-conditional
check_result online_budget_gate_envelope 5125-gate-envelope
check_result online_budget_gate_local 5126-gate-local
check_result online_budget_gate_mix 5127-gate-mix
check_result online_budget_gate_oracle 5128-gate-oracle
check_result online_budget_gate_hold 5129-gate-hold
check_result online_budget_gate_replace_score 5134-gate-replacement
check_result online_budget_wait_trial 5124-wait-trial
check_result online_budget_gate_absolute 5136-gate-absolute
check_result online_budget_gate_strength 5135-gate-strength
check_result online_budget_gate_damping 5137-gate-damping
check_result online_budget_gate_conditionalgrid 5138-gate-conditionalgrid
check_result online_budget_gate_continuous 5139-gate-continuous
check_result online_budget_gate_archive 5144-gate-archive
check_result online_budget_gate_basis 5145-gate-basis
check_result online_budget_gate_phasefit 5146-gate-phasefit
check_result online_budget_gate_alignment 5147-gate-alignment
check_result online_budget_gate_combined 5148-gate-combined
check_result online_budget_gate_pairedfit 5149-gate-pairedfit
check_result online_budget_gate_capacity 5150-gate-capacity
check_result online_budget_gate_witness 5151-gate-witness
check_result online_budget_gate_agreement 5152-gate-agreement
check_result online_budget_gate_extended 5153-gate-extended
check_result online_budget_gate_jointsign 5154-gate-jointsign
check_result online_budget_gate_ternary 5155-gate-ternary
check_result online_budget_gate_ternaryfit 5156-gate-ternaryfit
check_result online_budget_gate_pooled 5157-gate-pooled
check_result online_budget_gate_rotate 5158-gate-rotate
check_result online_budget_gate_confidence 5159-gate-confidence
check_result online_budget_gate_timing 5160-gate-timing
check_result online_budget_gate_coupled 5161-gate-coupled
check_result online_budget_gate_elapsed 5162-gate-elapsed --folder "$work/elapsed5162"
check_result online_budget_gate_clockfit 5163-gate-clockfit --folder "$work/elapsed5162"
check_result online_budget_gate_clockswap 5164-gate-clockswap --folder "$work/elapsed5162"
check_result online_budget_gate_notime 5165-gate-notime --folder "$work/elapsed5162"
check_result online_budget_gate_clockbound 5166-gate-clockbound --folder "$work/elapsed5162"
check_result online_budget_gate_margins 5167-gate-margins --folder "$work/elapsed5162"
check_result online_budget_gate_transferfit 5168-gate-transferfit --folder "$work/elapsed5162"
check_result online_budget_gate_support 5169-gate-support --folder "$work/elapsed5162"
check_result online_budget_gate_crossfit 5170-gate-crossfit --folder "$work/elapsed5162"
check_result online_budget_gate_crosscheck 5170-gate-crosscheck --folder "$work/elapsed5162"
check_result online_budget_gate_fraction 5171-gate-fraction --folder "$work/elapsed5162"
check_result online_budget_gate_override 5172-gate-override --folder "$work/elapsed5162"
check_result online_budget_gate_splitselect 5173-gate-splitselect --folder "$work/elapsed5162"
check_result online_budget_gate_repeatgap 5174-gate-repeatgap --folder "$work/elapsed5162"
check_result online_budget_gate_intersection 5175-gate-intersection --folder "$work/elapsed5162"
check_result online_budget_gate_poolphase 5176-gate-poolphase --folder "$work/elapsed5162"
check_result online_budget_gate_reinforcement 5177-gate-reinforcement --folder "$work/elapsed5162"
check_result online_budget_gate_timingbound 5178-gate-timingbound
check_result online_budget_gate_linkswap 5179-gate-linkswap --folder "$work/elapsed5162"
check_result online_budget_gate_twostage 5180-gate-twostage --folder "$work/elapsed5162"
check_result online_budget_gate_protected 5181-gate-protected --folder "$work/elapsed5162"
check_result online_budget_gate_guardpool 5182-gate-guardpool --folder "$work/elapsed5162"
# R5183 requires clarabel==0.11.1 in addition to SciPy.
check_result online_budget_gate_coneverify 5183-gate-coneverify --folder "$work/elapsed5162"
check_result online_budget_gate_conetransfer 5184-gate-conetransfer --folder "$work/elapsed5162"
check_result online_budget_gate_phaseablation 5185-gate-phaseablation --folder "$work/elapsed5162"
check_result online_budget_gate_maskfit 5186-gate-maskfit --folder "$work/elapsed5162"
check_result online_budget_gate_rescore 5187-gate-rescore --folder "$work/elapsed5162"
check_result online_budget_gate_fallback 5188-gate-fallback --folder "$work/elapsed5162"
check_result online_budget_gate_raybound 5189-gate-raybound
check_result online_budget_gate_phasebound 5190-gate-phasebound --folder "$work/elapsed5162"
check_result online_budget_gate_cellfit 5191-gate-cellfit --folder "$work/elapsed5162"
check_result online_budget_gate_cellswap 5192-gate-cellswap --folder "$work/elapsed5162"
check_result online_budget_gate_pairidentity 5193-gate-pairidentity --folder "$work/elapsed5162"
check_result online_budget_gate_cellaverage 5194-gate-cellaverage --folder "$work/elapsed5162"
check_result online_budget_gate_cellslope 5195-gate-cellslope --folder "$work/elapsed5162"
check_result online_budget_gate_cellvariance 5196-gate-cellvariance --folder "$work/elapsed5162"
check_result online_budget_variance_precheck 5255-variance-precheck
check_result online_budget_variance_increment 5265-variance-precheck --archive
check_result online_budget_binding_context 5269-binding-context
check_result online_budget_binding_paired 5271-binding-paired
check_result online_budget_binding_veto 5272-binding-veto
check_result online_budget_binding_context 5270-binding-context --internal
check_result online_budget_cause_repair_score 5267-cause-repair-score
check_result online_budget_cause_residual 5268-cause-residual
check_result online_budget_binding_outcome 5273-binding-outcome
check_result online_budget_binding_bound 5274-binding-bound
check_result online_budget_variance_trial 5264-variance-trial
check_result online_budget_binding_margin 5279-binding-margin
check_result online_budget_variance_increment 5265-variance-increment
check_result online_budget_proposal_rate 5281-proposal-rate
check_result online_budget_paired_trust 5280-paired-trust
check_result online_budget_binding_transfer_score 5278-binding-transfer
check_result online_budget_paired_anchor 5282-paired-anchor
check_result online_budget_paired_bilinear 5286-paired-bilinear
check_result online_budget_paired_blocks 5287-paired-blocks
check_result online_budget_delayed_posterior 5288-delayed-posterior
check_result online_budget_proposal_bound 5289-proposal-bound
check_result online_budget_routed_transfer_score 5285-routed-transfer
check_result online_budget_calibrated_safety 5291-calibrated-safety
check_result online_budget_backbone_anchor 5290-backbone-anchor
check_result online_budget_direct_anchor 5292-direct-anchor
check_result online_budget_constant_blend 5293-constant-blend
check_result online_budget_agreement_blend 5294-agreement-transfer
check_result online_budget_agreement_bound 5295-agreement-bound
check_result online_budget_margin_frontier 5296-margin-frontier
check_result online_budget_repair_consensus 5297-repair-consensus
check_result online_budget_repair_attribution 5298-repair-attribution
check_result online_budget_repair_crossed 5299-repair-crossed
check_result online_budget_repair_signal 5300-repair-signal
check_result online_budget_repair_equal_mass 5301-repair-equal-mass
check_result online_budget_repair_midrank 5302-repair-midrank
check_result online_budget_midrank_blocks 5303-midrank-blocks
check_result online_budget_repair_outcomes 5304-repair-outcomes
check_result online_budget_repair_routed_outcomes 5305-repair-routed-outcomes
check_result online_budget_repair_common 5306-repair-common
check_result online_budget_repair_consistent 5307-repair-consistent
check_result online_budget_order_trust 5308-order-trust
check_result online_budget_order_bound 5309-order-bound
check_result online_budget_observation_order 5310-observation-order
check_result online_budget_raw_observation 5311-raw-observation
check_result online_budget_order_penalty 5312-order-penalty
check_result online_budget_order_ties 5312-order-ties
check_result online_budget_order_crossed 5313-order-crossed
check_result online_budget_change_trust 5314-change-trust
check_result online_budget_change_factor 5315-change-factor
check_result online_budget_change_limit 5316-change-limit
check_result online_budget_strength_score 5318-strength-score
check_result online_budget_observable_limit 5322-observable-limit
check_result online_budget_observable_pairs 5324-observable-pairs
check_result online_budget_split_trust 5323-split-trust
check_result online_budget_group_trust 5325-group-trust
check_result online_budget_matched_limit 5326-matched-limit
check_result online_budget_group_shift 5327-group-shift
check_result online_budget_strength_transfer_score 5321-strength-transfer-score
check_result online_budget_early_trust 5328-early-trust
check_result online_budget_centered_scale 5329-centered-scale
check_result online_budget_scale_limit 5330-scale-limit
check_result online_budget_two_gain 5331-two-gain
python research/evaluations/rtm_carry_online_budget_duration_evidence.py 5332 5333 5334 5335 5336 5337 5338 5339 --folder "$work"
for n in 5332 5333 5334 5335 5336 5337 5338 5339
do
  file=rtm-autoresearch-$n-duration-evidence.npz
  cmp "$work/$file" "research/results/$file"
done
check_result online_budget_duration_reweight 5340-duration-reweight
check_result online_budget_duration_internal 5341-duration-internal
check_result online_budget_duration_interval 5342-duration-interval
check_result online_budget_duration_value 5343-duration-value
check_result online_budget_duration_trigger 5344-duration-trigger
check_result online_budget_timing_limit 5345-timing-limit
check_result online_budget_timing_mixture 5346-timing-mixture
check_result online_budget_factored_fit 5347-factored-fit
check_result online_budget_factored_score 5348-factored-score
check_result online_budget_duration_stream 5349-duration-stream
check_result online_budget_duration_hedge 5350-duration-hedge
check_result online_budget_stream_outcomes 5351-stream-outcomes
check_result online_budget_stream_gate 5352-stream-gate
check_result online_budget_stream_exchange 5353-stream-exchange
python research/evaluations/rtm_carry_online_budget_stream_request.py 5354 5355 5356 5357 --folder "$work"
for run in 5354 5355 5356 5357; do
  cmp "$work/rtm-autoresearch-$run-stream-request.npz" "research/results/rtm-autoresearch-$run-stream-request.npz"
done
check_result online_budget_stream_allocation 5358-stream-allocation
python research/evaluations/rtm_carry_online_budget_stream_information.py --folder "$work"
cmp "$work/rtm-autoresearch-5359-stream-information.npz" research/results/rtm-autoresearch-5359-stream-information.npz
check_result online_budget_stream_information_score 5360-stream-information-score
# R5361 stopped before scoring. The corrected check is documented in the follow-up.
check_result online_budget_stream_suffix 5362-stream-suffix
check_result online_budget_stream_bound 5363-stream-bound
check_result online_budget_stream_switch 5364-stream-switch
check_result online_budget_stream_timing 5365-stream-timing
check_result online_budget_stream_frontier 5366-stream-frontier
check_result online_budget_stream_blend 5367-stream-blend
check_result online_budget_stream_envelope 5368-stream-envelope
python research/evaluations/rtm_carry_online_budget_stream_training.py 5369 5370 5371 5372 --folder "$work"
for run in 5369 5370 5371 5372; do
  cmp "$work/rtm-autoresearch-$run-stream-training.npz" "research/results/rtm-autoresearch-$run-stream-training.npz"
done
check_result online_budget_stream_refit 5373-stream-refit
check_result online_budget_stream_matched 5374-stream-matched
check_result online_budget_stream_contribution 5375-stream-contribution
check_result online_budget_stream_shrinkage 5376-stream-shrinkage
check_result online_budget_stream_pooled 5377-stream-pooled
check_result online_budget_stream_ceiling 5378-stream-ceiling
check_result online_budget_stream_shared 5379-stream-shared
check_result online_budget_stream_archive 5380-stream-archive
check_result online_budget_stream_regularized 5381-stream-regularized
check_result online_budget_stream_transfer 5382-stream-transfer
check_result online_budget_stream_interval 5383-stream-interval
check_result online_budget_stream_interval_fit 5384-stream-interval-fit
check_result online_budget_stream_interval_score 5385-stream-interval-score
check_result online_budget_stream_feedback 5386-stream-feedback
python research/evaluations/rtm_carry_online_budget_stream_feedback_paths.py --output "$work/check.npz"
cmp "$work/check.npz" research/results/rtm-autoresearch-5387-stream-feedback-paths.npz
check_result online_budget_stream_feedback_score 5388-stream-feedback-score
python research/evaluations/rtm_carry_online_budget_stream_horizon.py --output "$work/check.npz"
cmp "$work/check.npz" research/results/rtm-autoresearch-5389-stream-horizon.npz
check_result online_budget_stream_horizon_score 5390-stream-horizon-score
check_result online_budget_stream_horizon_bound 5391-stream-horizon-bound
check_result online_budget_stream_horizon_uncertainty 5392-stream-horizon-uncertainty
python research/evaluations/rtm_carry_online_budget_stream_check_value.py --output "$work/check.npz"
cmp "$work/check.npz" research/results/rtm-autoresearch-5393-stream-check-value.npz
check_result online_budget_stream_check_value_score 5394-stream-check-value-score
check_result online_budget_stream_check_value_bound 5395-stream-check-value-bound
check_result online_budget_stream_check_value_slope 5396-stream-check-value-slope
check_result online_budget_stream_check_value_ignore 5397-stream-check-value-ignore
check_result online_budget_stream_check_value_readout 5398-stream-check-value-readout
python -m unittest test_confirmation_inputs test_confirmation_binding
python -m unittest test_confirmation_evidence
python -m unittest test_confirmation_choices test_confirmation_score test_confirmation_seal
python -m unittest test_confirmation_timing
python research/evaluations/rtm_carry_online_budget_confirmation_timing.py
python -m unittest test_confirmation_ceiling test_confirmation_projected
python -m unittest test_confirmation_switch
python -m unittest test_confirmation_attenuation
test -s research/results/rtm-autoresearch-5478-confirmation-attenuation.json
python -m unittest test_confirmation_projected test_confirmation_duration_trust
python research/evaluations/rtm_carry_online_budget_confirmation_duration_trust.py
python -m unittest test_confirmation_paths test_confirmation_reinforcement
RTM_PATHS=$(mktemp -d)
python research/evaluations/rtm_carry_online_budget_confirmation_paths.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_reinforcement.py "$RTM_PATHS"
python -m unittest test_confirmation_temporal
python research/evaluations/rtm_carry_online_budget_confirmation_temporal.py "$RTM_PATHS"
python -m unittest test_confirmation_side
python research/evaluations/rtm_carry_online_budget_confirmation_side.py "$RTM_PATHS"
python -m unittest test_confirmation_increment
python research/evaluations/rtm_carry_online_budget_confirmation_increment.py "$RTM_PATHS"
python -m unittest test_confirmation_bound
python research/evaluations/rtm_carry_online_budget_confirmation_bound.py "$RTM_PATHS"
python -m unittest test_confirmation_integer
python research/evaluations/rtm_carry_online_budget_confirmation_integer.py "$RTM_PATHS"
python -m unittest test_confirmation_rewrite test_confirmation_refresh test_confirmation_revision
python research/evaluations/rtm_carry_online_budget_confirmation_rewrite.py
# R5490은 R5489를 검산한 뒤 실행한다.
# R5488 원본이 없는 재실행 환경에서 사용한다.
RTM_REFRESH=$(mktemp -d)
python research/evaluations/rtm_carry_online_budget_confirmation_refresh.py "$RTM_QWEN" "$RTM_REFRESH"
python research/evaluations/rtm_carry_online_budget_confirmation_revision.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_envelope.py "$RTM_PATHS"
RTM_FORECASTS=$(mktemp -d)
python -m unittest test_confirmation_trust
python research/evaluations/rtm_carry_online_budget_confirmation_trust.py "$RTM_PATHS" "$RTM_FORECASTS"
python -m unittest test_confirmation_consensus
python research/evaluations/rtm_carry_online_budget_confirmation_consensus.py "$RTM_PATHS" "$RTM_FORECASTS"
python -m unittest test_confirmation_robust
python research/evaluations/rtm_carry_online_budget_confirmation_robust.py "$RTM_PATHS" "$RTM_FORECASTS"
python -m unittest test_confirmation_centered
python research/evaluations/rtm_carry_online_budget_confirmation_centered.py "$RTM_PATHS" "$RTM_FORECASTS"
python -m unittest test_confirmation_threshold
python research/evaluations/rtm_carry_online_budget_confirmation_threshold.py "$RTM_PATHS" "$RTM_FORECASTS"
python research/evaluations/rtm_carry_online_budget_confirmation_seal.py
python research/evaluations/rtm_carry_online_budget_confirmation_paired.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_past.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_trial.py
python research/evaluations/rtm_carry_online_budget_confirmation_family.py
python research/evaluations/rtm_carry_online_budget_confirmation_secondary.py
python research/evaluations/rtm_carry_online_budget_confirmation_pooling.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_frontier.py
python research/evaluations/rtm_carry_online_budget_confirmation_regret.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_protected.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_ablation.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_width.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_wide.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_retain.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_switch_bound.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_fallback.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_bounded_fallback.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_directional.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_mean_audit.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_span.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_penalty_moments.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_penalty.py
python research/evaluations/rtm_carry_online_budget_confirmation_penalized.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_onset_score.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_onset_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_attribution.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_reversal.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_horizon.py "$RTM_PATHS" 5556
python research/evaluations/rtm_carry_online_budget_confirmation_horizon.py "$RTM_PATHS" 5555
python research/evaluations/rtm_carry_online_budget_confirmation_probability_projection.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_support.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_support_audit.py
python research/evaluations/rtm_carry_online_budget_confirmation_read_support.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_alternative_causes.py
python research/evaluations/rtm_carry_online_budget_confirmation_alternative_hidden.py "$RTM_QWEN" 0 1 2 3 4 5 6 7
python research/evaluations/rtm_carry_online_budget_confirmation_record_match.py
python research/evaluations/rtm_carry_online_budget_confirmation_alternative_score.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_order_recovery.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_read_decomposition.py
python research/evaluations/rtm_carry_online_budget_confirmation_expected_read.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_cross_input.py
python research/evaluations/rtm_carry_online_budget_confirmation_cross_read.py qwen "$RTM_QWEN" "research/results/rtm-autoresearch-5575-confirmation-cross-input.npz" research/results
python research/evaluations/rtm_carry_online_budget_confirmation_cross_reference.py qwen "$RTM_QWEN" "research/results/rtm-autoresearch-5575-confirmation-cross-input.npz" research/results
python research/evaluations/rtm_carry_online_budget_confirmation_cross_match.py qwen
python research/evaluations/rtm_carry_online_budget_confirmation_cross_direction.py qwen
python research/evaluations/rtm_carry_online_budget_confirmation_cross_symmetry.py
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_cross_read.py gemma "$RTM_GEMMA" research/results/rtm-autoresearch-5575-confirmation-cross-input.npz research/results
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_cross_reference.py gemma "$RTM_GEMMA" research/results/rtm-autoresearch-5575-confirmation-cross-input.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_cross_match.py gemma
python research/evaluations/rtm_carry_online_budget_confirmation_cross_direction.py gemma
python research/evaluations/rtm_carry_online_budget_confirmation_temporal_input.py
python research/evaluations/rtm_carry_online_budget_confirmation_temporal_read.py "$RTM_QWEN"
python research/evaluations/rtm_carry_online_budget_confirmation_temporal_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_temporal_bound.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_temporal_timing.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_write_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_mean_match.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_hypothesis_bound.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_hypothesis_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_hypothesis_direction.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_hypothesis_precision.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_training_phase.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_representation_bound.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_conditional_bound.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_branch_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_additive_trust.py "$RTM_PATHS"
python research/evaluations/rtm_carry_online_budget_confirmation_validity_input.py
python research/evaluations/rtm_carry_online_budget_confirmation_validity_read.py qwen "$RTM_QWEN" research/results/rtm-autoresearch-5600-confirmation-validity-input.npz research/results
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_validity_read.py gemma "$RTM_GEMMA" research/results/rtm-autoresearch-5600-confirmation-validity-input.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_validity.py
python research/evaluations/rtm_carry_online_budget_confirmation_validity_penalty.py
python research/evaluations/rtm_carry_online_budget_confirmation_reliability_reference.py
python research/evaluations/rtm_carry_online_budget_confirmation_reliability_input.py
python research/evaluations/rtm_carry_online_budget_confirmation_reliability_read.py qwen "$RTM_QWEN" research/results/rtm-autoresearch-5606-confirmation-reliability-input.npz research/results
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_reliability_read.py gemma "$RTM_GEMMA" research/results/rtm-autoresearch-5606-confirmation-reliability-input.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_reliability.py
python research/evaluations/rtm_carry_online_budget_confirmation_reliability_symmetry.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_single.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_sample.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_additive.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_evidence.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_predictions.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_outcomes.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_likelihood.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_fresh.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_shift.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_hazard.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_hazard_fit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_chain.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_window.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_changepoint.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stream.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_recurrent.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5628-confirmation-source-stream.npz research/results
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_source_recurrent.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5628-confirmation-source-stream.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_recheck.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_recurrent.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5628-confirmation-source-stream.npz research/results --distill
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_carry_online_budget_confirmation_source_recurrent.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5628-confirmation-source-stream.npz research/results --distill
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_audit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_transfer.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_attenuation.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_feedback.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_selection.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_consistency.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_twins.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_resolution.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_layout.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5632-confirmation-source-distilled-qwen.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_layout.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5633-confirmation-source-distilled-gemma.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_layout_audit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_retune.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_protected.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_regimes.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_frontier.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_switch.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_offset.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_expanded.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_prevalence.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_groups.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_adjusted.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_writer.py qwen "$QWEN_MODEL" research/results research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_writer.py gemma "$GEMMA_MODEL" research/results research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_writer_cost.py research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_learning.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_ablation.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_mirror.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_signed.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_recovery.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_component.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_component_shift.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_directions.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_decoded.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_binding.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_binding_tool.py --smoke
python research/evaluations/rtm_carry_online_budget_confirmation_source_binding_forecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_binding_outcome.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_cause_fit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_cause_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_archive_fit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_archive_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_structured.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_structured_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_fusion.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5665-confirmation-source-binding.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_fusion.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5665-confirmation-source-binding.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_fusion_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_profile.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_profile_live.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5677-confirmation-source-profile.npz research/results/rtm-autoresearch-5674-confirmation-source-fusion-qwen.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_profile_live.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5677-confirmation-source-profile.npz research/results/rtm-autoresearch-5675-confirmation-source-fusion-gemma.npz research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_profile_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_pool.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_trust.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_bound.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_prior.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_unrelated.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_feasible.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_evidence.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_paid.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_stop.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_pair_unknown.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_live.py qwen "$QWEN_MODEL" research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_live.py gemma "$GEMMA_MODEL" research/results
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_forecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_outcome.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_population.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_cohort.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_guard.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_blind.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_strength.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_stop_drift.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_data.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_forecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_result.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_replay.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_transfer.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_final.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_distance.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_stale.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_shift.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_bound.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_feedback.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_paired.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_scored.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_quota.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_temporal.py
# R5721–5722. Use separate empty output directories for training.
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_temporal_live.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5720-confirmation-source-order_temporal.npz "$QWEN_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_temporal_live.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5720-confirmation-source-order_temporal.npz "$GEMMA_OUT"
# R5723. Replay from committed model artifacts.
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_timeforecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_timescore.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_symmetry.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_limit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_order_elapsed.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_train.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_live.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5728-confirmation-source-ci_train.npz "$QWEN_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_live.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5728-confirmation-source-ci_train.npz "$GEMMA_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_fit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_score.py 5731
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_score.py 5732
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_policy.py choose
python research/evaluations/rtm_carry_online_budget_confirmation_source_ci_policy.py test
python research/evaluations/rtm_carry_online_budget_confirmation_source_service_calibrate.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_service_transfer.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_service_mask.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_service_feedback.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_service_replay.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_inputs.py "$GATE_INPUTS"
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_live.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5729-confirmation-source-ci_live-qwen.npz research/results/rtm-autoresearch-5728-confirmation-source-ci_train.npz "$GATE_INPUTS" "$QWEN_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_live.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5730-confirmation-source-ci_live-gemma.npz research/results/rtm-autoresearch-5728-confirmation-source-ci_train.npz "$GATE_INPUTS" "$GEMMA_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_score.py
python -m unittest discover -s tests -p 'test_confirmation_source_scope*.py'
python research/evaluations/rtm_carry_online_budget_confirmation_source_scope_run.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_scope_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_scope_stop.py
python -m unittest discover -s tests -p 'test_confirmation_source_scope_twin*.py'
python research/evaluations/rtm_carry_online_budget_confirmation_source_scope_twin_forecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_scope_twin_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_copies_bound.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_copies_forecast.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_copies_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_copies_value.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_copies_attenuation.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_limit.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_gate_history.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_pack.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_live.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5758-confirmation-source-ci_class_inputs.npz "$QWEN_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_verify.py qwen research/results/rtm-autoresearch-5759-confirmation-source-ci_class-qwen.json
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_live.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5758-confirmation-source-ci_class_inputs.npz "$GEMMA_OUT"
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_verify.py gemma research/results/rtm-autoresearch-5760-confirmation-source-ci_class-gemma.json
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_holdout.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_transfer.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5759-confirmation-source-ci_class-qwen.npz research/results/rtm-autoresearch-5762-confirmation-source-ci_holdout_inputs.npz "$QWEN_HOLDOUT" --inputs-lock a59cdb8a99d4559bdb8faf0eb02d9caa9aef65d8e942703ddd4eed16b30ae314 --weights-lock f32944a1a73f0d48a6f11a3df46744f3ead6c4e1e84f9323614a063deb7ca5c1
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_holdout_verify.py qwen research/results/rtm-autoresearch-5763-confirmation-source-ci_holdout-qwen.json
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_transfer.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5760-confirmation-source-ci_class-gemma.npz research/results/rtm-autoresearch-5762-confirmation-source-ci_holdout_inputs.npz "$GEMMA_HOLDOUT" --inputs-lock a59cdb8a99d4559bdb8faf0eb02d9caa9aef65d8e942703ddd4eed16b30ae314 --weights-lock 113acd41b05950813c4baee5c6f89c506c3298263ef69fc8772f55f0d821a056
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_holdout_verify.py gemma research/results/rtm-autoresearch-5764-confirmation-source-ci_holdout-gemma.json
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_holdout_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_shrink_score.py
python research/evaluations/rtm_carry_online_budget_confirmation_source_covariance_increment.py
python research/evaluations/rtm_rounding_interventions.py
python -m unittest discover -s tests -p 'test_rounding_interventions.py'
python research/evaluations/rtm_rounding_predictions.py
python research/evaluations/rtm_rounding_transfer.py
python -m unittest discover -s tests -p 'test_rounding*.py'
python research/evaluations/rtm_rounding_objective.py
python -m unittest discover -s tests -p 'test_rounding_objective.py'
python research/evaluations/rtm_rounding_reliability.py
python -m unittest discover -s tests -p 'test_rounding_reliability*.py'
python research/evaluations/rtm_rounding_reliability_score.py
python -m unittest discover -s tests -p 'test_rounding_reliability_score.py'
python research/evaluations/rtm_rounding_backbone_inputs.py
python -m unittest discover -s tests -p 'test_rounding_backbone*.py'
python research/evaluations/rtm_rounding_backbone.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5774-rounding-inputs.npz "$QWEN_OUT"
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_rounding_backbone.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5774-rounding-inputs.npz "$GEMMA_OUT"
python research/evaluations/rtm_rounding_backbone_score.py
python -m unittest discover -s tests -p 'test_rounding_backbone_score.py'
python research/evaluations/rtm_rounding_limit.py
python -m unittest discover -s tests -p 'test_rounding_limit.py'
python research/evaluations/rtm_rounding_mixture.py
python -m unittest discover -s tests -p 'test_rounding_mixture*.py'
python research/evaluations/rtm_rounding_mixture_score.py
python -m unittest discover -s tests -p 'test_rounding_mixture_score.py'
python research/evaluations/rtm_regex_interventions.py
python -m unittest discover -s tests -p 'test_regex*.py'
python research/evaluations/rtm_regex_reliability.py
python -m unittest discover -s tests -p 'test_regex_reliability.py'
python research/evaluations/rtm_regex_reliability_score.py
python -m unittest discover -s tests -p 'test_regex_reliability_score.py'
python research/evaluations/rtm_regex_conflict.py
python -m unittest discover -s tests -p 'test_regex_conflict.py'
python research/evaluations/rtm_regex_recheck.py
python -m unittest discover -s tests -p 'test_regex_recheck.py'
python research/evaluations/rtm_regex_recheck_score.py
python -m unittest discover -s tests -p 'test_regex_recheck_score.py'
python research/evaluations/rtm_regex_shared.py
python -m unittest discover -s tests -p 'test_regex_shared.py'
python research/evaluations/rtm_regex_shared_score.py
python -m unittest discover -s tests -p 'test_regex_shared_score.py'
python research/evaluations/rtm_regex_backbone_inputs.py
python -m unittest discover -s tests -p 'test_regex_backbone*.py'
python research/evaluations/rtm_regex_backbone.py qwen "$QWEN_MODEL" research/results/rtm-autoresearch-5789-regex-inputs.npz "$QWEN_REGEX_OUT"
python research/evaluations/rtm_regex_backbone_replay.py research/results/rtm-autoresearch-5790-regex-qwen.json 6b55c81c38c82b6e20db9532e6a467807a5935da79d00f4f19ae75003a116fa9
HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_regex_backbone.py gemma "$GEMMA_MODEL" research/results/rtm-autoresearch-5789-regex-inputs.npz "$GEMMA_REGEX_OUT"
python research/evaluations/rtm_regex_backbone_replay.py research/results/rtm-autoresearch-5791-regex-gemma.json 772f97891e0a0a62a184d71d891a922b959795756847643caa42852b4b5ef5e3
python research/evaluations/rtm_regex_backbone_score.py
python -m unittest discover -s tests -p 'test_regex_backbone_score.py'
python research/evaluations/rtm_regex_attribution.py
python -m unittest discover -s tests -p 'test_regex_attribution.py'
python tests/test_regex_gate_bounds.py -v
python research/evaluations/rtm_regex_alert.py
python -m unittest discover -s tests -p 'test_regex_alert*.py'
python research/evaluations/rtm_regex_alert_backbone.py qwen "$QWEN" research/results/rtm-autoresearch-5794-regex-alert.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_regex_alert_backbone.py gemma "$GEMMA" research/results/rtm-autoresearch-5794-regex-alert.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_regex_alert_verify.py research/results/rtm-autoresearch-5795-regex-alert-qwen.json 06652468ead642f71870fcd0740c654c018020196872d03d817bda8d75145eb5
python research/evaluations/rtm_regex_alert_verify.py research/results/rtm-autoresearch-5795-regex-alert-gemma.json b671b3f338735b5e8a0e5087d092cb0211e0cedf034290ad51d58d9ac61cd829
python research/evaluations/rtm_regex_alert_intervene.py
python -m unittest discover -s tests -p 'test_regex_alert_intervene.py'
python research/evaluations/rtm_regex_alert_ceiling.py
python -m unittest discover -s tests -p 'test_regex_alert_ceiling.py'
python research/evaluations/rtm_regex_alert_backbone.py qwen "$QWEN" research/results/rtm-autoresearch-5794-regex-alert.json "$NEW_QWEN_OUT" --responses research/results/rtm-autoresearch-5796-regex-alert.json
python research/evaluations/rtm_regex_alert_verify.py research/results/rtm-autoresearch-5797-regex-alert-qwen.json 3c9870af783ac2e5077d77372bfdc01bb1a9a6476a04368b4cc7320044e6668b
python research/evaluations/rtm_regex_alert_backbone.py gemma "$GEMMA" research/results/rtm-autoresearch-5794-regex-alert.json "$NEW_GEMMA_OUT" --responses research/results/rtm-autoresearch-5796-regex-alert.json
python research/evaluations/rtm_regex_alert_verify.py research/results/rtm-autoresearch-5797-regex-alert-gemma.json d30d7c436b66055705ffd974090b21aab8842d6979b44df66090619233cca774
python research/evaluations/rtm_regex_alert_score.py
python -m unittest discover -s tests -p 'test_regex_alert_score.py'
python research/evaluations/rtm_regex_alert_swap.py
python -m unittest discover -s tests -p 'test_regex_alert_swap.py'
python research/evaluations/rtm_regex_adaptive_ceiling.py
python -m unittest discover -s tests -p 'test_regex_adaptive_ceiling.py'
python research/evaluations/rtm_regex_adaptive.py
python -m unittest discover -s tests -p 'test_regex_adaptive*.py'
python research/evaluations/rtm_regex_adaptive_backbone.py qwen "$QWEN" research/results/rtm-autoresearch-5802-regex-adaptive.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_regex_adaptive_verify.py research/results/rtm-autoresearch-5803-regex-adaptive-qwen.json 526af1867d5b586d0077f2efe4c3761acabd2bf4a4c9516db670982ed359c492
python research/evaluations/rtm_regex_adaptive_backbone.py gemma "$GEMMA" research/results/rtm-autoresearch-5802-regex-adaptive.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_regex_adaptive_verify.py research/results/rtm-autoresearch-5803-regex-adaptive-gemma.json 25d8e79a3faaaa098e90e6e81f373554f4282e8b27f9272dc787af3064823edc
python research/evaluations/rtm_regex_adaptive_intervene.py
python -m unittest discover -s tests -p 'test_regex_adaptive_intervene.py'
python research/evaluations/rtm_regex_adaptive_backbone.py qwen "$QWEN" research/results/rtm-autoresearch-5802-regex-adaptive.json "$NEW_QWEN_OUT" --responses research/results/rtm-autoresearch-5804-regex-adaptive.json
python research/evaluations/rtm_regex_adaptive_verify.py research/results/rtm-autoresearch-5805-regex-adaptive-qwen.json 5221be79b2948d33e36272de10d43ae5edb66ff0038db500b2054756dee15f38
python research/evaluations/rtm_regex_adaptive_backbone.py gemma "$GEMMA" research/results/rtm-autoresearch-5802-regex-adaptive.json "$NEW_GEMMA_OUT" --responses research/results/rtm-autoresearch-5804-regex-adaptive.json
python research/evaluations/rtm_regex_adaptive_verify.py research/results/rtm-autoresearch-5805-regex-adaptive-gemma.json 0515f4da78a9f948c2f14f815b8d64e0e855a66df3dde919cae0219af222f9a1
python research/evaluations/rtm_regex_adaptive_score.py
python -m unittest discover -s tests -p 'test_regex_adaptive_score.py'
python research/evaluations/rtm_failure_log_ceiling.py
python -m unittest discover -s tests -p 'test_failure_log*.py'
python research/evaluations/rtm_failure_log_prompt.py
python -m unittest discover -s tests -p 'test_failure_log_prompt.py'
python research/evaluations/rtm_failure_log_read.py qwen "$QWEN" research/results/rtm-autoresearch-5808-failure-log-prompts.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_failure_log_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5808-failure-log-prompts.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_failure_log_score.py
python -m unittest discover -s tests -p 'test_failure_log*.py'
python research/evaluations/rtm_failure_log_abstain.py
python -m unittest discover -s tests -p 'test_failure_log_abstain.py'
python research/evaluations/rtm_failure_log_memory.py
python -m unittest discover -s tests -p 'test_failure_log_memory.py'
python research/evaluations/rtm_failure_log_write.py qwen "$QWEN" research/results/rtm-autoresearch-5813-failure-log-memory.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_failure_log_write.py gemma "$GEMMA" research/results/rtm-autoresearch-5813-failure-log-memory.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_failure_log_memory_score.py
python -m unittest discover -s tests -p 'test_failure_log_memory_score.py'
python research/evaluations/rtm_failure_log_orientation.py
python -m unittest discover -s tests -p 'test_failure_log_orientation.py'
python research/evaluations/rtm_failure_log_pool.py
python -m unittest discover -s tests -p 'test_failure_log_pool.py'
python research/evaluations/rtm_failure_log_refine.py
python -m unittest discover -s tests -p 'test_failure_log_refine.py'
python research/evaluations/rtm_failure_log_selective.py
python -m unittest discover -s tests -p 'test_failure_log_selective.py'
python research/evaluations/rtm_failure_log_calibration.py
python -m unittest discover -s tests -p 'test_failure_log_fresh.py'
python research/evaluations/rtm_failure_log_fresh_read.py qwen "$QWEN" research/results/rtm-autoresearch-5821-failure-log-text.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_failure_log_fresh_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5821-failure-log-text.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_failure_log_packed.py
python research/evaluations/rtm_failure_log_blind.py
python research/evaluations/rtm_failure_log_inject.py qwen "$QWEN" research/results/rtm-autoresearch-5824-failure-log-packed.json "$NEW_QWEN_OUT"
python research/evaluations/rtm_failure_log_inject.py gemma "$GEMMA" research/results/rtm-autoresearch-5824-failure-log-packed.json "$NEW_GEMMA_OUT"
python research/evaluations/rtm_failure_log_plan.py
python research/evaluations/rtm_failure_log_probes.py
python research/evaluations/rtm_failure_log_transfer_score.py
python -m unittest discover -s tests -p 'test_failure_log_transfer*.py'
python research/evaluations/rtm_failure_log_mixture.py
python -m unittest discover -s tests -p 'test_failure_log_mixture.py'
python research/evaluations/rtm_failure_log_mixture_probes.py
python research/evaluations/rtm_failure_log_mixture_score.py
python -m unittest discover -s tests -p 'test_failure_log_mixture*.py'
python research/evaluations/rtm_failure_log_budget.py
python -m unittest discover -s tests -p 'test_failure_log_budget.py'
python research/evaluations/rtm_failure_log_budget_probes.py
python research/evaluations/rtm_failure_log_budget_score.py
python -m unittest discover -s tests -p 'test_failure_log_budget*.py'
python research/evaluations/rtm_failure_log_penalty.py
python -m unittest discover -s tests -p 'test_failure_log_penalty.py'
python research/evaluations/rtm_failure_log_adjusted.py
python research/evaluations/rtm_failure_log_adjusted_probes.py
python research/evaluations/rtm_failure_log_adjusted_score.py
python -m unittest discover -s tests -p 'test_failure_log_adjusted*.py'
python research/evaluations/rtm_failure_log_independent.py
python research/evaluations/rtm_failure_log_null_score.py
python -m unittest discover -s tests -p 'test_failure_log*.py'
python research/evaluations/rtm_context_data.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_read.py qwen "$QWEN" research/results/rtm-autoresearch-5838-context-text.json "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5838-context-text.json "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_bind.py qwen "$QWEN" research/results/rtm-autoresearch-5839-context-read-qwen.json "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_bind.py gemma "$GEMMA" research/results/rtm-autoresearch-5840-context-read-gemma.json "$OUT"
python research/evaluations/rtm_context_plan.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_plain.py qwen "$QWEN" research/results/rtm-autoresearch-5839-context-read-qwen.json "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_plain.py gemma "$GEMMA" research/results/rtm-autoresearch-5840-context-read-gemma.json "$OUT"
python research/evaluations/rtm_context_plain_plan.py
python research/evaluations/rtm_context_score.py
python research/evaluations/rtm_context_gate.py
python research/evaluations/rtm_context_novel_data.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_novel_read.py qwen "$QWEN" research/results/rtm-autoresearch-5839-context-read-qwen.json "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
python research/evaluations/rtm_context_novel_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5840-context-read-gemma.json "$OUT"
python research/evaluations/rtm_context_novel_plan.py
python research/evaluations/rtm_context_novel_score.py
python research/evaluations/rtm_context_verify.py
# R5853–5864. For an existing checkout, use only rtm_identifier_verify.py below.
# The emitters require fresh destinations and do not replace published archives.
# Model outputs include timings. Downstream replay pins the published hashes in research/results.
python research/evaluations/rtm_identifier_data.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_identifier_read.py qwen "$QWEN" research/results/rtm-autoresearch-5853-identifier-text.json "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_identifier_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5853-identifier-text.json "$OUT"
python research/evaluations/rtm_identifier_plan.py
python research/evaluations/rtm_identifier_score.py
python research/evaluations/rtm_identifier_history.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_identifier_strength.py qwen "$QWEN" research/results/rtm-autoresearch-5854-identifier-read-qwen.json "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_identifier_strength.py gemma "$GEMMA" research/results/rtm-autoresearch-5855-identifier-read-gemma.json "$OUT"
python research/evaluations/rtm_identifier_strength_plan.py
python research/evaluations/rtm_identifier_strength_score.py
python research/evaluations/rtm_identifier_once.py
python research/evaluations/rtm_identifier_once_score.py
python research/evaluations/rtm_identifier_verify.py
python research/evaluations/rtm_prefix_data.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_prefix_cache.py qwen "$QWEN" research/results/rtm-autoresearch-5865-prefix-text.json "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_prefix_cache.py gemma "$GEMMA" research/results/rtm-autoresearch-5865-prefix-text.json "$OUT"
python research/evaluations/rtm_prefix_transfer_data.py
python research/evaluations/rtm_prefix_run.py qwen "$QWEN" research/results/rtm-autoresearch-5868-prefix-text.json "$OUT"
python research/evaluations/rtm_prefix_run.py gemma "$GEMMA" research/results/rtm-autoresearch-5868-prefix-text.json "$OUT"
python research/evaluations/rtm_prefix_scope.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_prefix_intervene.py gemma "$GEMMA" research/results/rtm-autoresearch-5868-prefix-text.json "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_prefix_intervene.py qwen "$QWEN" research/results/rtm-autoresearch-5868-prefix-text.json "$OUT"
python research/evaluations/rtm_prefix_plan.py
python research/evaluations/rtm_prefix_blend.py
python research/evaluations/rtm_prefix_scope_plan.py
python research/evaluations/rtm_prefix_bounds.py
python research/evaluations/rtm_prefix_score.py
python research/evaluations/rtm_prefix_signal.py
python research/evaluations/rtm_prefix_blend_score.py
python research/evaluations/rtm_prefix_scope_score.py
# R5882 runs the topology check before R5883 inference.
python research/evaluations/rtm_prefix_center.py
python research/evaluations/rtm_prefix_center_score.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_prefix_reach.py gemma "$GEMMA" research/results/rtm-autoresearch-5868-prefix-text.json "$OUT"
python research/evaluations/rtm_prefix_reach_plan.py
python research/evaluations/rtm_prefix_reach_score.py
python research/evaluations/rtm_retrieval_data.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_retrieval_run.py gemma "$GEMMA" research/results/rtm-autoresearch-5887-prefix-text.json "$OUT"
python research/evaluations/rtm_priority_observe.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_retrieval_run.py qwen "$QWEN" research/results/rtm-autoresearch-5887-prefix-text.json "$OUT"
python research/evaluations/rtm_retrieval_plan.py
python research/evaluations/rtm_retrieval_nonlinear.py
python research/evaluations/rtm_priority_plan.py
python research/evaluations/rtm_priority_sharing.py
python research/evaluations/rtm_priority_sharing_plan.py
python research/evaluations/rtm_retrieval_score.py
PYTHONPATH=research/evaluations python research/evaluations/rtm_retrieval_verify.py
python research/evaluations/rtm_retrieval_nonlinear_score.py
python research/evaluations/rtm_priority_score.py
PYTHONPATH=research/evaluations python research/evaluations/rtm_priority_verify.py
python research/evaluations/rtm_priority_sharing_score.py
PYTHONPATH=research/evaluations python research/evaluations/rtm_priority_sharing_verify.py
python research/evaluations/rtm_direction_data.py
python research/evaluations/rtm_noisy_plan.py
python research/evaluations/rtm_noisy_score.py
python research/evaluations/rtm_noisy_verify.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_direction_run.py gemma "$GEMMA" research/results/rtm-autoresearch-5903-prefix-direction-text.json "$OUT"
python research/evaluations/rtm_discount_plan.py
python research/evaluations/rtm_discount_score.py
python research/evaluations/rtm_discount_verify.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_direction_run.py qwen "$QWEN" research/results/rtm-autoresearch-5903-prefix-direction-text.json "$OUT"
python research/evaluations/rtm_direction_plan.py
python research/evaluations/rtm_direction_score.py
python research/evaluations/rtm_direction_verify.py
python research/evaluations/rtm_direction_disagreement.py
python research/evaluations/rtm_amplitude_selection.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_amplitude_run.py gemma "$GEMMA" research/results/rtm-autoresearch-5903-prefix-direction-text.json "$OUT"
python research/evaluations/rtm_concordance_data.py
python research/evaluations/rtm_concordance_observe.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_amplitude_run.py qwen "$QWEN" research/results/rtm-autoresearch-5903-prefix-direction-text.json "$OUT"
python research/evaluations/rtm_amplitude_plan.py
python research/evaluations/rtm_amplitude_score.py
python research/evaluations/rtm_amplitude_verify.py
python research/evaluations/rtm_amplitude_limits.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_concordance_run.py gemma "$GEMMA" research/results/rtm-autoresearch-5922-prefix-concordance-text.json "$OUT"
python research/evaluations/rtm_exemplar_source.py
python research/evaluations/rtm_exemplar_source.py "$OUT/feed5931"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_exemplar_run.py gemma "$GEMMA" "$OUT/feed5931/gemma.json" "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_concordance_run.py qwen "$QWEN" research/results/rtm-autoresearch-5922-prefix-concordance-text.json "$OUT"
python research/evaluations/rtm_concordance_plan.py
python research/evaluations/rtm_mirror_plan.py
python research/evaluations/rtm_concordance_score.py
python research/evaluations/rtm_concordance_verify.py
python research/evaluations/rtm_mirror_score.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_exemplar_run.py qwen "$QWEN" "$OUT/feed5931/qwen.json" "$OUT"
python research/evaluations/rtm_exemplar_plan.py
python research/evaluations/rtm_exemplar_observe.py
python research/evaluations/rtm_exemplar_score.py
python research/evaluations/rtm_exemplar_verify.py
python research/evaluations/rtm_exemplar_value.py
python research/evaluations/rtm_exemplar_inspection.py
python research/evaluations/rtm_exemplar_value_verify.py
python research/evaluations/rtm_reliance_data.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_reliance_read.py qwen "$QWEN" research/results/rtm-autoresearch-5941-prefix-reliance-text.json "$OUT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_reliance_read.py gemma "$GEMMA" research/results/rtm-autoresearch-5941-prefix-reliance-text.json "$OUT"
python research/evaluations/rtm_reliance_source.py qwen "$OUT/feed5944"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_reliance_run.py qwen "$QWEN" "$OUT/feed5944/qwen.json" "$OUT"
python research/evaluations/rtm_reliance_source.py gemma "$OUT/feed5944"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_reliance_run.py gemma "$GEMMA" "$OUT/feed5944/gemma.json" "$OUT"
python research/evaluations/rtm_reliance_plan.py
python research/evaluations/rtm_reliance_bound.py
python research/evaluations/rtm_reliance_score.py
python research/evaluations/rtm_reliance_verify.py
python research/evaluations/rtm_reliance_bound_verify.py
python research/evaluations/rtm_reliance_crossings.py
python research/evaluations/rtm_reliance_guard.py
python research/evaluations/rtm_reliance_guard_score.py
python research/evaluations/rtm_reliance_guard_verify.py
python research/evaluations/rtm_reliance_response.py
python research/evaluations/rtm_reliance_response_score.py
python research/evaluations/rtm_reliance_response_verify.py
python research/evaluations/rtm_dispatch_plan.py
python research/evaluations/rtm_dispatch_score.py
python research/evaluations/rtm_dispatch_verify.py
python research/evaluations/rtm_dispatch_text.py
python research/evaluations/rtm_dispatch_read.py
python research/evaluations/rtm_dispatch_read.py
python research/evaluations/rtm_dispatch_run.py
python research/evaluations/rtm_dispatch_run.py
python research/evaluations/rtm_dispatch_decision.py
python research/evaluations/rtm_dispatch_outcome.py
python research/evaluations/rtm_dispatch_transfer_verify.py
python research/evaluations/rtm_dispatch_hidden.py
python research/evaluations/rtm_dispatch_hidden_score.py
python research/evaluations/rtm_dispatch_hidden_verify.py
python research/evaluations/rtm_dispatch_mirror.py
python research/evaluations/rtm_dispatch_witness.py
python research/evaluations/rtm_dispatch_witness_score.py
python research/evaluations/rtm_dispatch_witness_verify.py
python research/evaluations/rtm_clause_text.py
python research/evaluations/rtm_clause_read.py
python research/evaluations/rtm_clause_read.py
python research/evaluations/rtm_clause_run.py
python research/evaluations/rtm_clause_run.py
python research/evaluations/rtm_clause_decision.py
python research/evaluations/rtm_clause_reference.py
python research/evaluations/rtm_clause_outcome.py
python research/evaluations/rtm_clause_verify.py
python research/evaluations/rtm_clause_reference_score.py
python research/evaluations/rtm_clause_reference_verify.py
python research/evaluations/rtm_clause_isolate.py
python research/evaluations/rtm_clause_isolate_score.py
python research/evaluations/rtm_clause_isolate_verify.py
python research/evaluations/rtm_clause_agreement.py
python research/evaluations/rtm_clause_agreement_score.py
python research/evaluations/rtm_clause_agreement_verify.py
python research/evaluations/rtm_target_text.py
# 저장한 두 CPU 출력을 그대로 쓰면 아래 재추출 두 줄은 생략한다.
# python research/evaluations/rtm_target_read.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-5993-prefix-target-text.json "$NEW_OUTPUT"
# python research/evaluations/rtm_target_read.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-5993-prefix-target-text.json "$NEW_OUTPUT"
python research/evaluations/rtm_target_plan.py
python research/evaluations/rtm_target_score.py
python research/evaluations/rtm_target_verify.py
python research/evaluations/rtm_polar_text.py
# python research/evaluations/rtm_polar_read.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-5999-prefix-polar-text.json "$NEW_OUTPUT"
# python research/evaluations/rtm_polar_read.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-5999-prefix-polar-text.json "$NEW_OUTPUT"
python research/evaluations/rtm_polar_plan.py
python research/evaluations/rtm_polar_score.py
python research/evaluations/rtm_polar_verify.py
python research/evaluations/rtm_patch_feed.py
# python research/evaluations/rtm_patch_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6005-prefix-patch-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_patch_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6005-prefix-patch-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_patch_plan.py
python research/evaluations/rtm_patch_score.py
python research/evaluations/rtm_patch_breakdown.py
python research/evaluations/rtm_patch_verify.py
python research/evaluations/rtm_doubt_feed.py
# python research/evaluations/rtm_doubt_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6012-prefix-doubt-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_doubt_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6012-prefix-doubt-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_doubt_plan.py
python research/evaluations/rtm_doubt_score.py
python research/evaluations/rtm_doubt_verify.py
python research/evaluations/rtm_doubt_boundary.py
python research/evaluations/rtm_blind_text.py
# python research/evaluations/rtm_blind_read.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6019-prefix-blind-text.json "$NEW_OUTPUT"
# python research/evaluations/rtm_blind_read.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6019-prefix-blind-text.json "$NEW_OUTPUT"
python research/evaluations/rtm_blind_observe.py
python research/evaluations/rtm_blind_feed.py
# python research/evaluations/rtm_blind_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6023-prefix-blind-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_blind_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6023-prefix-blind-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_blind_plan.py
python research/evaluations/rtm_blind_score.py
python research/evaluations/rtm_blind_verify.py
python research/evaluations/rtm_blind_allocate.py
python research/evaluations/rtm_blind_allocate_score.py
python research/evaluations/rtm_blind_allocate_limit.py
python research/evaluations/rtm_blind_allocate_verify.py
python research/evaluations/rtm_peer_feed.py
# python research/evaluations/rtm_peer_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6033-prefix-peer-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_peer_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6033-prefix-peer-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_peer_plan.py
python research/evaluations/rtm_peer_score.py
python research/evaluations/rtm_peer_bound.py
python research/evaluations/rtm_peer_verify.py
python research/evaluations/rtm_trace_data.py
python research/evaluations/rtm_trace_feed.py
# python research/evaluations/rtm_trace_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6040-prefix-trace-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6040-prefix-trace-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_trace_plan.py
python research/evaluations/rtm_trace_score.py
python research/evaluations/rtm_trace_verify.py
python research/evaluations/rtm_trace_retire_feed.py
# python research/evaluations/rtm_trace_retire_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6046-prefix-retire-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_retire_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6046-prefix-retire-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_trace_retire_plan.py
python research/evaluations/rtm_trace_retire_score.py
python research/evaluations/rtm_trace_retire_regret.py
python research/evaluations/rtm_trace_retire_verify.py
python research/evaluations/rtm_trace_restart_feed.py
# python research/evaluations/rtm_trace_restart_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6053-prefix-restart-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_restart_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6053-prefix-restart-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_trace_restart_plan.py
python research/evaluations/rtm_trace_restart_score.py
python research/evaluations/rtm_trace_restart_verify.py
python research/evaluations/rtm_trace_suspend_feed.py
# python research/evaluations/rtm_trace_suspend_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6059-prefix-suspend-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_suspend_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6059-prefix-suspend-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_suspend_wake.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT" 60007f438b148b2d7c685226fc35a8c01c4accdedee0b76c46d32c2b3d67eb6a
# python research/evaluations/rtm_trace_suspend_wake.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT" 707fdf030800f251e5ccd0710f0d4ada54e5baf20ffd782037db2deb4ca81e0f
python research/evaluations/rtm_trace_suspend_audit.py
python research/evaluations/rtm_trace_suspend_plan.py
python research/evaluations/rtm_trace_suspend_score.py
python research/evaluations/rtm_trace_suspend_detail.py
python research/evaluations/rtm_trace_suspend_verify.py
python research/evaluations/rtm_trace_return_feed.py
# python research/evaluations/rtm_trace_return_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6067-prefix-return-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_return_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6067-prefix-return-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_trace_return_plan.py
python research/evaluations/rtm_trace_return_score.py
python research/evaluations/rtm_trace_return_verify.py
python research/evaluations/rtm_trace_recheck_feed.py
# python research/evaluations/rtm_trace_recheck_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6073-prefix-recheck-feed.json "$NEW_OUTPUT"
# python research/evaluations/rtm_trace_recheck_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6073-prefix-recheck-feed.json "$NEW_OUTPUT"
python research/evaluations/rtm_trace_recheck_plan.py
python research/evaluations/rtm_trace_recheck_score.py
python research/evaluations/rtm_trace_recheck_verify.py
python research/evaluations/rtm_repair_data.py
# python research/evaluations/rtm_repair_capture.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6079-prefix-repair-data.json "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_capture.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6079-prefix-repair-data.json "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT" 7ed9d501044aeebce269678c05cdf74af88121b6f4aadb2a769ceda5d84630ff
# python research/evaluations/rtm_repair_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT" 14c82af495b3caee137d88231ea2a52d22f8d9188a12bb00a71e4945fd2b298d
python research/evaluations/rtm_repair_plan.py
python research/evaluations/rtm_repair_actions.py
python research/evaluations/rtm_repair_score.py
python research/evaluations/rtm_repair_verify.py
python research/evaluations/rtm_repair_matched.py
python research/evaluations/rtm_repair_conflict_plan.py
python research/evaluations/rtm_repair_conflict_score.py
python research/evaluations/rtm_repair_conflict_verify.py
python research/evaluations/rtm_repair_shared_plan.py
python research/evaluations/rtm_repair_shared_actions.py
python research/evaluations/rtm_repair_shared_score.py
python research/evaluations/rtm_repair_shared_verify.py
python research/evaluations/rtm_repair_fresh.py
# python research/evaluations/rtm_repair_fresh_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6096-prefix-repair-fresh.json "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_fresh_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6096-prefix-repair-fresh.json "$NEW_OUTPUT"
python research/evaluations/rtm_repair_source_plan.py
python research/evaluations/rtm_repair_source_baseline.py
python research/evaluations/rtm_repair_source_replication.py
python research/evaluations/rtm_repair_source_actions.py
python research/evaluations/rtm_repair_source_score.py
python research/evaluations/rtm_repair_source_detail.py
python research/evaluations/rtm_repair_source_verify.py
python research/evaluations/rtm_repair_align_plan.py
python research/evaluations/rtm_repair_align_actions.py
python research/evaluations/rtm_repair_align_score.py
python research/evaluations/rtm_repair_align_verify.py
python research/evaluations/rtm_repair_select_data.py
# python research/evaluations/rtm_repair_select_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6110-prefix-repair-select.json "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_select_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6110-prefix-repair-select.json "$NEW_OUTPUT"
python research/evaluations/rtm_repair_select_plan.py
python research/evaluations/rtm_repair_select_actions.py
python research/evaluations/rtm_repair_select_score.py
python research/evaluations/rtm_repair_select_copies.py
python research/evaluations/rtm_repair_select_align.py
python research/evaluations/rtm_repair_select_detail.py
python research/evaluations/rtm_repair_select_verify.py
python research/evaluations/rtm_repair_oracle_data.py
python research/evaluations/rtm_repair_oracle_score.py
python research/evaluations/rtm_repair_oracle_bound.py
python research/evaluations/rtm_repair_oracle_verify.py
python research/evaluations/rtm_repair_group_data.py
# python research/evaluations/rtm_repair_group_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_group_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_group_plan.py
python research/evaluations/rtm_repair_group_actions.py
python research/evaluations/rtm_repair_group_score.py
python research/evaluations/rtm_repair_group_detail.py
python research/evaluations/rtm_repair_group_verify.py
python research/evaluations/rtm_repair_cue_data.py
python research/evaluations/rtm_repair_cue_effects.py
python research/evaluations/rtm_repair_cue_score.py
python research/evaluations/rtm_repair_cue_verify.py
python research/evaluations/rtm_repair_fork_data.py
python research/evaluations/rtm_repair_fork_plan.py
python research/evaluations/rtm_repair_fork_actions.py
python research/evaluations/rtm_repair_fork_score.py
python research/evaluations/rtm_repair_fork_verify.py
python research/evaluations/rtm_repair_vote_plan.py
python research/evaluations/rtm_repair_vote_observe.py
python research/evaluations/rtm_repair_vote_actions.py
python research/evaluations/rtm_repair_vote_score.py
python research/evaluations/rtm_repair_vote_transfer.py
python research/evaluations/rtm_repair_vote_detail.py
python research/evaluations/rtm_repair_vote_verify.py
python research/evaluations/rtm_repair_bridge_data.py
# python research/evaluations/rtm_repair_bridge_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_bridge_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_bridge_policy.py
python research/evaluations/rtm_repair_bridge_actions.py
python research/evaluations/rtm_repair_bridge_score.py
python research/evaluations/rtm_repair_bridge_detail.py
python research/evaluations/rtm_repair_bridge_verify.py
python research/evaluations/rtm_repair_balance_data.py
# python research/evaluations/rtm_repair_balance_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_balance_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_balance_policy.py
python research/evaluations/rtm_repair_balance_actions.py
python research/evaluations/rtm_repair_balance_score.py
python research/evaluations/rtm_repair_balance_detail.py
python research/evaluations/rtm_repair_balance_verify.py
python research/evaluations/rtm_repair_window_policy.py
python research/evaluations/rtm_repair_window_actions.py
python research/evaluations/rtm_repair_window_history.py
python research/evaluations/rtm_repair_window_score.py
python research/evaluations/rtm_repair_window_detail.py
python research/evaluations/rtm_repair_window_verify.py
python research/evaluations/rtm_repair_triplet_data.py
# python research/evaluations/rtm_repair_triplet_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_triplet_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_triplet_policy.py
python research/evaluations/rtm_repair_triplet_actions.py
python research/evaluations/rtm_repair_triplet_score.py
python research/evaluations/rtm_repair_triplet_rewire.py
python research/evaluations/rtm_repair_triplet_detail.py
python research/evaluations/rtm_repair_triplet_verify.py
python research/evaluations/rtm_repair_invert_policy.py
python research/evaluations/rtm_repair_invert_actions.py
python research/evaluations/rtm_repair_invert_score.py
python research/evaluations/rtm_repair_invert_detail.py
python research/evaluations/rtm_repair_invert_limits.py
python research/evaluations/rtm_repair_invert_verify.py
python research/evaluations/rtm_repair_write_plan.py
# python research/evaluations/rtm_repair_write_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_write_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_write_actions.py
python research/evaluations/rtm_repair_write_score.py
python research/evaluations/rtm_repair_write_correction.py
python research/evaluations/rtm_repair_write_detail.py
python research/evaluations/rtm_repair_write_verify.py
python research/evaluations/rtm_repair_switch_plan.py
python research/evaluations/rtm_repair_switch_kernel.py
python research/evaluations/rtm_repair_switch_online.py
python research/evaluations/rtm_repair_switch_dense.py
python research/evaluations/rtm_repair_switch_fixed.py
python research/evaluations/rtm_repair_switch_detail.py
python research/evaluations/rtm_repair_switch_verify.py
python research/evaluations/rtm_repair_scale_plan.py
# python research/evaluations/rtm_repair_scale_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_scale_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_scale_policy.py
python research/evaluations/rtm_repair_scale_online.py
python research/evaluations/rtm_repair_scale_reference.py
python research/evaluations/rtm_repair_scale_detail.py
python research/evaluations/rtm_repair_scale_verify.py
python research/evaluations/rtm_repair_match_plan.py
python research/evaluations/rtm_repair_match_risk.py
python research/evaluations/rtm_repair_match_path.py
python research/evaluations/rtm_repair_match_detail.py
python research/evaluations/rtm_repair_match_verify.py
python research/evaluations/rtm_repair_quota_plan.py
python research/evaluations/rtm_repair_quota_risk.py
python research/evaluations/rtm_repair_quota_path.py
python research/evaluations/rtm_repair_quota_detail.py
python research/evaluations/rtm_repair_quota_verify.py
python research/evaluations/rtm_repair_axis_plan.py
python research/evaluations/rtm_repair_axis_mass.py
python research/evaluations/rtm_repair_axis_risk.py
python research/evaluations/rtm_repair_axis_detail.py
python research/evaluations/rtm_repair_axis_verify.py
python research/evaluations/rtm_repair_fresh_data.py
# python research/evaluations/rtm_repair_fresh_contrast.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# python research/evaluations/rtm_repair_fresh_contrast.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_fresh_policy.py
python research/evaluations/rtm_repair_fresh_actions.py
python research/evaluations/rtm_repair_fresh_kernel.py
python research/evaluations/rtm_repair_fresh_path.py
python research/evaluations/rtm_repair_fresh_correct.py
python research/evaluations/rtm_repair_fresh_detail.py
python research/evaluations/rtm_repair_fresh_verify.py
python research/evaluations/rtm_repair_cap_grid.py
python research/evaluations/rtm_repair_cap_select.py
python research/evaluations/rtm_repair_cap_challenge.py
python research/evaluations/rtm_repair_cap_path.py
python research/evaluations/rtm_repair_cap_correct.py
python research/evaluations/rtm_repair_cap_detail.py
python research/evaluations/rtm_repair_cap_verify.py
python research/evaluations/rtm_repair_timing_train.py
python research/evaluations/rtm_repair_timing_plan.py
python research/evaluations/rtm_repair_timing_kernel.py
python research/evaluations/rtm_repair_timing_path.py
python research/evaluations/rtm_repair_timing_diagnose.py
python research/evaluations/rtm_repair_timing_correct.py
python research/evaluations/rtm_repair_timing_transition.py
python research/evaluations/rtm_repair_timing_replay.py
python research/evaluations/rtm_repair_timing_detail.py
python research/evaluations/rtm_repair_timing_verify.py
python research/evaluations/rtm_repair_phase_design.py
python research/evaluations/rtm_repair_phase_path.py
python research/evaluations/rtm_repair_phase_detail.py
python research/evaluations/rtm_repair_phase_verify.py
python research/evaluations/rtm_repair_notice_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_notice_run.py qwen "$QWEN_DIR" research/results/rtm-autoresearch-6254-prefix-repair-notice-data.json "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_notice_run.py gemma "$GEMMA_DIR" research/results/rtm-autoresearch-6254-prefix-repair-notice-data.json "$NEW_OUTPUT"
python research/evaluations/rtm_repair_notice_policy.py
python research/evaluations/rtm_repair_notice_probe.py
python research/evaluations/rtm_repair_notice_target.py
python research/evaluations/rtm_repair_notice_detail.py
python research/evaluations/rtm_repair_notice_verify.py
python research/evaluations/rtm_repair_credit_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_credit_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_credit_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_credit_policy.py
python research/evaluations/rtm_repair_credit_probe.py
python research/evaluations/rtm_repair_credit_score.py
python research/evaluations/rtm_repair_credit_detail.py
python research/evaluations/rtm_repair_credit_counter.py
python research/evaluations/rtm_repair_credit_verify.py
python research/evaluations/rtm_repair_stream_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_stream_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_stream_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_stream_train.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_stream_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_stream_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_stream_policy.py
python research/evaluations/rtm_repair_stream_probe.py
python research/evaluations/rtm_repair_stream_score.py
python research/evaluations/rtm_repair_stream_detail.py
python research/evaluations/rtm_repair_stream_damage.py
python research/evaluations/rtm_repair_stream_verify.py
python research/evaluations/rtm_repair_center_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_center_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_center_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_center_calibrate.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_center_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_center_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_center_policy.py
python research/evaluations/rtm_repair_center_score.py
python research/evaluations/rtm_repair_center_verify.py
python research/evaluations/rtm_repair_center_bound.py
python research/evaluations/rtm_repair_scope_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_scope_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_scope_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_scope_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_scope_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_scope_policy.py
python research/evaluations/rtm_repair_scope_score.py
python research/evaluations/rtm_repair_scope_audit.py
python research/evaluations/rtm_repair_scope_verify.py
python research/evaluations/rtm_repair_scope_limit.py
python research/evaluations/rtm_repair_scope_limit_check.py
python research/evaluations/rtm_repair_offset_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_offset_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_offset_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_offset_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_offset_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_offset_policy.py
python research/evaluations/rtm_repair_offset_probe.py
python research/evaluations/rtm_repair_offset_score.py
python research/evaluations/rtm_repair_offset_audit.py
python research/evaluations/rtm_repair_offset_verify.py
python research/evaluations/rtm_repair_offset_detail.py
python research/evaluations/rtm_repair_offset_route.py
python research/evaluations/rtm_repair_fifth_policy.py
python research/evaluations/rtm_repair_fifth_world.py
python research/evaluations/rtm_repair_fifth_score.py
python research/evaluations/rtm_repair_fifth_detail.py
python research/evaluations/rtm_repair_fifth_verify.py
python research/evaluations/rtm_repair_fifth_depend.py
python research/evaluations/rtm_repair_fifth_transfer.py
python research/evaluations/rtm_repair_fifth_check.py
python research/evaluations/rtm_repair_fifth_switch.py
python research/evaluations/rtm_repair_fifth_budget.py
python research/evaluations/rtm_repair_fifth_confirm.py
python research/evaluations/rtm_repair_fifth_matched.py
python research/evaluations/rtm_repair_follow_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_follow_policy.py
python research/evaluations/rtm_repair_follow_examples.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_fit.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_follow_fit.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_follow_priority.py
python research/evaluations/rtm_repair_follow_probe.py
python research/evaluations/rtm_repair_follow_score.py
python research/evaluations/rtm_repair_follow_verify.py
python research/evaluations/rtm_repair_follow_damage.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_midpoint_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_midpoint_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_midpoint_policy.py
python research/evaluations/rtm_repair_midpoint_score.py
python research/evaluations/rtm_repair_midpoint_verify.py
python research/evaluations/rtm_repair_dual_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dual_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dual_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dual_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dual_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_dual_policy.py
python research/evaluations/rtm_repair_dual_probe.py
python research/evaluations/rtm_repair_dual_score.py
python research/evaluations/rtm_repair_dual_verify.py
python research/evaluations/rtm_repair_dual_audit.py
python research/evaluations/rtm_repair_dual_trust.py
python research/evaluations/rtm_repair_dual_reuse.py
python research/evaluations/rtm_repair_dual_exact.py
python research/evaluations/rtm_repair_dual_select.py
python research/evaluations/rtm_repair_dual_utility.py
python research/evaluations/rtm_repair_dual_check.py
python research/evaluations/rtm_repair_dual_regret.py
python research/evaluations/rtm_repair_cause_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cause_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cause_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_cause_plan.py
python research/evaluations/rtm_repair_cause_observe.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cause_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cause_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_cause_policy.py
python research/evaluations/rtm_repair_cause_probe.py
python research/evaluations/rtm_repair_cause_score.py
PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_cause_verify.py
python research/evaluations/rtm_repair_cause_audit.py
python research/evaluations/rtm_repair_cause_support.py
python research/evaluations/rtm_repair_cause_limit.py
python research/evaluations/rtm_repair_cause_mixed.py
python research/evaluations/rtm_repair_cause_confirm.py
python research/evaluations/rtm_repair_cause_balance.py
python research/evaluations/rtm_repair_cause_shift.py
python research/evaluations/rtm_repair_cause_check.py
python research/evaluations/rtm_repair_transfer_channel.py
python research/evaluations/rtm_repair_transfer_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_transfer_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_transfer_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_transfer_policy.py
python research/evaluations/rtm_repair_transfer_score.py
python research/evaluations/rtm_repair_transfer_verify.py
python research/evaluations/rtm_repair_transfer_trust.py
python research/evaluations/rtm_repair_transfer_separate.py
python research/evaluations/rtm_repair_transfer_product.py
python research/evaluations/rtm_repair_transfer_bound.py
python research/evaluations/rtm_repair_focus_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_focus_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_focus_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_focus_train.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_focus_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_focus_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_focus_policy.py
python research/evaluations/rtm_repair_focus_probe.py
python research/evaluations/rtm_repair_focus_score.py
PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_focus_verify.py
python research/evaluations/rtm_repair_focus_trust.py
python research/evaluations/rtm_repair_focus_matched.py
python research/evaluations/rtm_repair_focus_reverse.py
python research/evaluations/rtm_repair_focus_drift.py
python research/evaluations/rtm_repair_focus_history.py
python research/evaluations/rtm_repair_focus_adapt.py
python research/evaluations/rtm_repair_focus_direct.py
python research/evaluations/rtm_repair_focus_audit.py
python research/evaluations/rtm_repair_reweight_channel.py
python research/evaluations/rtm_repair_reweight_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweight_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweight_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweight_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweight_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_reweight_policy.py
python research/evaluations/rtm_repair_reweight_score.py
PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_reweight_verify.py
python research/evaluations/rtm_repair_reweight_reverse.py
python research/evaluations/rtm_repair_reweight_split.py
python research/evaluations/rtm_repair_reweight_cluster.py
python research/evaluations/rtm_repair_reweight_check.py
python research/evaluations/rtm_repair_reweight_opposite.py
python research/evaluations/rtm_repair_reweight_rank.py
python research/evaluations/rtm_repair_reweight_proof.py
python research/evaluations/rtm_repair_priority_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_priority_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_priority_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_priority_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_priority_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_priority_policy.py
python research/evaluations/rtm_repair_priority_score.py
python research/evaluations/rtm_repair_priority_compare.py
python research/evaluations/rtm_repair_priority_verify.py
python research/evaluations/rtm_repair_factor_mixture.py
python research/evaluations/rtm_repair_factor_score.py
python research/evaluations/rtm_repair_factor_select.py
python research/evaluations/rtm_repair_factor_verify.py
python research/evaluations/rtm_repair_source_mass.py
python research/evaluations/rtm_repair_source_bound.py
python research/evaluations/rtm_repair_source_route.py
python research/evaluations/rtm_repair_source_pairs.py
python research/evaluations/rtm_repair_ordered_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordered_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordered_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_ordered_sample.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordered_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordered_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_ordered_policy.py
python research/evaluations/rtm_repair_ordered_score.py
python research/evaluations/rtm_repair_ordered_cluster.py
python research/evaluations/rtm_repair_ordered_conflict.py
python research/evaluations/rtm_repair_ordered_restore.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_ordered_verify.py
python research/evaluations/rtm_repair_odd_policy.py
python research/evaluations/rtm_repair_odd_score.py
python research/evaluations/rtm_repair_odd_response.py
python research/evaluations/rtm_repair_odd_gap.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_odd_verify.py
python research/evaluations/rtm_repair_routing_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_routing_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_routing_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_routing_probe.py
python research/evaluations/rtm_repair_routing_sample.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_routing_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_routing_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_routing_policy.py
python research/evaluations/rtm_repair_routing_score.py
python research/evaluations/rtm_repair_routing_conflict.py
python research/evaluations/rtm_repair_routing_focus.py
python research/evaluations/rtm_repair_routing_cluster.py
python research/evaluations/rtm_repair_routing_audit.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_routing_verify.py
python research/evaluations/rtm_repair_temper_scale.py
python research/evaluations/rtm_repair_temper_policy.py
python research/evaluations/rtm_repair_temper_score.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_temper_verify.py
python research/evaluations/rtm_repair_intent_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_intent_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_intent_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_intent_policy.py
python research/evaluations/rtm_repair_intent_score.py
python research/evaluations/rtm_repair_intent_outcome.py
python research/evaluations/rtm_repair_intent_threshold.py
python research/evaluations/rtm_repair_intent_audit.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_intent_verify.py
python research/evaluations/rtm_repair_contrastive_bound.py
python research/evaluations/rtm_repair_contrastive_fit.py
python research/evaluations/rtm_repair_contrastive_score.py
python research/evaluations/rtm_repair_contrastive_pair.py
python research/evaluations/rtm_repair_contrastive_verify.py
python research/evaluations/rtm_repair_directive_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_directive_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_directive_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_directive_policy.py
python research/evaluations/rtm_repair_directive_score.py
python research/evaluations/rtm_repair_directive_outcome.py
python research/evaluations/rtm_repair_directive_budget.py
python research/evaluations/rtm_repair_directive_audit.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_directive_verify.py
python research/evaluations/rtm_repair_recheck_match.py
python research/evaluations/rtm_repair_recheck_policy.py
python research/evaluations/rtm_repair_recheck_score.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_recheck_verify.py
python research/evaluations/rtm_repair_recheck_detect.py
python research/evaluations/rtm_repair_recheck_value.py
python research/evaluations/rtm_repair_allocation_policy.py
python research/evaluations/rtm_repair_allocation_score.py
python research/evaluations/rtm_repair_allocation_uncertainty.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_allocation_verify.py
python research/evaluations/rtm_repair_equivariant_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_equivariant_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_equivariant_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_equivariant_sample.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_equivariant_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_equivariant_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_equivariant_policy.py
python research/evaluations/rtm_repair_equivariant_score.py
python research/evaluations/rtm_repair_equivariant_symmetry.py
python research/evaluations/rtm_repair_equivariant_audit.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_equivariant_verify.py
python research/evaluations/rtm_repair_equivariant_check.py
python research/evaluations/rtm_repair_equivariant_damage.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_equivariant_replay.py
python research/evaluations/rtm_repair_equivariant_ceiling.py
python research/evaluations/rtm_repair_equivariant_rank.py
python research/evaluations/rtm_repair_equivariant_value.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_equivariant_enumerate.py
python research/evaluations/rtm_repair_equivariant_oracle.py
python research/evaluations/rtm_repair_drift_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_drift_stream.py
python research/evaluations/rtm_repair_drift_trust.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_drift_policy.py
python research/evaluations/rtm_repair_drift_score.py
python research/evaluations/rtm_repair_drift_phase.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_drift_audit.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_drift_verify.py
python research/evaluations/rtm_repair_drift_uncertainty.py
python research/evaluations/rtm_repair_drift_cost.py
python research/evaluations/rtm_repair_drift_belief.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT" --belief
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT" --belief
python research/evaluations/rtm_repair_drift_alternative.py
python research/evaluations/rtm_repair_drift_effect.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_drift_confirm.py
python research/evaluations/rtm_repair_drift_channels.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT" --channels
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT" --channels
python research/evaluations/rtm_repair_drift_ablate.py
python research/evaluations/rtm_repair_drift_compare.py
python research/evaluations/rtm_repair_drift_switch.py
python research/evaluations/rtm_repair_drift_resample.py
# PYTHONPATH=tests:research/evaluations python research/evaluations/rtm_repair_drift_validate.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_live.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_drift_live.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_drift_replay.py
python research/evaluations/rtm_repair_tied_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tied_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tied_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_tied_stream.py
python research/evaluations/rtm_repair_tied_trust.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tied_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tied_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_tied_policy.py
python research/evaluations/rtm_repair_tied_score.py
python research/evaluations/rtm_repair_tied_factor.py
python research/evaluations/rtm_repair_tied_conflict.py
# PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_tied_audit.py
# PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_tied_verify.py
python research/evaluations/rtm_repair_tied_uncertainty.py
python research/evaluations/rtm_repair_tied_budget.py
python research/evaluations/rtm_repair_tied_general.py
python research/evaluations/rtm_repair_substitute_stream.py
python research/evaluations/rtm_repair_substitute_check.py
python research/evaluations/rtm_repair_substitute_policy.py
python research/evaluations/rtm_repair_substitute_score.py
python research/evaluations/rtm_repair_substitute_identify.py
python research/evaluations/rtm_repair_substitute_phase.py
python research/evaluations/rtm_repair_substitute_uncertainty.py
# PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_substitute_verify.py
python research/evaluations/rtm_repair_replica_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_replica_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_replica_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_replica_stream.py
python research/evaluations/rtm_repair_replica_trust.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_replica_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_replica_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_replica_gate.py
python research/evaluations/rtm_repair_replica_policy.py
python research/evaluations/rtm_repair_replica_score.py
python research/evaluations/rtm_repair_replica_activation.py
python research/evaluations/rtm_repair_replica_harm.py
python research/evaluations/rtm_repair_replica_transfer.py
# PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_replica_audit.py
# PYTHONPATH=.:tests:research/runtime:research/evaluations python research/evaluations/rtm_repair_replica_verify.py
python research/evaluations/rtm_repair_replica_uncertainty.py
python research/evaluations/rtm_repair_replica_budget.py
python research/evaluations/rtm_repair_replica_restore.py
python research/evaluations/rtm_repair_ordinal_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordinal_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ordinal_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_ordinal_policy.py
python research/evaluations/rtm_repair_ordinal_score.py
python research/evaluations/rtm_repair_ordinal_verify.py
python research/evaluations/rtm_repair_criteria_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_criteria_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_criteria_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_criteria_policy.py
python research/evaluations/rtm_repair_criteria_score.py
python research/evaluations/rtm_repair_criteria_factor.py
python research/evaluations/rtm_repair_criteria_verify.py
python research/evaluations/rtm_repair_criteria_uncertainty.py
python research/evaluations/rtm_repair_span_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_span_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_span_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_span_gate.py
python research/evaluations/rtm_repair_span_accuracy.py
python research/evaluations/rtm_repair_span_uncertainty.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_span_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_span_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_span_policy.py
python research/evaluations/rtm_repair_span_score.py
python research/evaluations/rtm_repair_span_protect.py
python research/evaluations/rtm_repair_span_verify.py
python research/evaluations/rtm_repair_span_paths.py
python research/evaluations/rtm_repair_span_decision.py
python research/evaluations/rtm_repair_span_paired.py
python research/evaluations/rtm_repair_span_intent.py
python research/evaluations/rtm_repair_span_contrast.py
python research/evaluations/rtm_repair_span_gain.py
python research/evaluations/rtm_repair_span_bound.py
python research/evaluations/rtm_repair_span_check.py
python research/evaluations/rtm_repair_span_room.py
python research/evaluations/rtm_repair_span_minimum.py
python research/evaluations/rtm_repair_span_necessary.py
python research/evaluations/rtm_repair_guard_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_guard_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_guard_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_guard_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_guard_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_guard_policy.py
python research/evaluations/rtm_repair_guard_score.py
python research/evaluations/rtm_repair_guard_verify.py
python research/evaluations/rtm_repair_guard_paths.py
python research/evaluations/rtm_repair_guard_decision.py
python research/evaluations/rtm_repair_guard_residual.py
python research/evaluations/rtm_repair_guard_bound.py
python research/evaluations/rtm_repair_guard_retention.py
python research/evaluations/rtm_repair_orderprobe_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_orderprobe_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_orderprobe_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_orderprobe_gate.py
python research/evaluations/rtm_repair_orderprobe_accuracy.py
python research/evaluations/rtm_repair_orderprobe_replay.py
python research/evaluations/rtm_repair_orderprobe_verify.py
python research/evaluations/rtm_repair_orderprobe_decision.py
python research/evaluations/rtm_repair_orderprobe_grid.py
python research/evaluations/rtm_repair_orderprobe_frontier.py
python research/evaluations/rtm_repair_orderprobe_dual.py
python research/evaluations/rtm_repair_orderprobe_exposure.py
python research/evaluations/rtm_repair_orderprobe_summary.py
python research/evaluations/rtm_repair_orderprobe_strength.py
python research/evaluations/rtm_repair_orderprobe_expanded.py
python research/evaluations/rtm_repair_orderprobe_leave.py
python research/evaluations/rtm_repair_orderprobe_challenge.py
python research/evaluations/rtm_repair_crossbody_data.py
python research/evaluations/rtm_repair_obedience_replay.py
python research/evaluations/rtm_repair_obedience_bound.py
python research/evaluations/rtm_repair_obedience_check.py
python research/evaluations/rtm_repair_retrust_search.py
python research/evaluations/rtm_repair_retrust_select.py
python research/evaluations/rtm_repair_retrust_stream.py
python research/evaluations/rtm_repair_retrust_predict.py
python research/evaluations/rtm_repair_retrust_score.py
python research/evaluations/rtm_repair_retrust_verify.py
python research/evaluations/rtm_repair_retrust_decision.py
python research/evaluations/rtm_repair_retime_stream.py
python research/evaluations/rtm_repair_retime_evidence.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_crossbody_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_nextcheck_bank.py
python research/evaluations/rtm_repair_nextcheck_select.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_crossbody_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_nextcheck_stream.py
python research/evaluations/rtm_repair_nextcheck_predict.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_retime_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_nextcheck_score.py
python research/evaluations/rtm_repair_nextcheck_verify.py
python research/evaluations/rtm_repair_nextcheck_paths.py
python research/evaluations/rtm_repair_nextcheck_decision.py
python research/evaluations/rtm_repair_rebind_stream.py
python research/evaluations/rtm_repair_rebind_predict.py
python research/evaluations/rtm_repair_rebind_score.py
python research/evaluations/rtm_repair_rebind_verify.py
python research/evaluations/rtm_repair_rebind_paths.py
python research/evaluations/rtm_repair_rebind_decision.py
python research/evaluations/rtm_repair_bitprobe_stream.py
python research/evaluations/rtm_repair_bitprobe_predict.py
python research/evaluations/rtm_repair_bitprobe_score.py
python research/evaluations/rtm_repair_bitprobe_verify.py
python research/evaluations/rtm_repair_bitprobe_paths.py
python research/evaluations/rtm_repair_bitprobe_decision.py
python research/evaluations/rtm_repair_switchboard_data.py
python research/evaluations/rtm_repair_switchboard_policy.py
python research/evaluations/rtm_repair_switchboard_revise.py
python research/evaluations/rtm_repair_switchboard_score.py
python research/evaluations/rtm_repair_switchboard_audit.py
python research/evaluations/rtm_repair_switchboard_paths.py
python research/evaluations/rtm_repair_switchboard_decision.py
python research/evaluations/rtm_repair_switchboard_detail.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_crossbody_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_fanout_data.py
python research/evaluations/rtm_repair_fanout_predict.py
python research/evaluations/rtm_repair_fanout_score.py
python research/evaluations/rtm_repair_fanout_verify.py
python research/evaluations/rtm_repair_fanout_paths.py
python research/evaluations/rtm_repair_fanout_decision.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_crossbody_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_crossbody_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_retime_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_retime_policy.py
python research/evaluations/rtm_repair_crossbody_score.py
python research/evaluations/rtm_repair_crossbody_verify.py
python research/evaluations/rtm_repair_crossbody_frontier.py
python research/evaluations/rtm_repair_crossbody_paths.py
python research/evaluations/rtm_repair_crossbody_decision.py
python research/evaluations/rtm_repair_retime_score.py
python research/evaluations/rtm_repair_retime_verify.py
python research/evaluations/rtm_repair_retime_decision.py
python research/evaluations/rtm_repair_gatehold_data.py
python research/evaluations/rtm_repair_swapcheck_score.py
python research/evaluations/rtm_repair_swapcheck_verify.py
python research/evaluations/rtm_repair_swapcheck_decision.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_gatehold_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_gatehold_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_allswap_score.py
python research/evaluations/rtm_repair_allswap_verify.py
python research/evaluations/rtm_repair_allswap_decision.py
python research/evaluations/rtm_repair_relay_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_relay_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_relay_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_relay_verify.py
python research/evaluations/rtm_repair_relay_bound.py
python research/evaluations/rtm_repair_relay_decision.py
python research/evaluations/rtm_repair_partial_data.py
python research/evaluations/rtm_repair_partial_predict.py
python research/evaluations/rtm_repair_partial_score.py
python research/evaluations/rtm_repair_partial_verify.py
python research/evaluations/rtm_repair_partial_paths.py
python research/evaluations/rtm_repair_partial_decision.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_gatehold_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_gatehold_policy.py
python research/evaluations/rtm_repair_mixtrust_tune.py
python research/evaluations/rtm_repair_mixtrust_data.py
python research/evaluations/rtm_repair_mixtrust_predict.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_gatehold_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_gatehold_freeze.py
python research/evaluations/rtm_repair_gatehold_score.py
python research/evaluations/rtm_repair_gatehold_verify.py
python research/evaluations/rtm_repair_gatehold_decision.py
python research/evaluations/rtm_repair_allswap_held_score.py
python research/evaluations/rtm_repair_allswap_held_verify.py
python research/evaluations/rtm_repair_allswap_held_decision.py
python research/evaluations/rtm_repair_mixtrust_score.py
python research/evaluations/rtm_repair_mixtrust_verify.py
python research/evaluations/rtm_repair_mixtrust_paths.py
python research/evaluations/rtm_repair_mixtrust_decision.py
python research/evaluations/rtm_repair_cautious_data.py
python research/evaluations/rtm_repair_handoff_data.py
python research/evaluations/rtm_repair_handoff_predict.py
python research/evaluations/rtm_repair_handoff_score.py
python research/evaluations/rtm_repair_handoff_verify.py
python research/evaluations/rtm_repair_handoff_decision.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cautious_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cautious_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_cautious_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cautious_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_cautious_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_cautious_freeze.py
python research/evaluations/rtm_repair_cautious_score.py
python research/evaluations/rtm_repair_cautious_verify.py
python research/evaluations/rtm_repair_cautious_decision.py
python research/evaluations/rtm_repair_ceiling_bound.py
python research/evaluations/rtm_repair_ceiling_verify.py
python research/evaluations/rtm_repair_ceiling_decision.py
python research/evaluations/rtm_repair_pivot_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pivot_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pivot_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_pivot_verify.py
python research/evaluations/rtm_repair_pivot_score.py
python research/evaluations/rtm_repair_pivot_decision.py
python research/evaluations/rtm_repair_pivot_bound.py
python research/evaluations/rtm_repair_centered_stream.py
python research/evaluations/rtm_repair_centered_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_centered_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_centered_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_centered_verify.py
python research/evaluations/rtm_repair_centered_score.py
python research/evaluations/rtm_repair_centered_decision.py
python research/evaluations/rtm_repair_centered_bound.py
python research/evaluations/rtm_repair_outcome_past.py
python research/evaluations/rtm_repair_outcome_stream.py
python research/evaluations/rtm_repair_outcome_policy.py
python research/evaluations/rtm_repair_outcome_score.py
python research/evaluations/rtm_repair_outcome_verify.py
python research/evaluations/rtm_repair_outcome_decision.py
python research/evaluations/rtm_repair_hazard_stream.py
python research/evaluations/rtm_repair_hazard_policy.py
python research/evaluations/rtm_repair_hazard_score.py
python research/evaluations/rtm_repair_hazard_verify.py
python research/evaluations/rtm_repair_hazard_decision.py
python research/evaluations/rtm_repair_keymatch_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keymatch_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keymatch_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_keymatch_score.py
python research/evaluations/rtm_repair_keymatch_verify.py
python research/evaluations/rtm_repair_keymatch_decision.py
python research/evaluations/rtm_repair_keymatch_diagnostic.py
python research/evaluations/rtm_repair_keyfit_policy.py
python research/evaluations/rtm_repair_keyfit_score.py
python research/evaluations/rtm_repair_keyfit_verify.py
python research/evaluations/rtm_repair_keyfit_decision.py
python research/evaluations/rtm_repair_contrast_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_contrast_capture.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_contrast_capture.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_contrast_policy.py
python research/evaluations/rtm_repair_contrast_score.py
python research/evaluations/rtm_repair_contrast_verify.py
python research/evaluations/rtm_repair_contrast_decision.py
python research/evaluations/rtm_repair_impulse_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_impulse_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_impulse_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_impulse_policy.py
python research/evaluations/rtm_repair_impulse_score.py
python research/evaluations/rtm_repair_impulse_verify.py
python research/evaluations/rtm_repair_impulse_decision.py
python research/evaluations/rtm_repair_envelope_bound.py
python research/evaluations/rtm_repair_envelope_verify.py
python research/evaluations/rtm_repair_pairwrite_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pairwrite_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pairwrite_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_pairwrite_policy.py
python research/evaluations/rtm_repair_pairwrite_score.py
python research/evaluations/rtm_repair_pairwrite_verify.py
python research/evaluations/rtm_repair_pairwrite_decision.py
python research/evaluations/rtm_repair_dualcheck_data.py
# R6852 invalid before scoring. Use its archived arrays for the correction audit. Original script at e6d8b220.
python research/evaluations/rtm_repair_dualcheck_aligned.py
python research/evaluations/rtm_repair_dualcheck_verify.py
python research/evaluations/rtm_repair_dualcheck_score.py
python research/evaluations/rtm_repair_dualcheck_decision.py
python research/evaluations/rtm_repair_parity_bound.py
python research/evaluations/rtm_repair_parity_policy.py
python research/evaluations/rtm_repair_parity_score.py
python research/evaluations/rtm_repair_parity_verify.py
python research/evaluations/rtm_repair_parity_decision.py
python research/evaluations/rtm_repair_poolrisk_data.py
python research/evaluations/rtm_repair_poolrisk_design.py
python research/evaluations/rtm_repair_poolrisk_policy.py
python research/evaluations/rtm_repair_poolrisk_verify.py
python research/evaluations/rtm_repair_poolrisk_score.py
python research/evaluations/rtm_repair_poolrisk_decision.py
python research/evaluations/rtm_repair_riskwrite_data.py
python research/evaluations/rtm_repair_riskwrite_inputs.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_riskwrite_run.py qwen "$QWEN_DIR" research/results "$NEW_OUTPUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_riskwrite_run.py gemma "$GEMMA_DIR" research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_riskwrite_policy.py
python research/evaluations/rtm_repair_riskwrite_score.py
python research/evaluations/rtm_repair_riskwrite_verify.py
python research/evaluations/rtm_repair_riskwrite_decision.py
python research/evaluations/rtm_repair_gramread_cache.py
python research/evaluations/rtm_repair_gramread_policy.py
python research/evaluations/rtm_repair_gramread_verify.py
# Recompute R6879–7311 without modifying committed files.
python research/evaluations/rtm_repair_reproduce.py
# Optional frozen model captures. Use separate empty output folders.
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_binding_run.py qwen "$QWEN_DIR" research/results "$NEW_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_binding_run.py gemma "$GEMMA_DIR" research/results "$NEW_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_strength_run.py "$GEMMA_DIR" research/results "$NEW_STRENGTH_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dispatch_run.py qwen "$QWEN_DIR" research/results "$NEW_DISPATCH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_dispatch_run.py gemma "$GEMMA_DIR" research/results "$NEW_DISPATCH_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_slotread_run.py qwen "$QWEN_DIR" research/results "$NEW_SLOT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_slotread_run.py gemma "$GEMMA_DIR" research/results "$NEW_SLOT_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_slotrepeat_run.py qwen "$QWEN_DIR" research/results "$NEW_REPEAT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_slotrepeat_run.py gemma "$GEMMA_DIR" research/results "$NEW_REPEAT_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_canary_run.py qwen "$QWEN_DIR" research/results "$NEW_CANARY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_canary_run.py gemma "$GEMMA_DIR" research/results "$NEW_CANARY_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_relaytest_run.py qwen "$QWEN_DIR" research/results "$NEW_RELAYTEST_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_relaytest_run.py gemma "$GEMMA_DIR" research/results "$NEW_RELAYTEST_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_anchorway_run.py qwen "$QWEN_DIR" research/results "$NEW_ANCHORWAY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_anchorway_run.py gemma "$GEMMA_DIR" research/results "$NEW_ANCHORWAY_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_anchorkey_run.py qwen "$QWEN_DIR" research/results "$NEW_ANCHORKEY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_anchorkey_run.py gemma "$GEMMA_DIR" research/results "$NEW_ANCHORKEY_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_glass_run.py qwen "$QWEN_DIR" research/results "$NEW_GLASS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_glass_run.py gemma "$GEMMA_DIR" research/results "$NEW_GLASS_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_transferpanel_run.py qwen "$QWEN_DIR" research/results "$NEW_TRANSFER_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_transferpanel_run.py gemma "$GEMMA_DIR" research/results "$NEW_TRANSFER_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_rolepanel_run.py qwen "$QWEN_DIR" research/results "$NEW_ROLE_PANEL_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_rolepanel_run.py gemma "$GEMMA_DIR" research/results "$NEW_ROLE_PANEL_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_langpair_run.py qwen "$QWEN_DIR" research/results "$NEW_LANGUAGE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_langpair_run.py gemma "$GEMMA_DIR" research/results "$NEW_LANGUAGE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_plainbind_run.py qwen "$QWEN_DIR" research/results "$NEW_PLAIN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_plainbind_run.py gemma "$GEMMA_DIR" research/results "$NEW_PLAIN_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_aliasbind_run.py qwen "$QWEN_DIR" research/results "$NEW_ALIAS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_aliasbind_run.py gemma "$GEMMA_DIR" research/results "$NEW_ALIAS_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_casewrite_run.py qwen "$QWEN_DIR" research/results "$NEW_CASE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_casewrite_run.py gemma "$GEMMA_DIR" research/results "$NEW_CASE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_casetransfer_run.py qwen "$QWEN_DIR" research/results "$NEW_CASE_TRANSFER_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_casetransfer_run.py gemma "$GEMMA_DIR" research/results "$NEW_CASE_TRANSFER_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_iodelta_run.py qwen "$QWEN_DIR" research/results "$NEW_IODELTA_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_iodelta_run.py gemma "$GEMMA_DIR" research/results "$NEW_IODELTA_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_axisprobe_run.py qwen "$QWEN_DIR" research/results "$NEW_AXISPROBE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_axisprobe_run.py gemma "$GEMMA_DIR" research/results "$NEW_AXISPROBE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_unique_run.py qwen "$QWEN_DIR" research/results "$NEW_UNIQUE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_unique_run.py gemma "$GEMMA_DIR" research/results "$NEW_UNIQUE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tagbank_run.py qwen "$QWEN_DIR" research/results "$NEW_TAGBANK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_tagbank_run.py gemma "$GEMMA_DIR" research/results "$NEW_TAGBANK_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reliant_run.py qwen "$QWEN_DIR" research/results "$NEW_RELIANT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reliant_run.py gemma "$GEMMA_DIR" research/results "$NEW_RELIANT_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_farbank_run.py qwen "$QWEN_DIR" research/results "$NEW_FARBANK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_farbank_run.py gemma "$GEMMA_DIR" research/results "$NEW_FARBANK_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_freshtrust_run.py qwen "$QWEN_DIR" research/results "$NEW_FRESHTRUST_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_freshtrust_run.py gemma "$GEMMA_DIR" research/results "$NEW_FRESHTRUST_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_followon_run.py qwen "$QWEN_DIR" research/results "$NEW_FOLLOWON_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_followon_run.py gemma "$GEMMA_DIR" research/results "$NEW_FOLLOWON_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_blindpair_run.py qwen "$QWEN_DIR" research/results "$NEW_BLINDPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_blindpair_run.py gemma "$GEMMA_DIR" research/results "$NEW_BLINDPAIR_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_querybank_run.py qwen "$QWEN_DIR" research/results "$NEW_QUERYBANK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_querybank_run.py gemma "$GEMMA_DIR" research/results "$NEW_QUERYBANK_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_latepair_run.py qwen "$QWEN_DIR" research/results "$NEW_LATEPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_latepair_run.py gemma "$GEMMA_DIR" research/results "$NEW_LATEPAIR_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_repeatlate_run.py qwen "$QWEN_DIR" research/results "$NEW_REPEATLATE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_repeatlate_run.py gemma "$GEMMA_DIR" research/results "$NEW_REPEATLATE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_valuelate_run.py qwen "$QWEN_DIR" research/results "$NEW_VALUELATE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_valuelate_run.py gemma "$GEMMA_DIR" research/results "$NEW_VALUELATE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_livevalue_run.py qwen "$QWEN_DIR" research/results "$NEW_LIVEVALUE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_livevalue_run.py gemma "$GEMMA_DIR" research/results "$NEW_LIVEVALUE_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_queryshift_run.py qwen "$QWEN_DIR" research/results "$NEW_QUERYSHIFT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_queryshift_run.py gemma "$GEMMA_DIR" research/results "$NEW_QUERYSHIFT_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweigh_run.py qwen "$QWEN_DIR" research/results "$NEW_REWEIGH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_reweigh_run.py gemma "$GEMMA_DIR" research/results "$NEW_REWEIGH_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_queryfit_run.py qwen "$QWEN_DIR" research/results "$NEW_QUERYFIT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_queryfit_run.py gemma "$GEMMA_DIR" research/results "$NEW_QUERYFIT_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_grounded_run.py qwen "$QWEN_DIR" research/results "$NEW_GROUNDED_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_grounded_run.py gemma "$GEMMA_DIR" research/results "$NEW_GROUNDED_GEMMA_OUT"
python research/evaluations/rtm_repair_pairspan_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pairspan_run.py qwen "$QWEN_DIR" research/results "$NEW_PAIRSPAN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_pairspan_run.py gemma "$GEMMA_DIR" research/results "$NEW_PAIRSPAN_GEMMA_OUT"
python research/evaluations/rtm_repair_pairspan_policy.py
python research/evaluations/rtm_repair_breakpoint_policy.py
python research/evaluations/rtm_repair_peercheck_policy.py
python research/evaluations/rtm_repair_pairspan_score.py
python research/evaluations/rtm_repair_pairspan_verify.py
python research/evaluations/rtm_repair_breakpoint_score.py
python research/evaluations/rtm_repair_breakpoint_verify.py
python research/evaluations/rtm_repair_peercheck_score.py
python research/evaluations/rtm_repair_peercheck_verify.py
python research/evaluations/rtm_repair_originprobe_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_originprobe_run.py qwen "$QWEN_DIR" research/results "$NEW_ORIGINPROBE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_originprobe_run.py gemma "$GEMMA_DIR" research/results "$NEW_ORIGINPROBE_GEMMA_OUT"
python research/evaluations/rtm_repair_originprobe_policy.py
python research/evaluations/rtm_repair_monitorfit_policy.py
python research/evaluations/rtm_repair_twinprobe_policy.py
python research/evaluations/rtm_repair_ordercue_policy.py
python research/evaluations/rtm_repair_originprobe_score.py
python research/evaluations/rtm_repair_originprobe_verify.py
python research/evaluations/rtm_repair_monitorfit_score.py
python research/evaluations/rtm_repair_monitorfit_verify.py
python research/evaluations/rtm_repair_twinprobe_score.py
python research/evaluations/rtm_repair_twinprobe_verify.py
python research/evaluations/rtm_repair_ordercue_score.py
python research/evaluations/rtm_repair_ordercue_verify.py
python research/evaluations/rtm_repair_ruleprobe_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ruleprobe_run.py qwen "$QWEN_DIR" research/results "$NEW_RULEPROBE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_ruleprobe_run.py gemma "$GEMMA_DIR" research/results "$NEW_RULEPROBE_GEMMA_OUT"
python research/evaluations/rtm_repair_ruleprobe_policy.py
python research/evaluations/rtm_repair_rulefactor_policy.py
python research/evaluations/rtm_repair_ruletrust_policy.py
python research/evaluations/rtm_repair_ruleprobe_score.py
python research/evaluations/rtm_repair_ruleprobe_verify.py
python research/evaluations/rtm_repair_rulefactor_score.py
python research/evaluations/rtm_repair_rulefactor_verify.py
python research/evaluations/rtm_repair_ruletrust_score.py
python research/evaluations/rtm_repair_ruletrust_verify.py
python research/evaluations/rtm_repair_ruleonce_policy.py
python research/evaluations/rtm_repair_ruleonce_score.py
python research/evaluations/rtm_repair_ruleonce_verify.py
python research/evaluations/rtm_repair_rulefresh_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_rulefresh_run.py qwen "$QWEN_DIR" research/results "$NEW_RULEFRESH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_rulefresh_run.py gemma "$GEMMA_DIR" research/results "$NEW_RULEFRESH_GEMMA_OUT"
python research/evaluations/rtm_repair_rulefresh_policy.py
python research/evaluations/rtm_repair_ruletiming_policy.py
python research/evaluations/rtm_repair_rulebatch_policy.py
python research/evaluations/rtm_repair_rulefresh_score.py
python research/evaluations/rtm_repair_rulefresh_verify.py
python research/evaluations/rtm_repair_ruletiming_score.py
python research/evaluations/rtm_repair_ruletiming_verify.py
python research/evaluations/rtm_repair_rulebatch_score.py
python research/evaluations/rtm_repair_rulebatch_verify.py
python research/evaluations/rtm_repair_ruletransfer_policy.py
python research/evaluations/rtm_repair_ruletransfer_score.py
python research/evaluations/rtm_repair_ruletransfer_verify.py
python research/evaluations/rtm_repair_forward_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_forward_run.py qwen "$QWEN_DIR" research/results "$NEW_FORWARD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_forward_run.py gemma "$GEMMA_DIR" research/results "$NEW_FORWARD_GEMMA_OUT"
python research/evaluations/rtm_repair_forward_policy.py
python research/evaluations/rtm_repair_forwardhalf_policy.py
python research/evaluations/rtm_repair_forwardsource_policy.py
python research/evaluations/rtm_repair_forwardthird_policy.py
python research/evaluations/rtm_repair_forward_score.py
python research/evaluations/rtm_repair_forward_verify.py
python research/evaluations/rtm_repair_forwardhalf_score.py
python research/evaluations/rtm_repair_forwardhalf_verify.py
python research/evaluations/rtm_repair_forwardsource_score.py
python research/evaluations/rtm_repair_forwardsource_verify.py
python research/evaluations/rtm_repair_forwardthird_score.py
python research/evaluations/rtm_repair_forwardthird_verify.py
python research/evaluations/rtm_repair_keyuse_data.py
python research/evaluations/rtm_repair_forwardguard_policy.py
python research/evaluations/rtm_repair_forwardrisk_policy.py
python research/evaluations/rtm_repair_forwardguard_score.py
python research/evaluations/rtm_repair_forwardguard_verify.py
python research/evaluations/rtm_repair_forwardrisk_score.py
python research/evaluations/rtm_repair_forwardrisk_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keyuse_run.py qwen "$QWEN_DIR" research/results "$NEW_KEYUSE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keyuse_run.py gemma "$GEMMA_DIR" research/results "$NEW_KEYUSE_GEMMA_OUT"
python research/evaluations/rtm_repair_keyuse_policy.py
python research/evaluations/rtm_repair_keyuse_score.py
python research/evaluations/rtm_repair_keyuse_verify.py
python research/evaluations/rtm_repair_keycontrast_policy.py
python research/evaluations/rtm_repair_keycontrast_score.py
python research/evaluations/rtm_repair_keycontrast_verify.py
python research/evaluations/rtm_repair_keycopy_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keycopy_run.py qwen "$QWEN_DIR" research/results "$NEW_KEYCOPY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_keycopy_run.py gemma "$GEMMA_DIR" research/results "$NEW_KEYCOPY_GEMMA_OUT"
python research/evaluations/rtm_repair_keycopy_policy.py
python research/evaluations/rtm_repair_keycluster_policy.py
python research/evaluations/rtm_repair_keycopy_score.py
python research/evaluations/rtm_repair_keycopy_verify.py
python research/evaluations/rtm_repair_keycluster_score.py
python research/evaluations/rtm_repair_keycluster_verify.py
python research/evaluations/rtm_repair_keybudget_policy.py
python research/evaluations/rtm_repair_keybudget_score.py
python research/evaluations/rtm_repair_keybudget_verify.py
python research/evaluations/rtm_repair_apibind_data.py
python research/evaluations/rtm_repair_conflictaudit_policy.py
python research/evaluations/rtm_repair_auditstop_policy.py
python research/evaluations/rtm_repair_auditstop_score.py
python research/evaluations/rtm_repair_auditstop_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_apibind_run.py qwen "$QWEN_DIR" research/results "$NEW_APIBIND_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_apibind_run.py gemma "$GEMMA_DIR" research/results "$NEW_APIBIND_GEMMA_OUT"
python research/evaluations/rtm_repair_apibind_policy.py
python research/evaluations/rtm_repair_auditroute_policy.py
python research/evaluations/rtm_repair_auditbound_policy.py
python research/evaluations/rtm_repair_apibind_score.py
python research/evaluations/rtm_repair_apibind_verify.py
python research/evaluations/rtm_repair_conflictaudit_score.py
python research/evaluations/rtm_repair_conflictaudit_verify.py
python research/evaluations/rtm_repair_auditroute_score.py
python research/evaluations/rtm_repair_auditroute_verify.py
python research/evaluations/rtm_repair_auditbound_score.py
python research/evaluations/rtm_repair_auditbound_verify.py
python research/evaluations/rtm_repair_apicheck_policy.py
python research/evaluations/rtm_repair_apicheck_score.py
python research/evaluations/rtm_repair_apicheck_verify.py
python research/evaluations/rtm_repair_apibalance_policy.py
python research/evaluations/rtm_repair_apibalance_score.py
python research/evaluations/rtm_repair_apibalance_verify.py
python research/evaluations/rtm_repair_apimemo_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_apimemo_run.py qwen "$QWEN_DIR" research/results "$NEW_APIMEMO_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_apimemo_run.py gemma "$GEMMA_DIR" research/results "$NEW_APIMEMO_GEMMA_OUT"
python research/evaluations/rtm_repair_apimemo_policy.py
python research/evaluations/rtm_repair_memorecheck_policy.py
python research/evaluations/rtm_repair_memofallback_policy.py
python research/evaluations/rtm_repair_apimemo_score.py
python research/evaluations/rtm_repair_apimemo_verify.py
python research/evaluations/rtm_repair_memorecheck_score.py
python research/evaluations/rtm_repair_memorecheck_verify.py
python research/evaluations/rtm_repair_memofallback_score.py
python research/evaluations/rtm_repair_memofallback_verify.py
python research/evaluations/rtm_repair_memolearn_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolearn_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOLEARN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolearn_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOLEARN_GEMMA_OUT"
python research/evaluations/rtm_repair_memolearn_policy.py
python research/evaluations/rtm_repair_memoinfluence_policy.py
python research/evaluations/rtm_repair_memolearn_score.py
python research/evaluations/rtm_repair_memolearn_verify.py
python research/evaluations/rtm_repair_memoinfluence_score.py
python research/evaluations/rtm_repair_memoinfluence_verify.py
python research/evaluations/rtm_repair_memobounds_policy.py
python research/evaluations/rtm_repair_memobounds_score.py
python research/evaluations/rtm_repair_memobounds_verify.py
python research/evaluations/rtm_repair_memolive_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolive_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOLIVE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolive_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOLIVE_GEMMA_OUT"
python research/evaluations/rtm_repair_memolive_verify.py
python research/evaluations/rtm_repair_memoroute_data.py
python research/evaluations/rtm_repair_memoswap_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoroute_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOROUTE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoroute_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOROUTE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoroute_policy.py
python research/evaluations/rtm_repair_memoroute_score.py
python research/evaluations/rtm_repair_memoroute_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoswap_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSWAP_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoswap_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSWAP_GEMMA_OUT"
python research/evaluations/rtm_repair_memoswap_policy.py
python research/evaluations/rtm_repair_memoswap_score.py
python research/evaluations/rtm_repair_memoswap_verify.py
python research/evaluations/rtm_repair_memobind_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobind_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOBIND_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobind_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOBIND_GEMMA_OUT"
python research/evaluations/rtm_repair_memobind_policy.py
python research/evaluations/rtm_repair_memocost_data.py
python research/evaluations/rtm_repair_memobind_score.py
python research/evaluations/rtm_repair_memobind_verify.py
python research/evaluations/rtm_repair_memodelta_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocost_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOCOST_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocost_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOCOST_GEMMA_OUT"
python research/evaluations/rtm_repair_memocost_verify.py
python research/evaluations/rtm_repair_memodelta_score.py
python research/evaluations/rtm_repair_memodelta_verify.py
python research/evaluations/rtm_repair_memopos_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopos_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPOS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopos_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPOS_GEMMA_OUT"
python research/evaluations/rtm_repair_memopos_policy.py
python research/evaluations/rtm_repair_memoprior_policy.py
python research/evaluations/rtm_repair_memolimit_policy.py
python research/evaluations/rtm_repair_memocouple_policy.py
python research/evaluations/rtm_repair_memopos_score.py
python research/evaluations/rtm_repair_memopos_verify.py
python research/evaluations/rtm_repair_memoprior_score.py
python research/evaluations/rtm_repair_memoprior_verify.py
python research/evaluations/rtm_repair_memolimit_score.py
python research/evaluations/rtm_repair_memolimit_verify.py
python research/evaluations/rtm_repair_memocouple_score.py
python research/evaluations/rtm_repair_memocouple_verify.py
python research/evaluations/rtm_repair_memobranch_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobranch_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOBRANCH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobranch_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOBRANCH_GEMMA_OUT"
python research/evaluations/rtm_repair_memobranch_policy.py
python research/evaluations/rtm_repair_memoconflict_policy.py
python research/evaluations/rtm_repair_memojoint_policy.py
python research/evaluations/rtm_repair_memobranch_score.py
python research/evaluations/rtm_repair_memobranch_verify.py
python research/evaluations/rtm_repair_memoconflict_score.py
python research/evaluations/rtm_repair_memoconflict_verify.py
python research/evaluations/rtm_repair_memojoint_score.py
python research/evaluations/rtm_repair_memojoint_verify.py
python research/evaluations/rtm_repair_memocap_policy.py
python research/evaluations/rtm_repair_memocap_score.py
python research/evaluations/rtm_repair_memocap_verify.py
python research/evaluations/rtm_repair_memoabstain_policy.py
python research/evaluations/rtm_repair_memoabstain_score.py
python research/evaluations/rtm_repair_memoabstain_verify.py
python research/evaluations/rtm_repair_memofrozen_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofrozen_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFROZEN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofrozen_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFROZEN_GEMMA_OUT"
python research/evaluations/rtm_repair_memofrozen_policy.py
python research/evaluations/rtm_repair_memocert_policy.py
python research/evaluations/rtm_repair_memofrozen_score.py
python research/evaluations/rtm_repair_memofrozen_verify.py
python research/evaluations/rtm_repair_memocert_score.py
python research/evaluations/rtm_repair_memocert_verify.py
python research/evaluations/rtm_repair_memorepeat_policy.py
python research/evaluations/rtm_repair_memorepeat_score.py
python research/evaluations/rtm_repair_memorepeat_verify.py
python research/evaluations/rtm_repair_memorepeatcap_policy.py
python research/evaluations/rtm_repair_memorepeatcap_score.py
python research/evaluations/rtm_repair_memorepeatcap_verify.py
python research/evaluations/rtm_repair_memofeedback_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofeedback_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFEEDBACK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofeedback_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFEEDBACK_GEMMA_OUT"
python research/evaluations/rtm_repair_memofeedback_policy.py
python research/evaluations/rtm_repair_memoskip_policy.py
python research/evaluations/rtm_repair_memotime_policy.py
python research/evaluations/rtm_repair_memofeedback_score.py
python research/evaluations/rtm_repair_memofeedback_verify.py
python research/evaluations/rtm_repair_memoskip_score.py
python research/evaluations/rtm_repair_memoskip_verify.py
python research/evaluations/rtm_repair_memotime_score.py
python research/evaluations/rtm_repair_memotime_verify.py
python research/evaluations/rtm_repair_memoflat_policy.py
python research/evaluations/rtm_repair_memoflat_score.py
python research/evaluations/rtm_repair_memoflat_verify.py
python research/evaluations/rtm_repair_memocenter_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocenter_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOCENTER_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocenter_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOCENTER_GEMMA_OUT"
python research/evaluations/rtm_repair_memocenter_policy.py
python research/evaluations/rtm_repair_memopriority_policy.py
python research/evaluations/rtm_repair_memoskiptest_policy.py
python research/evaluations/rtm_repair_memocenter_score.py
python research/evaluations/rtm_repair_memocenter_verify.py
python research/evaluations/rtm_repair_memopriority_score.py
python research/evaluations/rtm_repair_memopriority_verify.py
python research/evaluations/rtm_repair_memoskiptest_score.py
python research/evaluations/rtm_repair_memoskiptest_verify.py
python research/evaluations/rtm_repair_memovalue_policy.py
python research/evaluations/rtm_repair_memovalue_score.py
python research/evaluations/rtm_repair_memovalue_verify.py
python research/evaluations/rtm_repair_memoselect_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoselect_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSELECT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoselect_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSELECT_GEMMA_OUT"
python research/evaluations/rtm_repair_memoselect_policy.py
python research/evaluations/rtm_repair_memoaudit_policy.py
python research/evaluations/rtm_repair_memoupdate_policy.py
python research/evaluations/rtm_repair_memoselect_score.py
python research/evaluations/rtm_repair_memoselect_verify.py
python research/evaluations/rtm_repair_memoaudit_score.py
python research/evaluations/rtm_repair_memoaudit_verify.py
python research/evaluations/rtm_repair_memoupdate_score.py
python research/evaluations/rtm_repair_memoupdate_verify.py
python research/evaluations/rtm_repair_memoveto_policy.py
python research/evaluations/rtm_repair_memoveto_score.py
python research/evaluations/rtm_repair_memoveto_verify.py
python research/evaluations/rtm_repair_memosigned_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosigned_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSIGNED_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosigned_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSIGNED_GEMMA_OUT"
python research/evaluations/rtm_repair_memosigned_policy.py
python research/evaluations/rtm_repair_memoclip_policy.py
python research/evaluations/rtm_repair_memorenew_policy.py
python research/evaluations/rtm_repair_memosigned_score.py
python research/evaluations/rtm_repair_memosigned_verify.py
python research/evaluations/rtm_repair_memoclip_score.py
python research/evaluations/rtm_repair_memoclip_verify.py
python research/evaluations/rtm_repair_memorenew_score.py
python research/evaluations/rtm_repair_memorenew_verify.py
python research/evaluations/rtm_repair_memorange_policy.py
python research/evaluations/rtm_repair_memorange_score.py
python research/evaluations/rtm_repair_memorange_verify.py
python research/evaluations/rtm_repair_memofit_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofit_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFIT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofit_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFIT_GEMMA_OUT"
python research/evaluations/rtm_repair_memofit_policy.py
python research/evaluations/rtm_repair_memoblock_policy.py
python research/evaluations/rtm_repair_memorevisit_policy.py
python research/evaluations/rtm_repair_memofit_score.py
python research/evaluations/rtm_repair_memofit_verify.py
python research/evaluations/rtm_repair_memoblock_score.py
python research/evaluations/rtm_repair_memoblock_verify.py
python research/evaluations/rtm_repair_memorevisit_score.py
python research/evaluations/rtm_repair_memorevisit_verify.py
python research/evaluations/rtm_repair_memolink_policy.py
python research/evaluations/rtm_repair_memolink_score.py
python research/evaluations/rtm_repair_memolink_verify.py
python research/evaluations/rtm_repair_memoprobe_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoprobe_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPROBE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoprobe_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPROBE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoprobe_policy.py
python research/evaluations/rtm_repair_memocause_policy.py
python research/evaluations/rtm_repair_memosingle_policy.py
python research/evaluations/rtm_repair_memoprobe_score.py
python research/evaluations/rtm_repair_memoprobe_verify.py
python research/evaluations/rtm_repair_memocause_score.py
python research/evaluations/rtm_repair_memocause_verify.py
python research/evaluations/rtm_repair_memosingle_score.py
python research/evaluations/rtm_repair_memosingle_verify.py
python research/evaluations/rtm_repair_memojoin_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memojoin_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOJOIN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memojoin_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOJOIN_GEMMA_OUT"
python research/evaluations/rtm_repair_memojoin_policy.py
python research/evaluations/rtm_repair_memodepend_policy.py
python research/evaluations/rtm_repair_memojoin_score.py
python research/evaluations/rtm_repair_memojoin_verify.py
python research/evaluations/rtm_repair_memodepend_score.py
python research/evaluations/rtm_repair_memodepend_verify.py
python research/evaluations/rtm_repair_memoodd_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoodd_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOODD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoodd_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOODD_GEMMA_OUT"
python research/evaluations/rtm_repair_memoodd_policy.py
python research/evaluations/rtm_repair_memoodd_score.py
python research/evaluations/rtm_repair_memoodd_verify.py
python research/evaluations/rtm_repair_memodisagree_policy.py
python research/evaluations/rtm_repair_memodisagree_score.py
python research/evaluations/rtm_repair_memodisagree_verify.py
python research/evaluations/rtm_repair_memoaux_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoaux_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOAUX_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoaux_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOAUX_GEMMA_OUT"
python research/evaluations/rtm_repair_memoaux_policy.py
python research/evaluations/rtm_repair_memorecent_policy.py
python research/evaluations/rtm_repair_memoaux_score.py
python research/evaluations/rtm_repair_memoaux_verify.py
python research/evaluations/rtm_repair_memorecent_score.py
python research/evaluations/rtm_repair_memorecent_verify.py
python research/evaluations/rtm_repair_memoceiling_policy.py
python research/evaluations/rtm_repair_memoceiling_score.py
python research/evaluations/rtm_repair_memoceiling_verify.py
python research/evaluations/rtm_repair_memouniform_policy.py
python research/evaluations/rtm_repair_memouniform_score.py
python research/evaluations/rtm_repair_memouniform_verify.py
python research/evaluations/rtm_repair_memonumeric_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memonumeric_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMONUMERIC_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memonumeric_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMONUMERIC_GEMMA_OUT"
python research/evaluations/rtm_repair_memonumeric_policy.py
python research/evaluations/rtm_repair_memoconfirm_policy.py
python research/evaluations/rtm_repair_memotransfer_policy.py
python research/evaluations/rtm_repair_memonumeric_score.py
python research/evaluations/rtm_repair_memonumeric_verify.py
python research/evaluations/rtm_repair_memoconfirm_score.py
python research/evaluations/rtm_repair_memoconfirm_verify.py
python research/evaluations/rtm_repair_memotransfer_score.py
python research/evaluations/rtm_repair_memotransfer_verify.py
python research/evaluations/rtm_repair_memoorbit_policy.py
python research/evaluations/rtm_repair_memoorbit_score.py
python research/evaluations/rtm_repair_memoorbit_verify.py
python research/evaluations/rtm_repair_memosymmetry_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosymmetry_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSYMMETRY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosymmetry_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSYMMETRY_GEMMA_OUT"
python research/evaluations/rtm_repair_memosymmetry_policy.py
python research/evaluations/rtm_repair_memopartial_policy.py
python research/evaluations/rtm_repair_memoforget_policy.py
python research/evaluations/rtm_repair_memosymmetry_score.py
python research/evaluations/rtm_repair_memosymmetry_verify.py
python research/evaluations/rtm_repair_memopartial_score.py
python research/evaluations/rtm_repair_memopartial_verify.py
python research/evaluations/rtm_repair_memoforget_score.py
python research/evaluations/rtm_repair_memoforget_verify.py
python research/evaluations/rtm_repair_memodisplay_policy.py
python research/evaluations/rtm_repair_memodisplay_score.py
python research/evaluations/rtm_repair_memodisplay_verify.py
python research/evaluations/rtm_repair_memofactor_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofactor_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFACTOR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofactor_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFACTOR_GEMMA_OUT"
python research/evaluations/rtm_repair_memofactor_policy.py
python research/evaluations/rtm_repair_memodrift_policy.py
python research/evaluations/rtm_repair_memoboundary_policy.py
python research/evaluations/rtm_repair_memofactor_score.py
python research/evaluations/rtm_repair_memofactor_verify.py
python research/evaluations/rtm_repair_memodrift_score.py
python research/evaluations/rtm_repair_memodrift_verify.py
python research/evaluations/rtm_repair_memoboundary_score.py
python research/evaluations/rtm_repair_memoboundary_verify.py
python research/evaluations/rtm_repair_memocaution_policy.py
python research/evaluations/rtm_repair_memocaution_score.py
python research/evaluations/rtm_repair_memocaution_verify.py
python research/evaluations/rtm_repair_memoretest_policy.py
python research/evaluations/rtm_repair_memoretest_score.py
python research/evaluations/rtm_repair_memoretest_verify.py
python research/evaluations/rtm_repair_memopolar_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopolar_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPOLAR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopolar_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPOLAR_GEMMA_OUT"
python research/evaluations/rtm_repair_memopolar_policy.py
python research/evaluations/rtm_repair_memopairvalue_policy.py
python research/evaluations/rtm_repair_memokernel_policy.py
python research/evaluations/rtm_repair_memopolar_score.py
python research/evaluations/rtm_repair_memopolar_verify.py
python research/evaluations/rtm_repair_memopairvalue_score.py
python research/evaluations/rtm_repair_memopairvalue_verify.py
python research/evaluations/rtm_repair_memokernel_score.py
python research/evaluations/rtm_repair_memokernel_verify.py
python research/evaluations/rtm_repair_memochannel_policy.py
python research/evaluations/rtm_repair_memochannel_score.py
python research/evaluations/rtm_repair_memochannel_verify.py
python research/evaluations/rtm_repair_memoselective_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoselective_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSELECTIVE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoselective_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSELECTIVE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoselective_policy.py
python research/evaluations/rtm_repair_memopairgoal_policy.py
python research/evaluations/rtm_repair_memophase_policy.py
python research/evaluations/rtm_repair_memoselective_score.py
python research/evaluations/rtm_repair_memoselective_verify.py
python research/evaluations/rtm_repair_memopairgoal_score.py
python research/evaluations/rtm_repair_memopairgoal_verify.py
python research/evaluations/rtm_repair_memophase_score.py
python research/evaluations/rtm_repair_memophase_verify.py
python research/evaluations/rtm_repair_memogap_policy.py
python research/evaluations/rtm_repair_memogap_score.py
python research/evaluations/rtm_repair_memogap_verify.py
python research/evaluations/rtm_repair_memosparse_policy.py
python research/evaluations/rtm_repair_memosparse_score.py
python research/evaluations/rtm_repair_memosparse_verify.py
python research/evaluations/rtm_repair_memocontext_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocontext_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOCONTEXT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocontext_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOCONTEXT_GEMMA_OUT"
python research/evaluations/rtm_repair_memocontext_policy.py
python research/evaluations/rtm_repair_memorefitted_policy.py
python research/evaluations/rtm_repair_memoallocation_policy.py
python research/evaluations/rtm_repair_memocontext_score.py
python research/evaluations/rtm_repair_memocontext_verify.py
python research/evaluations/rtm_repair_memorefitted_score.py
python research/evaluations/rtm_repair_memorefitted_verify.py
python research/evaluations/rtm_repair_memoallocation_score.py
python research/evaluations/rtm_repair_memoallocation_verify.py
python research/evaluations/rtm_repair_memocontext_saturation.py
python research/evaluations/rtm_repair_memoriskvalue_policy.py
python research/evaluations/rtm_repair_memoriskvalue_score.py
python research/evaluations/rtm_repair_memoriskvalue_verify.py
python research/evaluations/rtm_repair_memoresidual_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoresidual_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMORESIDUAL_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoresidual_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMORESIDUAL_GEMMA_OUT"
python research/evaluations/rtm_repair_memoresidual_policy.py
python research/evaluations/rtm_repair_memoallocshift_policy.py
python research/evaluations/rtm_repair_memoretrust_policy.py
python research/evaluations/rtm_repair_memogainrange_policy.py
python research/evaluations/rtm_repair_memoresidual_score.py
python research/evaluations/rtm_repair_memoresidual_verify.py
python research/evaluations/rtm_repair_memoallocshift_score.py
python research/evaluations/rtm_repair_memoallocshift_verify.py
python research/evaluations/rtm_repair_memoretrust_score.py
python research/evaluations/rtm_repair_memoretrust_verify.py
python research/evaluations/rtm_repair_memogainrange_score.py
python research/evaluations/rtm_repair_memogainrange_verify.py
python research/evaluations/rtm_repair_memohazardbelief_policy.py
python research/evaluations/rtm_repair_memohazardbelief_score.py
python research/evaluations/rtm_repair_memohazardbelief_verify.py
python research/evaluations/rtm_repair_memoeditmap_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoeditmap_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOEDITMAP_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoeditmap_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOEDITMAP_GEMMA_OUT"
python research/evaluations/rtm_repair_memoeditmap_policy.py
python research/evaluations/rtm_repair_memofixedref_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofixedref_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFIXEDREF_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofixedref_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFIXEDREF_GEMMA_OUT"
python research/evaluations/rtm_repair_memofixedref_policy.py
python research/evaluations/rtm_repair_memowhichside_policy.py
python research/evaluations/rtm_repair_memoeditmap_score.py
python research/evaluations/rtm_repair_memoeditmap_verify.py
python research/evaluations/rtm_repair_memofixedref_score.py
python research/evaluations/rtm_repair_memofixedref_verify.py
python research/evaluations/rtm_repair_memowhichside_score.py
python research/evaluations/rtm_repair_memowhichside_verify.py
python research/evaluations/rtm_repair_memointent_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memointent_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOINTENT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memointent_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOINTENT_GEMMA_OUT"
python research/evaluations/rtm_repair_memointent_policy.py
python research/evaluations/rtm_repair_memointentmix_policy.py
python research/evaluations/rtm_repair_memointentcheck_policy.py
python research/evaluations/rtm_repair_memointentvalue_policy.py
python research/evaluations/rtm_repair_memointent_score.py
python research/evaluations/rtm_repair_memointent_verify.py
python research/evaluations/rtm_repair_memointentmix_score.py
python research/evaluations/rtm_repair_memointentmix_verify.py
python research/evaluations/rtm_repair_memointentcheck_score.py
python research/evaluations/rtm_repair_memointentcheck_verify.py
python research/evaluations/rtm_repair_memointentvalue_score.py
python research/evaluations/rtm_repair_memointentvalue_verify.py
python research/evaluations/rtm_repair_memointentnoise_policy.py
python research/evaluations/rtm_repair_memointentnoise_score.py
python research/evaluations/rtm_repair_memointentnoise_verify.py
python research/evaluations/rtm_repair_memofield_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofield_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFIELD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofield_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFIELD_GEMMA_OUT"
python research/evaluations/rtm_repair_memofield_policy.py
python research/evaluations/rtm_repair_memofieldcheck_policy.py
python research/evaluations/rtm_repair_memofieldaudit_policy.py
python research/evaluations/rtm_repair_memofieldrepeat_policy.py
python research/evaluations/rtm_repair_memofield_score.py
python research/evaluations/rtm_repair_memofield_verify.py
python research/evaluations/rtm_repair_memofieldcheck_score.py
python research/evaluations/rtm_repair_memofieldcheck_verify.py
python research/evaluations/rtm_repair_memofieldaudit_score.py
python research/evaluations/rtm_repair_memofieldaudit_verify.py
python research/evaluations/rtm_repair_memofieldrepeat_score.py
python research/evaluations/rtm_repair_memofieldrepeat_verify.py
python research/evaluations/rtm_repair_memofieldshift_policy.py
python research/evaluations/rtm_repair_memofieldshift_score.py
python research/evaluations/rtm_repair_memofieldshift_verify.py
python research/evaluations/rtm_repair_memocalc_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocalc_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOCALC_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memocalc_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOCALC_GEMMA_OUT"
python research/evaluations/rtm_repair_memocalc_policy.py
python research/evaluations/rtm_repair_memocalctrust_policy.py
python research/evaluations/rtm_repair_memocalcvalue_policy.py
python research/evaluations/rtm_repair_memocalcaudit_policy.py
python research/evaluations/rtm_repair_memocalc_score.py
python research/evaluations/rtm_repair_memocalc_verify.py
python research/evaluations/rtm_repair_memocalctrust_score.py
python research/evaluations/rtm_repair_memocalctrust_verify.py
python research/evaluations/rtm_repair_memocalcvalue_score.py
python research/evaluations/rtm_repair_memocalcvalue_verify.py
python research/evaluations/rtm_repair_memocalcaudit_score.py
python research/evaluations/rtm_repair_memocalcaudit_verify.py
python research/evaluations/rtm_repair_memocalcselect_policy.py
python research/evaluations/rtm_repair_memocalcselect_score.py
python research/evaluations/rtm_repair_memocalcselect_verify.py
python research/evaluations/rtm_repair_memopick_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopick_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPICK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopick_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPICK_GEMMA_OUT"
python research/evaluations/rtm_repair_memopick_policy.py
python research/evaluations/rtm_repair_memopickprobe_policy.py
python research/evaluations/rtm_repair_memopickgate_policy.py
python research/evaluations/rtm_repair_memopickrisk_policy.py
python research/evaluations/rtm_repair_memopick_score.py
python research/evaluations/rtm_repair_memopick_verify.py
python research/evaluations/rtm_repair_memopickprobe_score.py
python research/evaluations/rtm_repair_memopickprobe_verify.py
python research/evaluations/rtm_repair_memopickgate_score.py
python research/evaluations/rtm_repair_memopickgate_verify.py
python research/evaluations/rtm_repair_memopickrisk_score.py
python research/evaluations/rtm_repair_memopickrisk_verify.py
python research/evaluations/rtm_repair_memopickguard_policy.py
python research/evaluations/rtm_repair_memopickguard_score.py
python research/evaluations/rtm_repair_memopickguard_verify.py
python research/evaluations/rtm_repair_memorevise_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memorevise_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOREVISE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memorevise_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOREVISE_GEMMA_OUT"
python research/evaluations/rtm_repair_memorevise_policy.py
python research/evaluations/rtm_repair_memoreviseorder_policy.py
python research/evaluations/rtm_repair_memoreviseprobe_policy.py
python research/evaluations/rtm_repair_memorevisebound_policy.py
python research/evaluations/rtm_repair_memorevisejoint_policy.py
python research/evaluations/rtm_repair_memorevise_score.py
python research/evaluations/rtm_repair_memorevise_verify.py
python research/evaluations/rtm_repair_memoreviseorder_score.py
python research/evaluations/rtm_repair_memoreviseorder_verify.py
python research/evaluations/rtm_repair_memoreviseprobe_score.py
python research/evaluations/rtm_repair_memoreviseprobe_verify.py
python research/evaluations/rtm_repair_memorevisebound_score.py
python research/evaluations/rtm_repair_memorevisebound_verify.py
python research/evaluations/rtm_repair_memorevisejoint_score.py
python research/evaluations/rtm_repair_memorevisejoint_verify.py
python research/evaluations/rtm_repair_memoreviselatest_policy.py
python research/evaluations/rtm_repair_memoreviselatest_score.py
python research/evaluations/rtm_repair_memoreviselatest_verify.py
python research/evaluations/rtm_repair_memorevisealias_policy.py
python research/evaluations/rtm_repair_memorevisealias_score.py
python research/evaluations/rtm_repair_memorevisealias_verify.py
python research/evaluations/rtm_repair_memoprecise_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoprecise_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPRECISE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoprecise_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPRECISE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoprecise_policy.py
python research/evaluations/rtm_repair_memoprecisezero_policy.py
python research/evaluations/rtm_repair_memopreciselast_policy.py
python research/evaluations/rtm_repair_memopreciseaudit_policy.py
python research/evaluations/rtm_repair_memoprecisedrift_policy.py
python research/evaluations/rtm_repair_memoprecise_score.py
python research/evaluations/rtm_repair_memoprecise_verify.py
python research/evaluations/rtm_repair_memoprecisezero_score.py
python research/evaluations/rtm_repair_memoprecisezero_verify.py
python research/evaluations/rtm_repair_memopreciselast_score.py
python research/evaluations/rtm_repair_memopreciselast_verify.py
python research/evaluations/rtm_repair_memopreciseaudit_score.py
python research/evaluations/rtm_repair_memopreciseaudit_verify.py
python research/evaluations/rtm_repair_memoprecisedrift_score.py
python research/evaluations/rtm_repair_memoprecisedrift_verify.py
python research/evaluations/rtm_repair_memomasknum_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomasknum_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOMASKNUM_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomasknum_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOMASKNUM_GEMMA_OUT"
python research/evaluations/rtm_repair_memomasknum_policy.py
python research/evaluations/rtm_repair_memomasknumorder_policy.py
python research/evaluations/rtm_repair_memomasknumskip_policy.py
python research/evaluations/rtm_repair_memomasknumshift_policy.py
python research/evaluations/rtm_repair_memomasknum_score.py
python research/evaluations/rtm_repair_memomasknum_verify.py
python research/evaluations/rtm_repair_memomasknumorder_score.py
python research/evaluations/rtm_repair_memomasknumorder_verify.py
python research/evaluations/rtm_repair_memomasknumskip_score.py
python research/evaluations/rtm_repair_memomasknumskip_verify.py
python research/evaluations/rtm_repair_memomasknumshift_score.py
python research/evaluations/rtm_repair_memomasknumshift_verify.py
python research/evaluations/rtm_repair_memomasknumbound_policy.py
python research/evaluations/rtm_repair_memomasknumbound_score.py
python research/evaluations/rtm_repair_memomasknumbound_verify.py
python research/evaluations/rtm_repair_memoparallel_data.py
python research/evaluations/rtm_repair_memoparalleldecay_policy.py
python research/evaluations/rtm_repair_memoparalleldecay_score.py
python research/evaluations/rtm_repair_memoparalleldecay_verify.py
python research/evaluations/rtm_repair_memoparallelvalue_policy.py
python research/evaluations/rtm_repair_memoparallelvalue_score.py
python research/evaluations/rtm_repair_memoparallelvalue_verify.py
python research/evaluations/rtm_repair_memopersist_data.py
python research/evaluations/rtm_repair_memopersistregret_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoparallel_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPARALLEL_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoparallel_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPARALLEL_GEMMA_OUT"
python research/evaluations/rtm_repair_memoparallel_policy.py
python research/evaluations/rtm_repair_memopersistregret_score.py
python research/evaluations/rtm_repair_memopersistregret_verify.py
python research/evaluations/rtm_repair_memoparallel_score.py
python research/evaluations/rtm_repair_memoparallel_verify.py
python research/evaluations/rtm_repair_memopersistcal_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopersist_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPERSIST_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopersist_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPERSIST_GEMMA_OUT"
python research/evaluations/rtm_repair_memopersist_policy.py
python research/evaluations/rtm_repair_memopersist_score.py
python research/evaluations/rtm_repair_memopersist_verify.py
python research/evaluations/rtm_repair_memopersistcal_score.py
python research/evaluations/rtm_repair_memopersistcal_verify.py
python research/evaluations/rtm_repair_memopersistlimit_policy.py
python research/evaluations/rtm_repair_memopersistlimit_score.py
python research/evaluations/rtm_repair_memopersistlimit_verify.py
python research/evaluations/rtm_repair_memoseparate_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoseparate_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSEPARATE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoseparate_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSEPARATE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoseparate_policy.py
python research/evaluations/rtm_repair_memoseparatecheck_policy.py
python research/evaluations/rtm_repair_memoseparaterisk_policy.py
python research/evaluations/rtm_repair_memoseparate_score.py
python research/evaluations/rtm_repair_memoseparate_verify.py
python research/evaluations/rtm_repair_memoseparatecheck_score.py
python research/evaluations/rtm_repair_memoseparatecheck_verify.py
python research/evaluations/rtm_repair_memoseparaterisk_score.py
python research/evaluations/rtm_repair_memoseparaterisk_verify.py
python research/evaluations/rtm_repair_memoseparateeffect_policy.py
python research/evaluations/rtm_repair_memoseparateeffect_score.py
python research/evaluations/rtm_repair_memoseparateeffect_verify.py
python research/evaluations/rtm_repair_memoseparaterefresh_policy.py
python research/evaluations/rtm_repair_memoseparaterefresh_score.py
python research/evaluations/rtm_repair_memoseparaterefresh_verify.py
python research/evaluations/rtm_repair_memoseparatelearn_policy.py
python research/evaluations/rtm_repair_memoseparatelearn_score.py
python research/evaluations/rtm_repair_memoseparatelearn_verify.py
python research/evaluations/rtm_repair_memotransfercheck_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotransfercheck_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTRANSFERCHECK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotransfercheck_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTRANSFERCHECK_GEMMA_OUT"
python research/evaluations/rtm_repair_memotransfercheck_policy.py
python research/evaluations/rtm_repair_memotransferaccept_policy.py
python research/evaluations/rtm_repair_memotransfercheck_score.py
python research/evaluations/rtm_repair_memotransfercheck_verify.py
python research/evaluations/rtm_repair_memotransferaccept_score.py
python research/evaluations/rtm_repair_memotransferaccept_verify.py
python research/evaluations/rtm_repair_memotransfergap_policy.py
python research/evaluations/rtm_repair_memotransfergap_score.py
python research/evaluations/rtm_repair_memotransfergap_verify.py
python research/evaluations/rtm_repair_memogatelearn_policy.py
python research/evaluations/rtm_repair_memogatehold_data.py
python research/evaluations/rtm_repair_memogatelearn_score.py
python research/evaluations/rtm_repair_memogatelearn_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memogatehold_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOGATEHOLD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memogatehold_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOGATEHOLD_GEMMA_OUT"
python research/evaluations/rtm_repair_memogatehold_policy.py
python research/evaluations/rtm_repair_memogatehold_score.py
python research/evaluations/rtm_repair_memogatehold_verify.py
python research/evaluations/rtm_repair_memogatebound_policy.py
python research/evaluations/rtm_repair_memogatebound_score.py
python research/evaluations/rtm_repair_memogatebound_verify.py
python research/evaluations/rtm_repair_memomix_policy.py
python research/evaluations/rtm_repair_memomix_score.py
python research/evaluations/rtm_repair_memomix_verify.py
python research/evaluations/rtm_repair_memofixedmix_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofixedmix_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFIXEDMIX_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofixedmix_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFIXEDMIX_GEMMA_OUT"
python research/evaluations/rtm_repair_memofixedmix_policy.py
python research/evaluations/rtm_repair_memofixedmix_score.py
python research/evaluations/rtm_repair_memofixedmix_verify.py
python research/evaluations/rtm_repair_memowitness_policy.py
python research/evaluations/rtm_repair_memowitness_score.py
python research/evaluations/rtm_repair_memowitness_verify.py
python research/evaluations/rtm_repair_memowitnesshold_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memowitnesshold_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOWITNESSHOLD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memowitnesshold_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOWITNESSHOLD_GEMMA_OUT"
python research/evaluations/rtm_repair_memowitnesshold_policy.py
python research/evaluations/rtm_repair_memowitnesscal_policy.py
python research/evaluations/rtm_repair_memowitnesshold_score.py
python research/evaluations/rtm_repair_memowitnesshold_verify.py
python research/evaluations/rtm_repair_memowitnesscal_score.py
python research/evaluations/rtm_repair_memowitnesscal_verify.py
python research/evaluations/rtm_repair_memowitnessbound_policy.py
python research/evaluations/rtm_repair_memowitnessbound_score.py
python research/evaluations/rtm_repair_memowitnessbound_verify.py
python research/evaluations/rtm_repair_memowitnessbudget_policy.py
python research/evaluations/rtm_repair_memowitnessbudget_score.py
python research/evaluations/rtm_repair_memowitnessbudget_verify.py
python research/evaluations/rtm_repair_memowitnessshift_policy.py
python research/evaluations/rtm_repair_memowitnessshift_score.py
python research/evaluations/rtm_repair_memowitnessshift_verify.py
python research/evaluations/rtm_repair_memowitnessoverlap_policy.py
python research/evaluations/rtm_repair_memowitnessoverlap_score.py
python research/evaluations/rtm_repair_memowitnessoverlap_verify.py
python research/evaluations/rtm_repair_memolane_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolane_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOLANE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolane_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOLANE_GEMMA_OUT"
python research/evaluations/rtm_repair_memolane_policy.py
python research/evaluations/rtm_repair_memolane_score.py
python research/evaluations/rtm_repair_memolane_verify.py
python research/evaluations/rtm_repair_memolaneexample_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolaneexample_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOLANEEXAMPLE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolaneexample_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOLANEEXAMPLE_GEMMA_OUT"
python research/evaluations/rtm_repair_memolaneexample_policy.py
python research/evaluations/rtm_repair_memolaneexample_score.py
python research/evaluations/rtm_repair_memolaneexample_verify.py
python research/evaluations/rtm_repair_memolaneblank_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolaneblank_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOLANEBLANK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memolaneblank_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOLANEBLANK_GEMMA_OUT"
python research/evaluations/rtm_repair_memolaneblank_policy.py
python research/evaluations/rtm_repair_memolaneblank_score.py
python research/evaluations/rtm_repair_memolaneblank_verify.py
python research/evaluations/rtm_repair_memoquotaact_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotaact_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOQUOTAACT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotaact_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOQUOTAACT_GEMMA_OUT"
python research/evaluations/rtm_repair_memoquotaact_policy.py
python research/evaluations/rtm_repair_memoquotause_policy.py
python research/evaluations/rtm_repair_memoquotaact_score.py
python research/evaluations/rtm_repair_memoquotaact_verify.py
python research/evaluations/rtm_repair_memoquotause_score.py
python research/evaluations/rtm_repair_memoquotause_verify.py
python research/evaluations/rtm_repair_memoquotapair_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotapair_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOQUOTAPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotapair_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOQUOTAPAIR_GEMMA_OUT"
python research/evaluations/rtm_repair_memoquotapair_policy.py
python research/evaluations/rtm_repair_memoquotapair_score.py
python research/evaluations/rtm_repair_memoquotapair_verify.py
python research/evaluations/rtm_repair_memoquotanear_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotanear_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOQUOTANEAR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotanear_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOQUOTANEAR_GEMMA_OUT"
python research/evaluations/rtm_repair_memoquotanear_policy.py
python research/evaluations/rtm_repair_memoquotanear_score.py
python research/evaluations/rtm_repair_memoquotanear_verify.py
python research/evaluations/rtm_repair_memoquotabatch_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotabatch_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOQUOTABATCH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotabatch_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOQUOTABATCH_GEMMA_OUT"
python research/evaluations/rtm_repair_memoquotabatch_policy.py
python research/evaluations/rtm_repair_memoquotabatch_score.py
python research/evaluations/rtm_repair_memoquotabatch_verify.py
python research/evaluations/rtm_repair_memoquotashift_policy.py
python research/evaluations/rtm_repair_memoquotashift_score.py
python research/evaluations/rtm_repair_memoquotashift_verify.py
python research/evaluations/rtm_repair_memoquotaseed_data.py
python research/evaluations/rtm_repair_memoquotaaudit_policy.py
python research/evaluations/rtm_repair_memoquotaaudit_score.py
python research/evaluations/rtm_repair_memoquotaaudit_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotaseed_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOQUOTASEED_QWEN_OUT"
python research/evaluations/rtm_repair_memoquotanow_policy.py
python research/evaluations/rtm_repair_memoquotanow_score.py
python research/evaluations/rtm_repair_memoquotanow_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoquotaseed_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOQUOTASEED_GEMMA_OUT"
python research/evaluations/rtm_repair_memoquotaseed_policy.py
python research/evaluations/rtm_repair_memoquotapanel_policy.py
python research/evaluations/rtm_repair_memoquotaseed_score.py
python research/evaluations/rtm_repair_memoquotaseed_verify.py
python research/evaluations/rtm_repair_memoquotapanel_score.py
python research/evaluations/rtm_repair_memoquotapanel_verify.py
python research/evaluations/rtm_repair_memotopic_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotopic_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTOPIC_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotopic_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTOPIC_GEMMA_OUT"
python research/evaluations/rtm_repair_memotopic_policy.py
python research/evaluations/rtm_repair_memotopicroute_policy.py
python research/evaluations/rtm_repair_memotopiccheck_policy.py
python research/evaluations/rtm_repair_memotopicfresh_data.py
python research/evaluations/rtm_repair_memotopic_score.py
python research/evaluations/rtm_repair_memotopic_verify.py
python research/evaluations/rtm_repair_memotopicroute_score.py
python research/evaluations/rtm_repair_memotopicroute_verify.py
python research/evaluations/rtm_repair_memotopiccheck_score.py
python research/evaluations/rtm_repair_memotopiccheck_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotopicfresh_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTOPICFRESH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotopicfresh_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTOPICFRESH_GEMMA_OUT"
python research/evaluations/rtm_repair_memotopicfresh_policy.py
python research/evaluations/rtm_repair_memotopicfresh_score.py
python research/evaluations/rtm_repair_memotopicfresh_verify.py
python research/evaluations/rtm_repair_memodriftpair_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodriftpair_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODRIFTPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodriftpair_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODRIFTPAIR_GEMMA_OUT"
python research/evaluations/rtm_repair_memodriftpair_policy.py
python research/evaluations/rtm_repair_memodriftprobe_policy.py
python research/evaluations/rtm_repair_memodriftreview_policy.py
python research/evaluations/rtm_repair_memodriftpair_score.py
python research/evaluations/rtm_repair_memodriftpair_verify.py
python research/evaluations/rtm_repair_memodriftprobe_score.py
python research/evaluations/rtm_repair_memodriftprobe_verify.py
python research/evaluations/rtm_repair_memodriftreview_score.py
python research/evaluations/rtm_repair_memodriftreview_verify.py
python research/evaluations/rtm_repair_memodrifttrust_policy.py
python research/evaluations/rtm_repair_memodrifttrust_score.py
python research/evaluations/rtm_repair_memodrifttrust_verify.py
python research/evaluations/rtm_repair_memodriftjoint_policy.py
python research/evaluations/rtm_repair_memodriftjoint_score.py
python research/evaluations/rtm_repair_memodriftjoint_verify.py
python research/evaluations/rtm_repair_memopairwrite_data.py
python research/evaluations/rtm_repair_memotimed_policy.py
python research/evaluations/rtm_repair_memotimed_score.py
python research/evaluations/rtm_repair_memotimed_verify.py
python research/evaluations/rtm_repair_memoorigin_policy.py
python research/evaluations/rtm_repair_memoorigin_score.py
python research/evaluations/rtm_repair_memoorigin_verify.py
python research/evaluations/rtm_repair_memooriginbound_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopairwrite_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPAIRWRITE_QWEN_OUT"
python research/evaluations/rtm_repair_memooriginbound_score.py
python research/evaluations/rtm_repair_memooriginbound_verify.py
python research/evaluations/rtm_repair_memooriginrepeat_policy.py
python research/evaluations/rtm_repair_memooriginrepeat_score.py
python research/evaluations/rtm_repair_memooriginrepeat_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopairwrite_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPAIRWRITE_GEMMA_OUT"
python research/evaluations/rtm_repair_memopairwrite_policy.py
python research/evaluations/rtm_repair_memooriginuse_policy.py
python research/evaluations/rtm_repair_memopairwrite_score.py
python research/evaluations/rtm_repair_memopairwrite_verify.py
python research/evaluations/rtm_repair_memooriginuse_score.py
python research/evaluations/rtm_repair_memooriginuse_verify.py
python research/evaluations/rtm_repair_memointentpair_data.py
python research/evaluations/rtm_repair_memolinkprobe_policy.py
python research/evaluations/rtm_repair_memolinkprobe_score.py
python research/evaluations/rtm_repair_memolinkprobe_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memointentpair_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOINTENTPAIR_QWEN_OUT"
python research/evaluations/rtm_repair_memolinkexpand_policy.py
python research/evaluations/rtm_repair_memolinkexpand_score.py
python research/evaluations/rtm_repair_memolinkexpand_verify.py
python research/evaluations/rtm_repair_memolinkchallenge_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memointentpair_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOINTENTPAIR_GEMMA_OUT"
python research/evaluations/rtm_repair_memointentpair_policy.py
python research/evaluations/rtm_repair_memolinkuse_policy.py
python research/evaluations/rtm_repair_memointentpair_score.py
python research/evaluations/rtm_repair_memointentpair_verify.py
python research/evaluations/rtm_repair_memolinkchallenge_score.py
python research/evaluations/rtm_repair_memolinkchallenge_verify.py
python research/evaluations/rtm_repair_memolinkuse_score.py
python research/evaluations/rtm_repair_memolinkuse_verify.py
python research/evaluations/rtm_repair_memolinkstream_policy.py
python research/evaluations/rtm_repair_memolinkstream_score.py
python research/evaluations/rtm_repair_memolinkstream_verify.py
python research/evaluations/rtm_repair_memolinkirregular_policy.py
python research/evaluations/rtm_repair_memolinkirregular_score.py
python research/evaluations/rtm_repair_memolinkirregular_verify.py
python research/evaluations/rtm_repair_memofollow_data.py
python research/evaluations/rtm_repair_memolinknoise_policy.py
python research/evaluations/rtm_repair_memolinknoise_score.py
python research/evaluations/rtm_repair_memolinknoise_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofollow_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFOLLOW_QWEN_OUT"
python research/evaluations/rtm_repair_memolinkfeedback_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofollow_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFOLLOW_GEMMA_OUT"
python research/evaluations/rtm_repair_memofollow_policy.py
python research/evaluations/rtm_repair_memofollowuse_policy.py
python research/evaluations/rtm_repair_memofollow_score.py
python research/evaluations/rtm_repair_memofollow_verify.py
python research/evaluations/rtm_repair_memolinkfeedback_score.py
python research/evaluations/rtm_repair_memolinkfeedback_verify.py
python research/evaluations/rtm_repair_memofollowuse_score.py
python research/evaluations/rtm_repair_memofollowuse_verify.py
python research/evaluations/rtm_repair_memofollowblock_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofollowblock_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOFOLLOWBLOCK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memofollowblock_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOFOLLOWBLOCK_GEMMA_OUT"
python research/evaluations/rtm_repair_memofollowblock_policy.py
python research/evaluations/rtm_repair_memofollowprobe_policy.py
python research/evaluations/rtm_repair_memofollowblock_score.py
python research/evaluations/rtm_repair_memofollowblock_verify.py
python research/evaluations/rtm_repair_memofollowprobe_score.py
python research/evaluations/rtm_repair_memofollowprobe_verify.py
python research/evaluations/rtm_repair_memodispute_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodispute_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODISPUTE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodispute_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODISPUTE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodispute_policy.py
python research/evaluations/rtm_repair_memoauditroute_policy.py
python research/evaluations/rtm_repair_memoauditscope_policy.py
python research/evaluations/rtm_repair_memoagreecheck_data.py
python research/evaluations/rtm_repair_memodispute_score.py
python research/evaluations/rtm_repair_memodispute_verify.py
python research/evaluations/rtm_repair_memoauditroute_score.py
python research/evaluations/rtm_repair_memoauditroute_verify.py
python research/evaluations/rtm_repair_memoauditscope_score.py
python research/evaluations/rtm_repair_memoauditscope_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoagreecheck_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOAGREECHECK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoagreecheck_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOAGREECHECK_GEMMA_OUT"
python research/evaluations/rtm_repair_memoagreecheck_policy.py
python research/evaluations/rtm_repair_memogapcheck_policy.py
python research/evaluations/rtm_repair_memobitloss_policy.py
python research/evaluations/rtm_repair_memoagreecheck_score.py
python research/evaluations/rtm_repair_memoagreecheck_verify.py
python research/evaluations/rtm_repair_memogapcheck_score.py
python research/evaluations/rtm_repair_memogapcheck_verify.py
python research/evaluations/rtm_repair_memobitloss_score.py
python research/evaluations/rtm_repair_memobitloss_verify.py
python research/evaluations/rtm_repair_memosplit_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosplit_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSPLIT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memosplit_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSPLIT_GEMMA_OUT"
python research/evaluations/rtm_repair_memosplit_policy.py
python research/evaluations/rtm_repair_memosplit_score.py
python research/evaluations/rtm_repair_memosplit_verify.py
python research/evaluations/rtm_repair_memobudgetask_policy.py
python research/evaluations/rtm_repair_memobudgetask_score.py
python research/evaluations/rtm_repair_memobudgetask_verify.py
python research/evaluations/rtm_repair_memotutor_policy.py
python research/evaluations/rtm_repair_memotutor_score.py
python research/evaluations/rtm_repair_memotutor_verify.py
python research/evaluations/rtm_repair_memofreshaudit_policy.py
python research/evaluations/rtm_repair_memofreshaudit_score.py
python research/evaluations/rtm_repair_memofreshaudit_verify.py
python research/evaluations/rtm_repair_memomentor_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomentor_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOMENTOR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomentor_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOMENTOR_GEMMA_OUT"
python research/evaluations/rtm_repair_memomentor_policy.py
python research/evaluations/rtm_repair_memomentor_score.py
python research/evaluations/rtm_repair_memomentor_verify.py
python research/evaluations/rtm_repair_memoruleview_policy.py
python research/evaluations/rtm_repair_memoruleview_score.py
python research/evaluations/rtm_repair_memoruleview_verify.py
python research/evaluations/rtm_repair_memoplaceone_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoplaceone_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPLACEONE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoplaceone_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPLACEONE_GEMMA_OUT"
python research/evaluations/rtm_repair_memoplaceone_policy.py
python research/evaluations/rtm_repair_memoplaceone_score.py
python research/evaluations/rtm_repair_memoplaceone_verify.py
python research/evaluations/rtm_repair_memowritescope_policy.py
python research/evaluations/rtm_repair_memowritescope_score.py
python research/evaluations/rtm_repair_memowritescope_verify.py
python research/evaluations/rtm_repair_memoselectreport_policy.py
python research/evaluations/rtm_repair_memoselectreport_score.py
python research/evaluations/rtm_repair_memoselectreport_verify.py
python research/evaluations/rtm_repair_memobranchrisk_policy.py
python research/evaluations/rtm_repair_memobranchrisk_score.py
python research/evaluations/rtm_repair_memobranchrisk_verify.py
python research/evaluations/rtm_repair_memodiscount_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodiscount_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODISCOUNT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodiscount_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODISCOUNT_GEMMA_OUT"
python research/evaluations/rtm_repair_memodiscount_policy.py
python research/evaluations/rtm_repair_memodiscount_score.py
python research/evaluations/rtm_repair_memodiscount_verify.py
python research/evaluations/rtm_repair_memostaleone_policy.py
python research/evaluations/rtm_repair_memostaleone_score.py
python research/evaluations/rtm_repair_memostaleone_verify.py
python research/evaluations/rtm_repair_memohardpass_policy.py
python research/evaluations/rtm_repair_memohardpass_score.py
python research/evaluations/rtm_repair_memohardpass_verify.py
python research/evaluations/rtm_repair_memoauditwhich_policy.py
python research/evaluations/rtm_repair_memoauditwhich_score.py
python research/evaluations/rtm_repair_memoauditwhich_verify.py
python research/evaluations/rtm_repair_memopeerfix_policy.py
python research/evaluations/rtm_repair_memopeerfix_score.py
python research/evaluations/rtm_repair_memopeerfix_verify.py
python research/evaluations/rtm_repair_memopair_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopair_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memopair_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOPAIR_GEMMA_OUT"
python research/evaluations/rtm_repair_memopair_policy.py
python research/evaluations/rtm_repair_memopair_score.py
python research/evaluations/rtm_repair_memopair_verify.py
python research/evaluations/rtm_repair_memopairroute_policy.py
python research/evaluations/rtm_repair_memopairroute_score.py
python research/evaluations/rtm_repair_memopairroute_verify.py
python research/evaluations/rtm_repair_memopairall_policy.py
python research/evaluations/rtm_repair_memopairall_score.py
python research/evaluations/rtm_repair_memopairall_verify.py
python research/evaluations/rtm_repair_memopairtop_policy.py
python research/evaluations/rtm_repair_memopairtop_score.py
python research/evaluations/rtm_repair_memopairtop_verify.py
python research/evaluations/rtm_repair_memorevoke_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memorevoke_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOREVOKE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memorevoke_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOREVOKE_GEMMA_OUT"
python research/evaluations/rtm_repair_memorevoke_policy.py
python research/evaluations/rtm_repair_memorevoke_score.py
python research/evaluations/rtm_repair_memorevoke_verify.py
python research/evaluations/rtm_repair_memobindroles_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobindroles_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOBINDROLES_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memobindroles_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOBINDROLES_GEMMA_OUT"
python research/evaluations/rtm_repair_memobindroles_policy.py
python research/evaluations/rtm_repair_memobindroles_score.py
python research/evaluations/rtm_repair_memobindroles_verify.py
python research/evaluations/rtm_repair_memobindraw_policy.py
python research/evaluations/rtm_repair_memobindraw_score.py
python research/evaluations/rtm_repair_memobindraw_verify.py
python research/evaluations/rtm_repair_memobindablate_policy.py
python research/evaluations/rtm_repair_memobindablate_score.py
python research/evaluations/rtm_repair_memobindablate_verify.py
python research/evaluations/rtm_repair_memoreadfirst_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoreadfirst_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOREADFIRST_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memoreadfirst_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOREADFIRST_GEMMA_OUT"
python research/evaluations/rtm_repair_memoreadfirst_policy.py
python research/evaluations/rtm_repair_memoreadfirst_score.py
python research/evaluations/rtm_repair_memoreadfirst_verify.py
python research/evaluations/rtm_repair_memowritepool_policy.py
python research/evaluations/rtm_repair_memowritepool_score.py
python research/evaluations/rtm_repair_memowritepool_verify.py
python research/evaluations/rtm_repair_memotimecross_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotimecross_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTIMECROSS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotimecross_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTIMECROSS_GEMMA_OUT"
python research/evaluations/rtm_repair_memotimecross_policy.py
python research/evaluations/rtm_repair_memotimecross_score.py
python research/evaluations/rtm_repair_memotimecross_verify.py
python research/evaluations/rtm_repair_memotimeact_policy.py
python research/evaluations/rtm_repair_memotimeact_score.py
python research/evaluations/rtm_repair_memotimeact_verify.py
python research/evaluations/rtm_repair_memotimeomit_policy.py
python research/evaluations/rtm_repair_memotimeomit_score.py
python research/evaluations/rtm_repair_memotimeomit_verify.py
python research/evaluations/rtm_repair_memotimehedge_policy.py
python research/evaluations/rtm_repair_memotimehedge_score.py
python research/evaluations/rtm_repair_memotimehedge_verify.py
python research/evaluations/rtm_repair_memotimemix_policy.py
python research/evaluations/rtm_repair_memotimemix_score.py
python research/evaluations/rtm_repair_memotimemix_verify.py
python research/evaluations/rtm_repair_memotwin_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwin_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWIN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwin_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWIN_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwin_policy.py
python research/evaluations/rtm_repair_memotwintext_policy.py
python research/evaluations/rtm_repair_memotwinignore_policy.py
python research/evaluations/rtm_repair_memotwinextra_policy.py
python research/evaluations/rtm_repair_memotwinaudit_policy.py
python research/evaluations/rtm_repair_memotwin_score.py
python research/evaluations/rtm_repair_memotwin_verify.py
python research/evaluations/rtm_repair_memotwintext_score.py
python research/evaluations/rtm_repair_memotwintext_verify.py
python research/evaluations/rtm_repair_memotwinignore_score.py
python research/evaluations/rtm_repair_memotwinignore_verify.py
python research/evaluations/rtm_repair_memotwinextra_score.py
python research/evaluations/rtm_repair_memotwinextra_verify.py
python research/evaluations/rtm_repair_memotwinaudit_score.py
python research/evaluations/rtm_repair_memotwinaudit_verify.py
python research/evaluations/rtm_repair_memostill_data.py
python research/evaluations/rtm_repair_memostillprobe_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memostill_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSTILL_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memostill_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSTILL_GEMMA_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memostillprobe_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOSTILLPROBE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memostillprobe_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOSTILLPROBE_GEMMA_OUT"
python research/evaluations/rtm_repair_memostill_policy.py
python research/evaluations/rtm_repair_memostilltrust_policy.py
python research/evaluations/rtm_repair_memostillbudget_policy.py
python research/evaluations/rtm_repair_memostillprobe_policy.py
python research/evaluations/rtm_repair_memostillscale_policy.py
python research/evaluations/rtm_repair_memostillbound_policy.py
python research/evaluations/rtm_repair_memostillhint_policy.py
python research/evaluations/rtm_repair_memostill_score.py
python research/evaluations/rtm_repair_memostill_verify.py
python research/evaluations/rtm_repair_memostilltrust_score.py
python research/evaluations/rtm_repair_memostilltrust_verify.py
python research/evaluations/rtm_repair_memostillbudget_score.py
python research/evaluations/rtm_repair_memostillbudget_verify.py
python research/evaluations/rtm_repair_memostillprobe_score.py
python research/evaluations/rtm_repair_memostillprobe_verify.py
python research/evaluations/rtm_repair_memostillscale_score.py
python research/evaluations/rtm_repair_memostillscale_verify.py
python research/evaluations/rtm_repair_memostillbound_score.py
python research/evaluations/rtm_repair_memostillbound_verify.py
python research/evaluations/rtm_repair_memostillhint_score.py
python research/evaluations/rtm_repair_memostillhint_verify.py
python research/evaluations/rtm_repair_memomatrix_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomatrix_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOMATRIX_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memomatrix_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOMATRIX_GEMMA_OUT"
python research/evaluations/rtm_repair_memomatrix_policy.py
python research/evaluations/rtm_repair_memomatrix_score.py
python research/evaluations/rtm_repair_memomatrix_verify.py
python research/evaluations/rtm_repair_memodaypair_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypair_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYPAIR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypair_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYPAIR_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaypair_policy.py
python research/evaluations/rtm_repair_memodaypair_score.py
python research/evaluations/rtm_repair_memodaypair_verify.py
python research/evaluations/rtm_repair_memodaycost_policy.py
python research/evaluations/rtm_repair_memodaycost_score.py
python research/evaluations/rtm_repair_memodaycost_verify.py
python research/evaluations/rtm_repair_memodayhold_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayhold_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYHOLD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayhold_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYHOLD_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayhold_policy.py
python research/evaluations/rtm_repair_memodayhold_score.py
python research/evaluations/rtm_repair_memodayhold_verify.py
python research/evaluations/rtm_repair_memotwoacct_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoacct_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOACCT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoacct_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOACCT_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwoacct_policy.py
python research/evaluations/rtm_repair_memotwoacct_score.py
python research/evaluations/rtm_repair_memotwoacct_verify.py
python research/evaluations/rtm_repair_memotwofetch_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwofetch_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOFETCH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwofetch_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOFETCH_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwofetch_policy.py
python research/evaluations/rtm_repair_memotwofetch_score.py
python research/evaluations/rtm_repair_memotwofetch_verify.py
python research/evaluations/rtm_repair_memotwoswap_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoswap_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOSWAP_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoswap_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOSWAP_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwoswap_policy.py
python research/evaluations/rtm_repair_memotwoswap_score.py
python research/evaluations/rtm_repair_memotwoswap_verify.py
python research/evaluations/rtm_repair_memotwoquote_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoquote_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOQUOTE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoquote_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOQUOTE_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwoquote_policy.py
python research/evaluations/rtm_repair_memotwoquote_score.py
python research/evaluations/rtm_repair_memotwoquote_verify.py
python research/evaluations/rtm_repair_memotwoend_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoend_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOEND_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwoend_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOEND_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwoend_policy.py
python research/evaluations/rtm_repair_memotwoend_score.py
python research/evaluations/rtm_repair_memotwoend_verify.py
python research/evaluations/rtm_repair_memotwocross_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwocross_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMOTWOCROSS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memotwocross_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMOTWOCROSS_GEMMA_OUT"
python research/evaluations/rtm_repair_memotwocross_policy.py
python research/evaluations/rtm_repair_memotwocross_score.py
python research/evaluations/rtm_repair_memotwocross_verify.py
python research/evaluations/rtm_repair_memodaytree_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytree_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYTREE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytree_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYTREE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaytree_policy.py
python research/evaluations/rtm_repair_memodaytree_score.py
python research/evaluations/rtm_repair_memodaytree_verify.py
python research/evaluations/rtm_repair_memodayrisk_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrisk_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYRISK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrisk_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYRISK_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayrisk_policy.py
python research/evaluations/rtm_repair_memodayrisk_score.py
python research/evaluations/rtm_repair_memodayrisk_verify.py
python research/evaluations/rtm_repair_memodayflow_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayflow_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYFLOW_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayflow_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYFLOW_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayflow_policy.py
python research/evaluations/rtm_repair_memodayflow_score.py
python research/evaluations/rtm_repair_memodayflow_verify.py
python research/evaluations/rtm_repair_memodayblind_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayblind_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBLIND_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayblind_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBLIND_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayblind_policy.py
python research/evaluations/rtm_repair_memodayblind_score.py
python research/evaluations/rtm_repair_memodayblind_verify.py
python research/evaluations/rtm_repair_memodayalarm_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayalarm_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYALARM_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayalarm_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYALARM_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayalarm_policy.py
python research/evaluations/rtm_repair_memodayalarm_score.py
python research/evaluations/rtm_repair_memodayalarm_verify.py
python research/evaluations/rtm_repair_memodaytune_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytune_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYTUNE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytune_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYTUNE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaytune_policy.py
python research/evaluations/rtm_repair_memodaytune_score.py
python research/evaluations/rtm_repair_memodaytune_verify.py
python research/evaluations/rtm_repair_memodaycap_data.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycap_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYCAP_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycap_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYCAP_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaycap_policy.py
python research/evaluations/rtm_repair_memodaycap_score.py
python research/evaluations/rtm_repair_memodaycap_verify.py
python research/evaluations/rtm_repair_memodaythird_data.py
python research/evaluations/rtm_repair_memodaythird_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaythird_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYTHIRD_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaythird_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYTHIRD_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaythird_policy.py
python research/evaluations/rtm_repair_memodaythird_score.py
python research/evaluations/rtm_repair_memodaythird_verify.py
python research/evaluations/rtm_repair_memodayrepeat_data.py
python research/evaluations/rtm_repair_memodayrepeat_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrepeat_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYREPEAT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrepeat_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYREPEAT_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayrepeat_policy.py
python research/evaluations/rtm_repair_memodayrepeat_score.py
python research/evaluations/rtm_repair_memodayrepeat_verify.py
python research/evaluations/rtm_repair_memodayveto_data.py
python research/evaluations/rtm_repair_memodayveto_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayveto_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYVETO_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayveto_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYVETO_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayveto_policy.py
python research/evaluations/rtm_repair_memodayveto_score.py
python research/evaluations/rtm_repair_memodayveto_verify.py
python research/evaluations/rtm_repair_memodayecho_data.py
python research/evaluations/rtm_repair_memodayecho_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayecho_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYECHO_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayecho_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYECHO_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayecho_policy.py
python research/evaluations/rtm_repair_memodayecho_score.py
python research/evaluations/rtm_repair_memodayecho_verify.py
python research/evaluations/rtm_repair_memodaymix_data.py
python research/evaluations/rtm_repair_memodaymix_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaymix_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYMIX_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaymix_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYMIX_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaymix_policy.py
python research/evaluations/rtm_repair_memodaymix_score.py
python research/evaluations/rtm_repair_memodaymix_verify.py
python research/evaluations/rtm_repair_memodayroute_data.py
python research/evaluations/rtm_repair_memodayroute_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayroute_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYROUTE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayroute_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYROUTE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayroute_policy.py
python research/evaluations/rtm_repair_memodayroute_score.py
python research/evaluations/rtm_repair_memodayroute_verify.py
python research/evaluations/rtm_repair_memodaycontext_data.py
python research/evaluations/rtm_repair_memodaycontext_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycontext_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYCONTEXT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycontext_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYCONTEXT_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaycontext_policy.py
python research/evaluations/rtm_repair_memodaycontext_score.py
python research/evaluations/rtm_repair_memodaycontext_verify.py
python research/evaluations/rtm_repair_memodayanchor_data.py
python research/evaluations/rtm_repair_memodayanchor_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayanchor_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYANCHOR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayanchor_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYANCHOR_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayanchor_policy.py
python research/evaluations/rtm_repair_memodayanchor_score.py
python research/evaluations/rtm_repair_memodayanchor_verify.py
python research/evaluations/rtm_repair_memodaydual_data.py
python research/evaluations/rtm_repair_memodaydual_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaydual_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYDUAL_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaydual_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYDUAL_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaydual_policy.py
python research/evaluations/rtm_repair_memodaydual_score.py
python research/evaluations/rtm_repair_memodaydual_verify.py
python research/evaluations/rtm_repair_memodaykeys_data.py
python research/evaluations/rtm_repair_memodaykeys_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaykeys_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYKEYS_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaykeys_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYKEYS_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaykeys_policy.py
python research/evaluations/rtm_repair_memodaykeys_score.py
python research/evaluations/rtm_repair_memodaykeys_verify.py
python research/evaluations/rtm_repair_memodayprofile_data.py
python research/evaluations/rtm_repair_memodayprofile_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayprofile_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYPROFILE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayprofile_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYPROFILE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayprofile_policy.py
python research/evaluations/rtm_repair_memodayprofile_score.py
python research/evaluations/rtm_repair_memodayprofile_verify.py
python research/evaluations/rtm_repair_memodayreuse_data.py
python research/evaluations/rtm_repair_memodayreuse_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayreuse_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYREUSE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayreuse_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYREUSE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayreuse_policy.py
python research/evaluations/rtm_repair_memodayreuse_score.py
python research/evaluations/rtm_repair_memodayreuse_verify.py
python research/evaluations/rtm_repair_memodayceiling_policy.py
python research/evaluations/rtm_repair_memodayceiling_score.py
python research/evaluations/rtm_repair_memodayceiling_verify.py
python research/evaluations/rtm_repair_memodayscope_data.py
python research/evaluations/rtm_repair_memodayscope_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayscope_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYSCOPE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayscope_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYSCOPE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayscope_policy.py
python research/evaluations/rtm_repair_memodayscope_score.py
python research/evaluations/rtm_repair_memodayscope_verify.py
python research/evaluations/rtm_repair_memodayrank_data.py
python research/evaluations/rtm_repair_memodayrank_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrank_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYRANK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayrank_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYRANK_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayrank_policy.py
python research/evaluations/rtm_repair_memodayrank_score.py
python research/evaluations/rtm_repair_memodayrank_verify.py
python research/evaluations/rtm_repair_memodaylatency_data.py
python research/evaluations/rtm_repair_memodaylatency_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaylatency_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYLATENCY_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaylatency_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYLATENCY_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaylatency_policy.py
python research/evaluations/rtm_repair_memodaylatency_score.py
python research/evaluations/rtm_repair_memodaylatency_verify.py
python research/evaluations/rtm_repair_memodayselect_data.py
python research/evaluations/rtm_repair_memodayselect_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayselect_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYSELECT_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayselect_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYSELECT_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayselect_policy.py
python research/evaluations/rtm_repair_memodayselect_score.py
python research/evaluations/rtm_repair_memodayselect_verify.py
python research/evaluations/rtm_repair_memodaylimit_score.py
python research/evaluations/rtm_repair_memodaylimit_verify.py
python research/evaluations/rtm_repair_memodaypack_data.py
python research/evaluations/rtm_repair_memodaypack_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypack_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYPACK_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypack_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYPACK_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaypack_policy.py
python research/evaluations/rtm_repair_memodaypack_score.py
python research/evaluations/rtm_repair_memodaypack_verify.py
python research/evaluations/rtm_repair_memodaygain_data.py
python research/evaluations/rtm_repair_memodaygain_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaygain_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYGAIN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaygain_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYGAIN_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaygain_policy.py
python research/evaluations/rtm_repair_memodaygain_score.py
python research/evaluations/rtm_repair_memodaygain_verify.py
python research/evaluations/rtm_repair_memodayjoule_data.py
python research/evaluations/rtm_repair_memodayjoule_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayjoule_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYJOULE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayjoule_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYJOULE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayjoule_policy.py
python research/evaluations/rtm_repair_memodayjoule_score.py
python research/evaluations/rtm_repair_memodayjoule_verify.py
python research/evaluations/rtm_repair_memodaystop_data.py
python research/evaluations/rtm_repair_memodaystop_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaystop_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYSTOP_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaystop_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYSTOP_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaystop_policy.py
python research/evaluations/rtm_repair_memodaystop_score.py
python research/evaluations/rtm_repair_memodaystop_verify.py
python research/evaluations/rtm_repair_memodaycurve_score.py
python research/evaluations/rtm_repair_memodaycurve_verify.py
python research/evaluations/rtm_repair_memodayteach_data.py
python research/evaluations/rtm_repair_memodayteach_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayteach_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYTEACH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayteach_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYTEACH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayteach_policy.py
python research/evaluations/rtm_repair_memodayteach_score.py
python research/evaluations/rtm_repair_memodayteach_verify.py
python research/evaluations/rtm_repair_memodayrefer_policy.py
python research/evaluations/rtm_repair_memodayrefer_score.py
python research/evaluations/rtm_repair_memodayrefer_verify.py
python research/evaluations/rtm_repair_memodaymirror_data.py
python research/evaluations/rtm_repair_memodaymirror_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaymirror_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYMIRROR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaymirror_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYMIRROR_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaymirror_score.py
python research/evaluations/rtm_repair_memodaymirror_verify.py
python research/evaluations/rtm_repair_memodaylru_score.py
python research/evaluations/rtm_repair_memodaylru_verify.py
python research/evaluations/rtm_repair_memodayboth_data.py
python research/evaluations/rtm_repair_memodayboth_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayboth_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayboth_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayboth_policy.py
python research/evaluations/rtm_repair_memodayprobe_policy.py
python research/evaluations/rtm_repair_memodayboth_score.py
python research/evaluations/rtm_repair_memodayboth_verify.py
python research/evaluations/rtm_repair_memodayprobe_score.py
python research/evaluations/rtm_repair_memodayprobe_verify.py
python research/evaluations/rtm_repair_memodaynoise_policy.py
python research/evaluations/rtm_repair_memodaynoise_score.py
python research/evaluations/rtm_repair_memodaynoise_verify.py
# CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/evaluations/rtm_repair_memodaycpu_run.py research/results "$NEW_OUTPUT"
python research/evaluations/rtm_repair_memodaycpu_score.py
python research/evaluations/rtm_repair_memodaycpu_verify.py
python research/evaluations/rtm_repair_memodaystatus_data.py
python research/evaluations/rtm_repair_memodaystatus_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaystatus_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaystatus_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaystatus_policy.py
python research/evaluations/rtm_repair_memodaystatus_score.py
python research/evaluations/rtm_repair_memodaystatus_verify.py
python research/evaluations/rtm_repair_memodayhazard_policy.py
python research/evaluations/rtm_repair_memodayhazard_score.py
python research/evaluations/rtm_repair_memodayhazard_verify.py
python research/evaluations/rtm_repair_memodayepisode_data.py
python research/evaluations/rtm_repair_memodayepisode_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayepisode_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayepisode_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayepisode_policy.py
python research/evaluations/rtm_repair_memodayepisode_score.py
python research/evaluations/rtm_repair_memodayepisode_verify.py
python research/evaluations/rtm_repair_memodayprior_policy.py
python research/evaluations/rtm_repair_memodayprior_score.py
python research/evaluations/rtm_repair_memodayprior_verify.py
python research/evaluations/rtm_repair_memodaylag_policy.py
python research/evaluations/rtm_repair_memodaylag_observe.py
python research/evaluations/rtm_repair_memodaylag_score.py
python research/evaluations/rtm_repair_memodaysubject_data.py
python research/evaluations/rtm_repair_memodaysubject_extra.py
python research/evaluations/rtm_repair_memodaylag_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaysubject_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaysubject_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaysubject_policy.py
python research/evaluations/rtm_repair_memodaysubject_score.py
python research/evaluations/rtm_repair_memodaysubject_verify.py
python research/evaluations/rtm_repair_memodayfresh_data.py
python research/evaluations/rtm_repair_memodayfresh_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfresh_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfresh_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayfresh_policy.py
python research/evaluations/rtm_repair_memodayfresh_score.py
python research/evaluations/rtm_repair_memodayfresh_verify.py
python research/evaluations/rtm_repair_memodaycycle_data.py
python research/evaluations/rtm_repair_memodaycycle_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycycle_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaycycle_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaycycle_policy.py
python research/evaluations/rtm_repair_memodaycycle_score.py
python research/evaluations/rtm_repair_memodaycycle_verify.py
python research/evaluations/rtm_repair_memodayfocus_data.py
python research/evaluations/rtm_repair_memodayfocus_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfocus_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfocus_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayfocus_policy.py
python research/evaluations/rtm_repair_memodayfocus_score.py
python research/evaluations/rtm_repair_memodayfocus_verify.py
python research/evaluations/rtm_repair_memodaytwin_policy.py
python research/evaluations/rtm_repair_memodaytwin_observe.py
python research/evaluations/rtm_repair_memodaytwin_score.py
python research/evaluations/rtm_repair_memodaytwin_verify.py
python research/evaluations/rtm_repair_memodaycoflip_policy.py
python research/evaluations/rtm_repair_memodaycoflip_observe.py
python research/evaluations/rtm_repair_memodaycoflip_score.py
python research/evaluations/rtm_repair_memodaycoflip_verify.py
python research/evaluations/rtm_repair_memodayattribution_policy.py
python research/evaluations/rtm_repair_memodayattribution_verify.py
python research/evaluations/rtm_repair_memodaydefer_data.py
python research/evaluations/rtm_repair_memodaydefer_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaydefer_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaydefer_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaydefer_policy.py
python research/evaluations/rtm_repair_memodaydefer_score.py
python research/evaluations/rtm_repair_memodaydefer_verify.py
python research/evaluations/rtm_repair_memodaybytes_data.py
python research/evaluations/rtm_repair_memodaybytes_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybytes_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybytes_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaybytes_policy.py
python research/evaluations/rtm_repair_memodaybytes_score.py
python research/evaluations/rtm_repair_memodaybytes_verify.py
python research/evaluations/rtm_repair_memodaywork_tokens.py
python research/evaluations/rtm_repair_memodaywork_score.py
python research/evaluations/rtm_repair_memodaywork_verify.py
python research/evaluations/rtm_repair_memodayorder_data.py
python research/evaluations/rtm_repair_memodayorder_extra.py
python research/evaluations/rtm_repair_memodaybranch_data.py
python research/evaluations/rtm_repair_memodaybranch_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayorder_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayorder_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayorder_policy.py
python research/evaluations/rtm_repair_memodayorder_score.py
python research/evaluations/rtm_repair_memodayorder_verify.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybranch_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybranch_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaybranch_policy.py
python research/evaluations/rtm_repair_memodaybranch_score.py
python research/evaluations/rtm_repair_memodaybranch_verify.py
python research/evaluations/rtm_repair_memodaydifference_policy.py
python research/evaluations/rtm_repair_memodaydifference_score.py
python research/evaluations/rtm_repair_memodaydifference_verify.py
python research/evaluations/rtm_repair_memodaytransfer_data.py
python research/evaluations/rtm_repair_memodaytransfer_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytransfer_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBOTH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaytransfer_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBOTH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaytransfer_policy.py
python research/evaluations/rtm_repair_memodaytransfer_score.py
python research/evaluations/rtm_repair_memodaytransfer_verify.py
python research/evaluations/rtm_repair_memodayriskorder_policy.py
python research/evaluations/rtm_repair_memodayriskorder_score.py
python research/evaluations/rtm_repair_memodayriskorder_verify.py
python research/evaluations/rtm_repair_memodayserve_data.py
python research/evaluations/rtm_repair_memodayserve_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayserve_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYSERVE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayserve_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYSERVE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayserve_policy.py
python research/evaluations/rtm_repair_memodayserve_score.py
python research/evaluations/rtm_repair_memodayserve_verify.py
python research/evaluations/rtm_repair_memodayadaptive_data.py
python research/evaluations/rtm_repair_memodayadaptive_policy.py
python research/evaluations/rtm_repair_memodayadaptive_observe.py
python research/evaluations/rtm_repair_memodayadaptive_score.py
python research/evaluations/rtm_repair_memodayadaptive_verify.py
python research/evaluations/rtm_repair_memodayarrival_policy.py
python research/evaluations/rtm_repair_memodayarrival_score.py
python research/evaluations/rtm_repair_memodayarrival_verify.py
python research/evaluations/rtm_repair_memodayonestate_data.py
python research/evaluations/rtm_repair_memodayonestate_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayonestate_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYONESTATE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayonestate_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYONESTATE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayonestate_policy.py
python research/evaluations/rtm_repair_memodayonestate_score.py
python research/evaluations/rtm_repair_memodayonestate_verify.py
python research/evaluations/rtm_repair_memodaymonitor_data.py
python research/evaluations/rtm_repair_memodaymonitor_policy.py
python research/evaluations/rtm_repair_memodaymonitor_observe.py
python research/evaluations/rtm_repair_memodaymonitor_score.py
python research/evaluations/rtm_repair_memodaymonitor_verify.py
python research/evaluations/rtm_repair_memodayspare_data.py
python research/evaluations/rtm_repair_memodayspare_policy.py
python research/evaluations/rtm_repair_memodayspare_observe.py
python research/evaluations/rtm_repair_memodayspare_score.py
python research/evaluations/rtm_repair_memodayspare_verify.py
python research/evaluations/rtm_repair_memodayneutral_policy.py
python research/evaluations/rtm_repair_memodayneutral_score.py
python research/evaluations/rtm_repair_memodayneutral_verify.py
python research/evaluations/rtm_repair_memodaypending_data.py
python research/evaluations/rtm_repair_memodaypending_policy.py
python research/evaluations/rtm_repair_memodaypending_observe.py
python research/evaluations/rtm_repair_memodaypending_score.py
python research/evaluations/rtm_repair_memodaypending_verify.py
python research/evaluations/rtm_repair_memodayfactor_data.py
python research/evaluations/rtm_repair_memodayfactor_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfactor_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYFACTOR_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayfactor_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYFACTOR_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayfactor_policy.py
python research/evaluations/rtm_repair_memodayfactor_score.py
python research/evaluations/rtm_repair_memodayfactor_verify.py
python research/evaluations/rtm_repair_memodayoffset_policy.py
python research/evaluations/rtm_repair_memodayoffset_score.py
python research/evaluations/rtm_repair_memodayoffset_verify.py
python research/evaluations/rtm_repair_memodaypush_data.py
python research/evaluations/rtm_repair_memodaypush_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypush_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYPUSH_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaypush_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYPUSH_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaypush_policy.py
python research/evaluations/rtm_repair_memodaypush_score.py
python research/evaluations/rtm_repair_memodaypush_verify.py
python research/evaluations/rtm_repair_memodayoverhead_policy.py
python research/evaluations/rtm_repair_memodayoverhead_score.py
python research/evaluations/rtm_repair_memodayoverhead_verify.py
python research/evaluations/rtm_repair_memodaybudgetpair_policy.py
python research/evaluations/rtm_repair_memodaybudgetpair_score.py
python research/evaluations/rtm_repair_memodaybudgetpair_verify.py
python research/evaluations/rtm_repair_memodayplatform_data.py
python research/evaluations/rtm_repair_memodayplatform_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayplatform_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYPLATFORM_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodayplatform_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYPLATFORM_GEMMA_OUT"
python research/evaluations/rtm_repair_memodayplatform_policy.py
python research/evaluations/rtm_repair_memodayplatform_score.py
python research/evaluations/rtm_repair_memodayplatform_verify.py
python research/evaluations/rtm_repair_memodayopposite_data.py
python research/evaluations/rtm_repair_memodayopposite_policy.py
python research/evaluations/rtm_repair_memodayopposite_observe.py
python research/evaluations/rtm_repair_memodayopposite_score.py
python research/evaluations/rtm_repair_memodayopposite_verify.py
python research/evaluations/rtm_repair_memodaystopflip_data.py
python research/evaluations/rtm_repair_memodaystopflip_policy.py
python research/evaluations/rtm_repair_memodaystopflip_observe.py
python research/evaluations/rtm_repair_memodaystopflip_score.py
python research/evaluations/rtm_repair_memodaystopflip_verify.py
python research/evaluations/rtm_repair_memodaycadence_data.py
python research/evaluations/rtm_repair_memodaycadence_policy.py
python research/evaluations/rtm_repair_memodaycadence_observe.py
python research/evaluations/rtm_repair_memodaycadence_score.py
python research/evaluations/rtm_repair_memodaycadence_verify.py
python research/evaluations/rtm_repair_memodayrepeatflip_data.py
python research/evaluations/rtm_repair_memodayrepeatflip_policy.py
python research/evaluations/rtm_repair_memodayrepeatflip_observe.py
python research/evaluations/rtm_repair_memodayrepeatflip_score.py
python research/evaluations/rtm_repair_memodayrepeatflip_verify.py
python research/evaluations/rtm_repair_memodaynotice_data.py
python research/evaluations/rtm_repair_memodaynotice_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaynotice_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYNOTICE_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaynotice_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYNOTICE_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaynotice_policy.py
python research/evaluations/rtm_repair_memodaynotice_score.py
python research/evaluations/rtm_repair_memodaynotice_verify.py
python research/evaluations/rtm_repair_memodaylifetime_data.py
python research/evaluations/rtm_repair_memodaylifetime_extra.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaylifetime_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYLIFETIME_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaylifetime_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYLIFETIME_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaylifetime_policy.py
python research/evaluations/rtm_repair_memodaylifetime_score.py
python research/evaluations/rtm_repair_memodaylifetime_verify.py
python research/evaluations/rtm_repair_memodayquota_policy.py
python research/evaluations/rtm_repair_memodayquota_score.py
python research/evaluations/rtm_repair_memodayquota_verify.py
python research/evaluations/rtm_repair_memodaycentered_policy.py
python research/evaluations/rtm_repair_memodaycentered_score.py
python research/evaluations/rtm_repair_memodaycentered_verify.py
python research/evaluations/rtm_repair_memodaybulletin_data.py
python research/evaluations/rtm_repair_memodaybulletin_extra.py
python research/evaluations/rtm_repair_memodayridgegate_fit.py
python research/evaluations/rtm_repair_memodayproofread_policy.py
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybulletin_run.py qwen "$QWEN_DIR" research/results "$NEW_MEMODAYBULLETIN_QWEN_OUT"
# HF_DEACTIVATE_ASYNC_LOAD=1 python research/evaluations/rtm_repair_memodaybulletin_run.py gemma "$GEMMA_DIR" research/results "$NEW_MEMODAYBULLETIN_GEMMA_OUT"
python research/evaluations/rtm_repair_memodaybulletin_policy.py
python research/evaluations/rtm_repair_memodayridgegate_policy.py
python research/evaluations/rtm_repair_memodayblankreport_data.py
python research/evaluations/rtm_repair_memodayblankreport_extra.py
check_result retained_score 1641-retained
python research/evaluations/rtm_carry_crossed.py
check_result crossed_score 1643-crossed
python research/evaluations/rtm_carry_reversals.py
check_result reversals_score 1645-reversals 416fc9280c3426d11fd5650c0a3e3b1fc2f139ad1a27db9681bcfb84cdbb4909
python research/evaluations/rtm_carry_diagnostic.py
check_result diagnostic_score 1647-diagnostic 05c4518d19efaa9ca636ebf145aca456521da5148819e0f6aff774d0e76c68b1
```
