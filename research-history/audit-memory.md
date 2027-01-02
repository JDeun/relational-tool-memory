# 잘못된 확인 답을 기억했다가 바로잡을 수 있을까?

**확인한 답을 고쳐 주면 예측은 복원됐다. 잘못된 답을 믿기 전에 스스로 걸러내는 능력은 부족했다.** 통제된 도구 시험에서 경험과 관계를 함께 쓴 후보가 같은 정보를 받은 직접 계산보다 일관되게 나아지지는 않았다.

## 독립 시험과 개발 평가의 구분

- [R1085–1092 독립 시험](experience-trust-followup.md#r10851092-세-백본의-독립-시험-결과)에서는 예측과 채점 절차를 공개한 뒤 서명된 도구 요청 16,384건을 실행했다. 256개 이력마다 요청이 64개씩 이어진다. 같은 요청을 세 모델에서 재사용했다.
- 통상과 변화 시점 변경 조건에 각각 128개 이력이 있다. 시기마다 과거 경험의 출처가 맞는 64개 이력 4,096건을 비교했다. 이 중 절반은 처음 보는 관계다. 출처가 다른 64개 이력은 기억을 제외하는지 확인하는 대조다.
- [R1530 이후](experience-trust-followup.md#r1530-이득이-집중된-이력과-검사-오류)는 해당 결과를 본 뒤 설계한 분석과 개발 평가다. 학습에 쓰는 정답은 별도 R1083의 192개 이력에서 가져왔다. 후속 후보의 수가 늘어도 이 시험의 독립 표본 수는 그대로다.
- 이득은 대조의 평균 제곱 확률 오차(Brier)에서 후보의 오차를 뺀 값이다. 주 비교는 두 시기 각각 모든 지정 대조보다 0.0005 이상, 이력 단위 재표집 95% 구간 하한 양수, 네 계열 및 지정 구간 무퇴행을 요구한다. 표의 최선 직접 대조는 결과를 본 뒤 정한 비교용이다.

## 실험별 판단

| 질문 | 확인한 내용 | 근거 |
|---|---|---|
| 같은 모델에 기억을 더하면 도움이 됐나? | 독립 시험의 통상 조건에서 세 모델 모두 개선됐지만 기준 미달이었다. 변화 시점을 바꾸자 이득이 사라졌다. | [R1085](../research/results/rtm-autoresearch-1085-trial.json) |
| 세 모델이 서로 다른 이력에서 좋아졌나? | 통상 조건의 OLMo와 Qwen에서 가장 크게 좋아진 세 이력이 같았다. Gemma도 이 중 두 이력이 겹쳤다. | [R1532](../research/results/rtm-autoresearch-1532-interaction.json) |
| 올바른 순간에만 쓰기를 켜면 될까? | 같은 확인을 받은 두 출력에서 매번 정답에 가까운 쪽을 골라도 통상 최대 0.0001333, 변경 최대 0.00000253이었다. | [R1531](../research/results/rtm-autoresearch-1531-ceiling.json) |
| 과거 답의 오류와 현재 검사 장치 고장을 따로 조정하면? | 보정 폭은 늘었고 장치 고장 중에는 이득이 있었다. 안정과 고장 복귀 구간에서 손해가 났다. | [R1534](../research/results/rtm-autoresearch-1534-joint.json) |
| 최근 고장 가능성에 비해 현재 확률이 낮으면 약화할까? | 최근 최댓값을 기억한 방식이 현재 확률만 쓴 경우에 여섯 비교 중 다섯 번 뒤졌다. | [R1536](../research/results/rtm-autoresearch-1536-recovery.json) |
| 같은 관측에서 추가 답의 유무에 따른 판단 차이를 학습하면? | 변경 시기의 Qwen 2B만 최선 직접 대조보다 평균 오차가 낮았다. 차이의 95% 구간은 0을 포함했다. | [R1538](../research/results/rtm-autoresearch-1538-contrast.json) |
| 실제 모델 안에 두 기억을 따로 쓰도록 학습하면? | Qwen3.5-0.8B의 두 쓰기 행렬을 함께 학습했다. 쓰기 제거 대비 이득은 통상 −0.000030, 변경 −0.000011이었다. | [R1540](../research/results/rtm-autoresearch-1540-write.json) |
| 틀린 답을 정정하면 복구되나? | 이력별 확인 시점 128곳에서 잘못된 값, 철회, 원본 복구를 실행했다. 각 상태에서 전체 모델과 기대 예측의 최대 오차는 0이었다. | [R1541](../research/results/rtm-autoresearch-1541-rewrite.json.gz) |
| 정정 전까지는 안전한가? | 영역별 최대 한 곳을 반전해 가장 불리하게 배정하면 두 시기 모두 추가 확인 생략보다 오차가 컸다. | [R1542](../research/results/rtm-autoresearch-1542-rewrite.json) |
| 두 위치를 맞바꾸면? | 두 쓰기의 기울기 격차는 48.7배에서 2.5배로 줄었지만 두 시기 모두 쓰기를 껐을 때보다 평균 오차가 컸다. | [R1544](../research/results/rtm-autoresearch-1544-placement.json) |
| 잘못 전달된 답을 스스로 감지하나? | 128개 이력의 확인 답을 한 번씩 뒤집었을 때 직접 계산은 112개, Qwen 내부 RTM은 113개를 한 번 이상 의심했다. 정상 전달에서 두 방식 모두 2개를 의심했다. | [R1546](../research/results/rtm-autoresearch-1546-channel.json) · [R1548](../research/results/rtm-autoresearch-1548-trust.json) |
| 신뢰도를 조정하면 최종 예측도 좋아지나? | Qwen 내부 쓰기를 제거했을 때와 비교하면 균등 반전에서 이득의 95% 구간이 두 시기 모두 0을 포함했다. | [R1548 상세](experience-trust-followup.md#r1548-신뢰도에-쓴-두-기억의-개발-결과) |
| 신뢰와 무시만 잘 고르면 충분한가? | 고정된 두 예측을 정답에 맞춰 매번 섞어도 변경 시기 정상 전달 이득은 최대 0.000283이었다. 이 범위에서 채택 기준에 못 미친다. | [R1549](../research/results/rtm-autoresearch-1549-ceiling.json) · [R1550](../research/results/rtm-autoresearch-1550-noninverting.json) |
| 다른 관측에 어긋날 때만 반대 방향으로 고치면? | 변경 시기의 정상 전달 이득은 최대 0.000292였다. 이 한계는 두 답에 따른 도구 예측을 고정한 경우에 적용된다. | [R1551](../research/results/rtm-autoresearch-1551-inversion.json) |
| 답을 믿는 정도를 그대로 두고 도구 예측을 따로 학습하면? | 변화 시점 변경 조건에서 정상 전달 평균 오차가 31개 중 가장 낮았지만 내부 쓰기 제거와의 차이가 불확실했다. 통상에서는 복귀 뒤 오차가 커졌다. | [R1553](../research/results/rtm-autoresearch-1553-conditional.json) |
| 정상 복귀를 뒷받침하는 단서가 있었나? | 통상 조건 복귀 후 확인을 받은 696곳 중 546곳에서 필터가 복귀 가능성을 절반 이상, 변화 지속 가능성을 10% 미만으로 봤다. 이전 내부 보정은 이 위치에서도 평균 오차를 키웠다. | [R1555](../research/results/rtm-autoresearch-1555-states.json) |
| 두 원인 사이의 판단만 바꾸면? | Qwen 내부 보정을 실제 변경과 검사 고장의 상대 확률에만 적용하자 통상 복귀 후 손해가 사라졌다. 두 시기 모두 조건부 직접 학습보다 오차가 컸다. | [R1557](../research/results/rtm-autoresearch-1557-cause.json) |
| 이 구조의 학습을 더 개선할 수 있나? | 두 원인의 상대 가능성을 최대 두 배만 바꾸면 정답을 미리 알아도 두 시기 모두 탈락한다. 네 배 이상에서는 이 계산만으로 배제할 수 없다. | [R1558](../research/results/rtm-autoresearch-1558-cause-ceiling.json) |
| 실제 원인을 알려 주면? | 추가 확인 뒤 실제 변화 중에만 올바른 원인을 더 믿도록 해도 변경 조건에서 한계가 있었다. 강도 제한을 없애고 정답을 보고 선택한 정상 전달 이득도 최대 0.000066이었다. | [R1559](../research/results/rtm-autoresearch-1559-privileged.json) |
| 첫 검사부터 판단해도 충분할까? | 변경 조건에서 실제 변화가 진행된 288곳 중 133곳은 첫 검사 전이었다. 같은 관측에서 처음부터 판단하면 이득의 상한이 커졌다. | [R1560](../research/results/rtm-autoresearch-1560-opportunity.json) |
| 실제로 확인 전부터 내부 기억을 쓰면? | 같은 가중치에서 확인 전만 끈 대조 대비 평균 이득이 통상 +0.00000570, 변경 −0.00001224였다. 양쪽 모두 95% 구간에 0이 포함됐다. | [R1562](../research/results/rtm-autoresearch-1562-prefix.json) |
| 실제 변화가 진행될 때 원인과 도구 예측이 함께 개선되나? | 두 Qwen 후보와 두 시기의 네 비교에서 내부 쓰기를 끈 대조 대비 두 오차가 평균상 줄었다. 각각의 95% 구간은 모두 0을 포함했고, 조건부 직접 계산보다 도구 예측 오차가 컸다. | [R1564](../research/results/rtm-autoresearch-1564-diagnosis.json) |
| 원인 추정이 개선돼도 도구 오차가 커지는 이유는? | 두 원인에 따른 도구 예측이 비슷한 위치에서는 원인을 더 잘 맞혀도 얻는 이득이 작다. 원인을 알 때의 기준 예측과 실제 결과 사이의 차이도 이득을 상쇄했다. | [R1565](../research/results/rtm-autoresearch-1565-residual.json) |
| 학습 중에만 실제 원인을 알려 주면? | R1561 대비 실제 변화 중 원인 오차는 두 시기 모두 평균상 줄었다. 같은 구간에서 도구 오차는 오히려 0.000060, 0.000185 늘었고 두 차이의 95% 구간은 0을 포함했다. | [R1567](../research/results/rtm-autoresearch-1567-teacher.json) |

## 결과를 해석할 때

확인 여부와 내부 쓰기를 구분해야 한다. 통상 조건에서 R1539의 내부 쓰기를 켜고 추가 확인을 받으면 추가 확인을 생략한 직접 계산보다 오차가 0.000441 낮았다. **같은 확인을 받은 직접 계산**과 비교하면 오차가 0.000030 높았다. 확인이 제공한 정보를 내부 구조의 성능으로 계산하면 이 둘이 섞인다.

기존 도구의 상태와 관측에서 직접 계산한 가설 확률을 모델이 입력으로 받는다. 모델이 관측만으로 새로운 원인을 발견하는 능력은 이 시험의 평가 대상에 포함되지 않는다. R1539는 고정된 영어 질의와 마지막 블록의 두 위치를 사용한다. 직접 대조와 학습 계수 수를 맞췄지만 백본 실행 시간이 더 든다. 비활성 경로 여섯 문장의 전체 어휘 로짓 보존은 일반 능력의 포괄적 검증으로 해석할 수 없다.

## 저장본에서 채점 재현

저장소 루트에서 연구용 Python 환경을 활성화한다. 다음 명령은 저장된 서명과 결과를 검증한다. 새 요청을 보내지 않는다.

```sh
set -e
export PYTHONPATH=.:tests:research/runtime:research/evaluations
dir=$(mktemp -d)
python research/evaluations/rtm_age_audit_write_score.py \
  2d3628cddf05a5b3667be39b50d8f4f2c10e07c2f6f6bf157d8c9433ce8e06b4 > "$dir/write.json"
cmp "$dir/write.json" research/results/rtm-autoresearch-1540-write.json
python research/evaluations/rtm_age_audit_rewrite_score.py \
  10ace71bed40948ad5c32901df0ecae36298b5ad72736daee539490845d6c341 > "$dir/rewrite.json"
cmp "$dir/rewrite.json" research/results/rtm-autoresearch-1542-rewrite.json
```

[두 위치의 학습과 전체 모델 검사](experience-trust-followup.md#r1539-qwen-마지막-블록-학습-결과-고정)에는 별도 체크포인트가 필요하다. 채점 결과와 원본은 연구 브랜치에 있다.

다음 명령으로 신뢰도 학습과 구조적 상한을 검산할 수 있다. 정답을 미리 보고 선택한 상한은 학습한 모델의 점수와 구별한다.

```sh
python research/evaluations/rtm_age_audit_trust_score.py \
  d183a0a530e51d67daec03528fb676bf07ccd2f3891fa16b9513dd080ba8e0c8 > "$dir/trust.json"
cmp "$dir/trust.json" research/results/rtm-autoresearch-1548-trust.json
for spec in 1549:channel_ceiling:ceiling 1550:noninverting:noninverting 1551:inversion:inversion
do
  run=${spec%%:*}
  rest=${spec#*:}
  python "research/evaluations/rtm_age_audit_${rest%:*}.py" > "$dir/$run.json"
  cmp "$dir/$run.json" "research/results/rtm-autoresearch-$run-${rest#*:}.json"
done
```

조건별 예측의 학습 결과는 다음과 같이 검증한다.

```sh
python research/evaluations/rtm_age_audit_conditional_score.py \
  1b66bb29636802fcda6fffd97edf872a7da7d0bca2a153694c789d20c38ede1a > "$dir/conditional.json"
cmp "$dir/conditional.json" research/results/rtm-autoresearch-1553-conditional.json
```

원인별 제약을 검증할 때는 필터 상태와 Qwen 내부 신호의 저장본을 따로 대조한다. 아래 명령은 새 도구 요청과 모델 학습을 수행하지 않는다.

```sh
states=020b71463ac4f56616eb3b4cb200ac2fb45d8ede957b4da9b017f3daec12b261
cause=5a3411c5d03a243032166757c778e88cca679fe34fdb35e145cf016bcf3c8e44
python research/evaluations/rtm_age_audit_states_score.py "$states" > "$dir/1555.json"
python research/evaluations/rtm_age_audit_cause_score.py "$cause" > "$dir/1557.json"
python research/evaluations/rtm_age_audit_cause_ceiling.py "$cause" > "$dir/1558.json"
cmp "$dir/1555.json" research/results/rtm-autoresearch-1555-states.json
cmp "$dir/1557.json" research/results/rtm-autoresearch-1557-cause.json
cmp "$dir/1558.json" research/results/rtm-autoresearch-1558-cause-ceiling.json
```

실제 원인과 실제 구간을 따로 제공하는 진단은 다음 명령으로 재현한다. 정답을 아는 대조의 상한과 관측만으로 작동하는 모델의 결과를 구분한다.

```sh
python research/evaluations/rtm_age_audit_privileged.py > "$dir/1559.json"
python research/evaluations/rtm_age_audit_opportunity.py > "$dir/1560.json"
cmp "$dir/1559.json" research/results/rtm-autoresearch-1559-privileged.json
cmp "$dir/1560.json" research/results/rtm-autoresearch-1560-opportunity.json
```

확인 직전과 확인 시점의 두 경로를 포함한 Qwen 내부 쓰기는 다음과 같이 채점한다.

```sh
python research/evaluations/rtm_age_audit_prefix_score.py \
  aff17ac844c43b8a5eff75d384ab833bae9a532c0388cdab316465c1a11e7411 > "$dir/1562.json"
cmp "$dir/1562.json" research/results/rtm-autoresearch-1562-prefix.json
```

원인과 도구 결과를 같은 위치에서 비교할 때는 다음과 같이 저장한 상태 분포를 채점한다.

```sh
python research/evaluations/rtm_age_audit_diagnosis_score.py \
  33357044fd088308c126026515ca714d8438845b80a64484241fffee53ef7d3b > "$dir/1564.json"
cmp "$dir/1564.json" research/results/rtm-autoresearch-1564-diagnosis.json
```

원인 예측이 도구 예측에 기여한 정도와 원인 정보를 학습에만 추가한 결과도 같은 환경에서 검산할 수 있다.

```sh
python research/evaluations/rtm_age_audit_residual.py > "$dir/1565.json"
python research/evaluations/rtm_age_audit_teacher_score.py \
  b14e83b8125c48dfbb301ee21f191df74d848306c03919b057e1780ae2cdc910 > "$dir/1567.json"
cmp "$dir/1565.json" research/results/rtm-autoresearch-1565-residual.json
cmp "$dir/1567.json" research/results/rtm-autoresearch-1567-teacher.json
```
